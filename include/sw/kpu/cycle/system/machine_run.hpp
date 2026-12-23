#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/machine_run.hpp
// A mesh program's MACHINE RUN (docs/plans/domain-flow-level2-and-machine-runs.md, step 1): the
// program run on the DMM machine as run_distributed runs it (L-B as the oracle, the inputs loaded,
// every tile the machine leaves checked against L-B's), and recorded on the way:
//   structure   the run's structure record (machine_structure): the block tree, with the floorplan
//   xue         the .xue series, with the components' state runs (XueRecorder)
//   dflow       the .dflow version 7 record (machine_dflow): the program's steps in L-B's order, and
//               the machine's transactions on lanes named by the structure record's blocks
//   lb.dflow    L-B's own record of the run (behavioral_dflow): the same steps, and every tile's values
//   counters    every component's and link's counters (write_counters_json), the operational laws' inputs
//   mflow       each DMA engine's memory-flow record (MflowRecorder; the one-format migration's M3c): every
//               burst, DRAM command, request and wait of the engine and its LPDDR5 channel (one channel an
//               engine, dmm_machine.hpp). Engine 0's is mem.mflow, engine e's mem.dma<e>.mflow. An engine
//               whose record cannot be made (a gather's or scatter's rows, which .mflow has no form for yet)
//               has none, and says why; the run stands
// written into a run directory under those names, the files the debug server's Machine view reads.
// kpu-run --program <file.dcsp> --run-dir and the tests' fixtures both run through here: one writer.
// A run that does not finish (a deadlock) is recorded too.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/record/aflow_recorder.hpp>
#include <sw/kpu/cycle/record/mflow_recorder.hpp>
#include <sw/kpu/cycle/record/xue_recorder.hpp>
#include <sw/kpu/cycle/report.hpp>
#include <sw/kpu/cycle/system/machine_dflow.hpp>
#include <sw/kpu/cycle/system/machine_structure.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_record.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/record/bundle_format.hpp>
#include <sw/kpu/program/record/dflow_mesh.hpp>
#include <sw/kpu/program/record/xue_record.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

// What a machine run recorded. `recorded` is false when the run stopped before the machine ran (a
// program the checks refused).
struct MachineRecords {
    bool recorded = false;
    program::record::DflowMeshRecord dflow;
    program::record::DflowMeshRecord lb;   // L-B's own record of the run, with every tile's values
    bool lb_recorded = false;                // false: lb_error says why (the run itself stands)
    std::string lb_error;
    program::record::XueRecord xue;
    std::string structure;
    std::string counters;                    // counters.json's text
    std::vector<ReportRow> rows;             // the counters, row by row
    std::vector<std::string> law_errors;     // the operational laws on them (check_laws): empty when all hold
    struct EngineFlow {
        std::optional<program::record::MemoryFlowRecord> record;
        std::string error;                   // why there is no record
        DmaCounts counts;                    // the engine's own counts: its record's bursts and waits answer to them
        DramCounts dram;                     // its channel's: commands and page outcomes (mflow_check's M8, #799)
    };
    std::vector<EngineFlow> mflow;           // one per DMA engine
    // The PE-array dataflow record (#836), when the run asked for one (MachineRunOptions::aflow); `aflow_notes` names
    // each node asked for and not recorded, and why (one that does not compute, or is not in the mesh).
    std::optional<AflowRecord> aflow;
    std::vector<std::string> aflow_notes;
};

namespace detail {
// A memory-event sink that stops forwarding at the first event its recorder refuses, keeping why: a record it
// cannot make must not stop the run it records.
class GuardedEvents : public MemoryEvents {
public:
    explicit GuardedEvents(MemoryEvents& in) : in_(in) {}
    const std::string& error() const { return error_; }
    void clocks(const Domain& k, const Domain& d) override { guard([&] { in_.clocks(k, d); }); }
    void action_started(std::uint32_t e, Picoseconds t, std::size_t k, const L3Action& a) override {
        guard([&] { in_.action_started(e, t, k, a); });
    }
    void action_completed(std::uint32_t e, Picoseconds t, std::size_t k) override { guard([&] { in_.action_completed(e, t, k); }); }
    void burst_posted(std::uint32_t e, Picoseconds t, std::size_t k, std::uint64_t r, std::uint64_t a, bool w) override {
        guard([&] { in_.burst_posted(e, t, k, r, a, w); });
    }
    void burst_retired(std::uint32_t e, Picoseconds t, std::uint64_t r) override { guard([&] { in_.burst_retired(e, t, r); }); }
    void dma_waits(std::uint32_t e, Picoseconds t, std::uint32_t m) override { guard([&] { in_.dma_waits(e, t, m); }); }
    void store_buffer(std::uint32_t e, Picoseconds t, std::size_t b) override { guard([&] { in_.store_buffer(e, t, b); }); }
    void dram_accepted(std::uint32_t c, Picoseconds t, std::uint64_t id, std::uint64_t r, bool w, std::uint64_t a) override {
        guard([&] { in_.dram_accepted(c, t, id, r, w, a); });
    }
    void dram_command(std::uint32_t c, const DramCommand& d) override { guard([&] { in_.dram_command(c, d); }); }

private:
    template <class F> void guard(F&& f) {
        if (!error_.empty()) return;
        try {
            f();
        } catch (const std::exception& e) {
            error_ = e.what();
            if (error_.empty()) error_ = "the recorder refused an event";
        }
    }
    MemoryEvents& in_;
    std::string error_;
};
}  // namespace detail

struct MachineRun {
    DistributedRun run;          // ok, the failure, the tiles unlike L-B's, the time
    MachineRecords records;
};

struct MachineRunOptions {
    DmmOptions machine = {};
    Picoseconds bin_ps = 1000;   // the XUE series' base bin (1 ns)
    bool states = true;          // record the components' state runs
    Picoseconds limit = 10'000'000'000;
    std::string producer = "kpu-sim";
    std::optional<AflowWindow> aflow;   // record the PE-array dataflow (#836): these nodes and clocks
};

// Run `p` on device `device` of deployment `s`, from `inputs`, and record it.
inline MachineRun run_machine(const program::csp::DistributedProgram& p, const program::platform::DeploymentSpec& s,
                              program::Dim device, const TileProgram& inputs, const MachineRunOptions& o = {}) {
    const program::platform::DeviceSpecification& d = s.device(device);
    MachineRun out;
    std::unique_ptr<XueRecorder> xue;
    // Each engine's memory-flow recorder, behind its guard; engine e reports as engine 0 of its own record
    // (one engine a channel), and the record names its block. The record's cycles are the executor's, the
    // engine's: the controller's clock, not the KPU's (two reports in one KPU cycle made one cause's waits
    // overlap, M7).
    std::vector<std::unique_ptr<MflowRecorder>> mflow;
    std::vector<std::unique_ptr<detail::GuardedEvents>> guards;
    std::unique_ptr<AflowRecorder> aflow;
    Cycle aflow_end = 0;
    DistributedHooks hooks;
    hooks.before = [&](DmmMachine& m) {
        xue = std::make_unique<XueRecorder>(m.sim(), o.bin_ps, XueRecorder::Options{o.states});
        if (o.aflow) {
            aflow = std::make_unique<AflowRecorder>(*o.aflow, m.kpu().period_ps(), o.producer);
            const std::uint32_t nodes = static_cast<std::uint32_t>(m.layout().node_count());
            for (std::uint32_t n : o.aflow->nodes) {
                if (n >= nodes) out.records.aflow_notes.push_back("node " + std::to_string(n) + " is not in the " +
                                                                  std::to_string(nodes) + "-node mesh");
                else if (!m.node(n).array() || !m.node(n).streamer())
                    out.records.aflow_notes.push_back("node " + std::to_string(n) + " does not compute: it has no PE array");
                else if (const std::string why = AflowRecorder::unrecordable(*m.node(n).streamer()); !why.empty())
                    out.records.aflow_notes.push_back("node " + std::to_string(n) + " has " + why);
                else try {   // a recorder never costs the run: a node it cannot attach is a note (CodeRabbit on #842)
                    aflow->attach(n, m.node(n).array()->block(), *m.node(n).array(), *m.node(n).streamer(),
                                  m.node(n).combiner(), &m.node(n).l2());
                } catch (const std::exception& e) {
                    out.records.aflow_notes.push_back("node " + std::to_string(n) + " is not recorded: " + e.what());
                }
            }
        }
        for (std::uint32_t e = 0; e < m.engines(); ++e) {
            mflow.push_back(std::make_unique<MflowRecorder>(MflowSetup{m.engine_block(e), o.machine.window, o.machine.window,
                                                                       o.machine.store_buffer_beats, m.channel(e).config()}));
            guards.push_back(std::make_unique<detail::GuardedEvents>(*mflow.back()));
            guards.back()->clocks(m.controller(), m.dram());
            m.engine(e).set_events(guards.back().get(), 0);
            m.channel(e).set_events(guards.back().get(), 0);
        }
    };
    hooks.after = [&](DmmMachine& m, const DistributedPlan& plan, const std::vector<std::size_t>& executed) {
        if (aflow) {   // the components die with the machine; the record is finished below, with the run's failure
            aflow->detach();
            aflow_end = m.kpu().cycle();
            try {   // the commands' steps, the dflow's: optional, like the record, so a failure never costs the run
                aflow->command_steps(machine_command_steps(p, executed));
            } catch (const std::exception& e) {   // the commands name no step (CodeRabbit on #853)
                out.records.aflow_notes.push_back(std::string("the commands' program steps could not be joined: ") + e.what());
            }
            try {   // the L2's tile keys (run_distributed's tid_of) by name: optional, so a failure never costs the run
                std::map<std::uint64_t, std::string> names;
                for (const auto& [name, k] : plan.layout.key) names[k] = name;
                aflow->tile_names(std::move(names));
            } catch (const std::exception& e) {   // CodeRabbit's local review of #390 step 3a
                out.records.aflow_notes.push_back(std::string("the tiles could not be named: ") + e.what());
            }
        }
        out.records.xue = xue->finish();
        out.records.counters = counters_json(m.sim());
        out.records.rows = report(m.sim());
        for (std::size_t e = 0; e < mflow.size(); ++e) {
            MachineRecords::EngineFlow f;
            f.counts = m.engine(static_cast<std::uint32_t>(e)).dma();
            f.dram = m.channel(static_cast<std::uint32_t>(e)).dram();
            f.error = guards[e]->error();
            if (f.error.empty()) {
                try {
                    f.record = mflow[e]->record(m.sim().now());
                } catch (const std::exception& x) {
                    f.error = x.what();
                }
            }
            m.engine(static_cast<std::uint32_t>(e)).set_events(nullptr, 0);   // the sinks die with this run
            m.channel(static_cast<std::uint32_t>(e)).set_events(nullptr, 0);
            out.records.mflow.push_back(std::move(f));
        }
        out.records.dflow = machine_dflow(p, executed, plan, d, m, o.producer);
        out.records.structure = machine_structure(s, device, m.sim());
        out.records.recorded = true;
    };
    out.run = run_distributed(p, d, inputs, o.machine, o.limit, &hooks);
    // The record is optional: one that cannot be finished is noted, and never costs the run its result (CodeRabbit on
    // #842).
    if (aflow && out.records.recorded) {
        try {
            out.records.aflow = aflow->finish(aflow_end, out.run.failure);
        } catch (const std::exception& e) {
            out.records.aflow.reset();
            out.records.aflow_notes.push_back(std::string("the record could not be finished: ") + e.what());
        }
    }
    // The laws, as the memory, compute and system runs check theirs: a link is empty at the end only of a run that
    // finished.
    if (out.records.recorded) out.records.law_errors = check_laws(out.records.rows, out.run.finished);
    // #714's review: L-B's record is built after the run, and an operand type its format cannot carry
    // (uint8 and uint32 run at L-CA, but the record carries int8, int32 and floats) must not discard the
    // finished run. The run stands, without lb.dflow, and says why.
    if (out.records.recorded) {
        try {
            out.records.lb = program::csp::behavioral_dflow(p, inputs, o.producer);
            out.records.lb_recorded = true;
        } catch (const std::exception& e) {
            out.records.lb_error = e.what();
        }
    }
    return out;
}

// What `dir` holds as a record bundle (record/bundle_format.hpp): a run writes into, and removes, only its own bundles
// (local review of M3d-2b-2: a stale engine's mem.mflow was removed whatever it held).
inline std::string bundle_kind(const std::string& dir) { return program::record::bundle_format(dir); }

// Remove a run's own stale bundle of `format`: nothing there is fine; anything that is not that kind of bundle is
// refused, never removed.
inline void remove_own_bundle(const std::string& dir, const std::string& format) {
    const std::string k = bundle_kind(dir);
    if (k == "absent") return;
    if (k != format && k != "empty")
        throw std::runtime_error("write_machine_records: " + dir + " is not a " + format + " bundle; it is not removed");
    std::filesystem::remove_all(dir);
}

// What a machine-record FILE holds (structure.json, counters.json): "absent", the run's own kind ("kpu-structure": its
// top-level format; "kpu-counters": exactly the counters' top-level "domains" and "rows" arrays, since that file
// names no format), or "other". A run writes and removes only its own (#872). Links are followed, as a run's writes follow them.
inline std::string machine_file_kind(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return "absent";
    if (!std::filesystem::is_regular_file(path, ec)) return "other";
    std::ifstream in(path, std::ios::binary);
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return "other";
    if (j.contains("format") && j["format"] == "kpu-structure") return "kpu-structure";
    // The counters' writer emits exactly these two keys: a file with more is someone else's (CodeRabbit on #877).
    if (!j.contains("format") && j.size() == 2 && j.contains("domains") && j["domains"].is_array() &&
        j.contains("rows") && j["rows"].is_array())
        return "kpu-counters";
    return "other";
}

// A run's machine records in a run directory, and the kind each must be to be the run's own: its bundles' formats
// (bundle_kind) and its files' kinds (machine_file_kind). `engines`: the deployment's DMA engines, one mflow each.
struct MachineRecordName {
    std::string name, kind;
    bool file = false;
};
inline std::pair<std::string, std::string> mflow_artifact(std::size_t e);

// The engine-e memory-flow bundles `dir` holds, of any engine: an earlier run on a deployment with more DMA engines
// left mem.dma<e>.mflow beyond this one's (CodeRabbit's local review of #872).
inline std::vector<std::string> mflow_bundles_in(const std::string& dir) {
    std::vector<std::string> out;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string n = it->path().filename().string();
        // mem.dma<digits>.mflow, at least one digit: mem.dma.mflow is no engine's (CodeRabbit's local review of #872).
        if (n.size() > 13 && n.compare(0, 7, "mem.dma") == 0 && n.compare(n.size() - 6, 6, ".mflow") == 0 &&
            n.find_first_not_of("0123456789", 7) == n.size() - 6)
            out.push_back(n);
    }
    std::sort(out.begin(), out.end());
    return out;
}

inline std::vector<MachineRecordName> machine_record_names(const std::string& dir, std::size_t engines) {
    std::vector<MachineRecordName> out = {{"dflow", "kpu-dflow", false},         {"lb.dflow", "kpu-dflow", false},
                                          {"xue", "kpu-xue", false},             {"aflow", "kpu-aflow", false},
                                          {"aflow.tmp", "kpu-aflow", false},     {"structure.json", "kpu-structure", true},
                                          {"counters.json", "kpu-counters", true}};
    std::vector<std::string> mflow;
    for (std::size_t e = 0; e < std::max<std::size_t>(engines, 1); ++e) mflow.push_back(mflow_artifact(e).second);
    for (const std::string& n : mflow_bundles_in(dir))
        if (std::find(mflow.begin(), mflow.end(), n) == mflow.end()) mflow.push_back(n);
    for (const std::string& n : mflow) out.push_back({n, "kpu-mflow", false});
    return out;
}

// Empty when every machine record in `dir` is absent or the run's own; otherwise the first that is not.
inline std::string foreign_machine_record(const std::string& dir, std::size_t engines) {
    for (const MachineRecordName& m : machine_record_names(dir, engines)) {
        const std::string at = dir + "/" + m.name;
        const std::string k = m.file ? machine_file_kind(at) : bundle_kind(at);
        if (k != "absent" && k != m.kind && !(!m.file && k == "empty")) return m.name;
    }
    return {};
}

// A run that recorded no machine data (L-CA did not run) leaves none from an earlier run (#872): each record there is
// removed when it is the run's own kind. Anything else is refused before anything is removed, never removed.
inline void remove_machine_records(const std::string& dir, std::size_t engines) {
    if (const std::string f = foreign_machine_record(dir, engines); !f.empty())
        throw std::runtime_error("remove_machine_records: " + dir + "/" + f + " is not the run's own record; nothing is removed");
    for (const MachineRecordName& m : machine_record_names(dir, engines)) {
        std::error_code ec;
        std::filesystem::remove_all(dir + "/" + m.name, ec);
        if (ec) throw std::runtime_error("remove_machine_records: cannot remove " + dir + "/" + m.name + ": " + ec.message());
    }
}

// Engine e's memory-flow record in a run directory: its run.json key and its bundle's name.
inline std::pair<std::string, std::string> mflow_artifact(std::size_t e) {
    if (e == 0) return {"mflow", "mem.mflow"};
    return {"mflow_dma" + std::to_string(e), "mem.dma" + std::to_string(e) + ".mflow"};
}

// The records' files in run directory `dir` (created if missing): structure.json, xue/ and dflow/.
// Returns the run.json "artifacts" entries naming them. Throws std::runtime_error on a write that fails.
inline std::map<std::string, std::string> write_machine_records(const MachineRecords& r, const std::string& dir) {
    if (!r.recorded) throw std::runtime_error("write_machine_records: the run recorded nothing (it did not run)");
    // Every bundle this writes or removes is checked before the first write, so a foreign one leaves the directory as
    // it was, not half this run's (CodeRabbit's local review of #836 PR 1).
    {
        std::vector<std::pair<std::string, std::string>> owned = {
            {"lb.dflow", "kpu-dflow"}, {"aflow", "kpu-aflow"}, {"aflow.tmp", "kpu-aflow"}};
        for (std::size_t e = 0; e < r.mflow.size(); ++e) owned.push_back({mflow_artifact(e).second, "kpu-mflow"});
        for (const std::string& n : mflow_bundles_in(dir)) owned.push_back({n, "kpu-mflow"});   // an earlier run's engines
        for (const auto& [name, format] : owned) {
            const std::string k = bundle_kind(dir + "/" + name);
            if (k != "absent" && k != "empty" && k != format)
                throw std::runtime_error("write_machine_records: " + dir + "/" + name + " is not a " + format +
                                         " bundle; nothing is written");
        }
    }
    std::filesystem::create_directories(dir);
    program::record::write_dflow_mesh(r.dflow, dir + "/dflow");
    if (r.lb_recorded) program::record::write_dflow_mesh(r.lb, dir + "/lb.dflow");
    else remove_own_bundle(dir + "/lb.dflow", "kpu-dflow");   // #714's review: not an earlier run's, beside this one
    program::record::write_xue(r.xue, dir + "/xue");
    {
        std::ofstream out(dir + "/structure.json");
        out << r.structure;
        out.close();
        if (!out) throw std::runtime_error("write_machine_records: cannot write " + dir + "/structure.json");
    }
    {
        std::ofstream out(dir + "/counters.json");
        out << r.counters;
        out.close();
        if (!out) throw std::runtime_error("write_machine_records: cannot write " + dir + "/counters.json");
    }
    std::map<std::string, std::string> arts = {{"structure", "structure.json"}, {"xue", "xue"}, {"dflow", "dflow"},
                                               {"counters", "counters.json"}};
    if (r.lb_recorded) arts["lb_dflow"] = "lb.dflow";
    // The PE-array dataflow record (#836): this run's, or none; never an earlier run's beside this one.
    remove_own_bundle(dir + "/aflow", "kpu-aflow");
    remove_own_bundle(dir + "/aflow.tmp", "kpu-aflow");   // a failed write's, which no reader takes for a record
    if (r.aflow) {
        write_aflow(*r.aflow, dir + "/aflow");
        arts["aflow"] = "aflow";
    }
    for (std::size_t e = 0; e < r.mflow.size(); ++e) {
        const auto [key, name] = mflow_artifact(e);
        if (r.mflow[e].record) {
            program::record::write_mflow(*r.mflow[e].record, dir + "/" + name);
            arts[key] = name;
        } else {
            remove_own_bundle(dir + "/" + name, "kpu-mflow");   // not an earlier run's, beside this one
        }
    }
    // An earlier run's engines beyond this deployment's (CodeRabbit's local review of #872).
    for (const std::string& n : mflow_bundles_in(dir)) {
        bool ours = false;
        for (std::size_t e = 0; e < r.mflow.size(); ++e) ours = ours || mflow_artifact(e).second == n;
        if (!ours) remove_own_bundle(dir + "/" + n, "kpu-mflow");
    }
    return arts;
}

}  // namespace sw::kpu::cycle
