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

#include <sw/kpu/cycle/record/mflow_recorder.hpp>
#include <sw/kpu/cycle/record/xue_recorder.hpp>
#include <sw/kpu/cycle/report.hpp>
#include <sw/kpu/cycle/system/machine_dflow.hpp>
#include <sw/kpu/cycle/system/machine_structure.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_record.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/record/dflow_mesh.hpp>
#include <sw/kpu/program/record/xue_record.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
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
    };
    std::vector<EngineFlow> mflow;           // one per DMA engine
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
    DistributedHooks hooks;
    hooks.before = [&](DmmMachine& m) {
        xue = std::make_unique<XueRecorder>(m.sim(), o.bin_ps, XueRecorder::Options{o.states});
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
        out.records.xue = xue->finish();
        out.records.counters = counters_json(m.sim());
        out.records.rows = report(m.sim());
        for (std::size_t e = 0; e < mflow.size(); ++e) {
            MachineRecords::EngineFlow f;
            f.counts = m.engine(static_cast<std::uint32_t>(e)).dma();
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

// What `dir` holds as a record bundle: "absent" (nothing there), "empty" (an empty directory), the format its manifest
// names ("kpu-mflow", ...), or "other" (a file, or a directory that is not a bundle). A run writes into, and removes,
// only its own bundles (local review of M3d-2b-2: a stale engine's mem.mflow was removed whatever it held).
inline std::string bundle_kind(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::file_status st = fs::status(dir, ec);   // through a link, as the run's writes go
    if (ec || !fs::exists(st)) return "absent";
    if (!fs::is_directory(st)) return "other";
    if (fs::is_empty(dir, ec)) return "empty";
    std::ifstream in(dir + "/manifest.json");
    if (!in) return "other";
    std::stringstream text;
    text << in.rdbuf();
    static const std::regex format(R"re("format"\s*:\s*"(kpu-[a-z]+)")re");
    std::smatch m;
    const std::string t = text.str();
    return std::regex_search(t, m, format) ? m[1].str() : "other";
}

// Remove a run's own stale bundle of `format`: nothing there is fine; anything that is not that kind of bundle is
// refused, never removed.
inline void remove_own_bundle(const std::string& dir, const std::string& format) {
    const std::string k = bundle_kind(dir);
    if (k == "absent") return;
    if (k != format && k != "empty")
        throw std::runtime_error("write_machine_records: " + dir + " is not a " + format + " bundle; it is not removed");
    std::filesystem::remove_all(dir);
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
    for (std::size_t e = 0; e < r.mflow.size(); ++e) {
        const auto [key, name] = mflow_artifact(e);
        if (r.mflow[e].record) {
            program::record::write_mflow(*r.mflow[e].record, dir + "/" + name);
            arts[key] = name;
        } else {
            remove_own_bundle(dir + "/" + name, "kpu-mflow");   // not an earlier run's, beside this one
        }
    }
    return arts;
}

}  // namespace sw::kpu::cycle
