#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/machine_run.hpp
// A level-2 program's MACHINE RUN (docs/plans/domain-flow-level2-and-machine-runs.md, step 1): the
// program run on the DMM machine as run_distributed runs it (L-B as the oracle, the inputs loaded,
// every tile the machine leaves checked against L-B's), and recorded on the way:
//   structure   the run's structure record (machine_structure): the block tree, with the floorplan
//   xue         the .xue series, with the components' state runs (XueRecorder)
//   dflow       the .dflow version 7 record (machine_dflow): the program's steps in L-B's order, and
//               the machine's transactions on lanes named by the structure record's blocks
//   lb.dflow    L-B's own record of the run (behavioral_dflow): the same steps, and every tile's values
// written into a run directory under those names, the files the debug server's Machine view reads.
// kpu-run --program <file.dcsp> --run-dir and the tests' fixtures both run through here: one writer.
// A run that does not finish (a deadlock) is recorded too.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/record/xue_recorder.hpp>
#include <sw/kpu/cycle/system/machine_dflow.hpp>
#include <sw/kpu/cycle/system/machine_structure.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_record.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/record/dflow_level2.hpp>
#include <sw/kpu/program/record/xue_record.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace sw::kpu::cycle {

// What a machine run recorded. `recorded` is false when the run stopped before the machine ran (a
// program the checks refused).
struct MachineRecords {
    bool recorded = false;
    program::record::DflowLevel2Record dflow;
    program::record::DflowLevel2Record lb;   // L-B's own record of the run, with every tile's values
    program::record::XueRecord xue;
    std::string structure;
};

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
    DistributedHooks hooks;
    hooks.before = [&](DmmMachine& m) { xue = std::make_unique<XueRecorder>(m.sim(), o.bin_ps, XueRecorder::Options{o.states}); };
    hooks.after = [&](DmmMachine& m, const DistributedPlan& plan, const std::vector<std::size_t>& executed) {
        out.records.xue = xue->finish();
        out.records.dflow = machine_dflow(p, executed, plan, d, m, o.producer);
        out.records.structure = machine_structure(s, device, m.sim());
        out.records.recorded = true;
    };
    out.run = run_distributed(p, d, inputs, o.machine, o.limit, &hooks);
    if (out.records.recorded) out.records.lb = program::csp::behavioral_dflow(p, inputs, o.producer);
    return out;
}

// The records' files in run directory `dir` (created if missing): structure.json, xue/ and dflow/.
// Returns the run.json "artifacts" entries naming them. Throws std::runtime_error on a write that fails.
inline std::map<std::string, std::string> write_machine_records(const MachineRecords& r, const std::string& dir) {
    if (!r.recorded) throw std::runtime_error("write_machine_records: the run recorded nothing (it did not run)");
    std::filesystem::create_directories(dir);
    program::record::write_dflow_level2(r.dflow, dir + "/dflow");
    program::record::write_dflow_level2(r.lb, dir + "/lb.dflow");
    program::record::write_xue(r.xue, dir + "/xue");
    {
        std::ofstream out(dir + "/structure.json");
        out << r.structure;
        out.close();
        if (!out) throw std::runtime_error("write_machine_records: cannot write " + dir + "/structure.json");
    }
    return {{"structure", "structure.json"}, {"xue", "xue"}, {"dflow", "dflow"}, {"lb_dflow", "lb.dflow"}};
}

}  // namespace sw::kpu::cycle
