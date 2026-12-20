// ============================================================================
// examples/program/run_levels.cpp
// One CSP program, run at every level, checked against L-B (#503; on csp 2 since the one-format migration's M4-2).
//
// The program is the input (ADR 0002): a csp 2 file, the one program format, says each process's actions on a mesh:
// what moves into which L3 and L2 slot, the order tiles meet the fabric, and what each call computes. Every level
// executes that one program. They differ in how finely they decompose a transaction, never in what they compute:
//
//   L-B   the behavioral model: whole moves, atomic. It computes the values, and it is the ORACLE: its tile-op trace is
//         replayed (TileProgramReference) and must reproduce it.
//   L-T1  one tile move per transaction, at the tile-move costs. It applies the values in its own timed order (#795),
//         and every slot and DRAM is checked against L-B's, bit for bit.
//   L-T2  per-resource read and write, push into the compute tile (#283): L-T1's schedule, each tile move as its
//         64-byte blocks on the deployment's DMA engines, banks, movers, links and streamers. Its values, in its own
//         timed order, are checked against L-B's as L-T1's are.
//   L-CA  the mesh machine, cycle by cycle, on the machine the deployment describes: every tile it leaves in L3, L2
//         and DRAM is checked against L-B's. A program it does not model yet (an fp32 gemm, #794) is not run, and
//         the example says why.
//
//   program_run_levels [--program <file.csp>] [--deploy <spec.json>]
//
// The deployment is a mesh (dmm_mesh): tests/program/deploy/kpu_dmm_1x1_s1.json is one node with S1's capacities, a 128 x 128 int8 array (#941).
//
// Exit codes: 0 = every level that checks values agrees with L-B, or did not run because the mesh machine does not
// model the program yet (L-CA "not run": the run passes on L-B and its trace's replay, decided 2026-12-05); 1 = a
// level disagrees, or fails to run the program (an exception), or L-B's trace does not replay;
// 2 = bad arguments, program or spec.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/driver/execution_level.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/platform/virtual_platform.hpp>
#include <sw/kpu/program/tile_check.hpp>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#ifndef KPU_SOURCE_DIR
#define KPU_SOURCE_DIR "."
#endif

using namespace sw::kpu::program;
using driver::ExecutionLevel;

int main(int argc, char** argv) {
    std::string program_path = std::string(KPU_SOURCE_DIR) + "/tests/program/csp2/matmul_48x48x48_t16.csp";
    std::string deploy_path = std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1_s1.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--program" && i + 1 < argc) program_path = argv[++i];
        else if (a == "--deploy" && i + 1 < argc) deploy_path = argv[++i];
        else {
            std::cerr << "usage: program_run_levels [--program <file.csp>] [--deploy <spec.json>]\n";
            return 2;
        }
    }

    // 1. The program and the machine: the csp 2 text reads to a program; the deployment describes the mesh.
    std::ifstream in(program_path);
    if (!in) {
        std::cerr << "cannot read " << program_path << "\n";
        return 2;
    }
    std::ostringstream text;
    text << in.rdbuf();
    std::optional<platform::VirtualPlatform> vp;
    platform::MeshProgramHandle handle;
    try {
        const csp::DistributedProgram p = csp::lang::parse_distributed(text.str());
        vp.emplace(platform::read_spec_file(deploy_path));
        // 2. Load it on the virtual platform, which checks it against the deployment, with synthesized inputs.
        handle = vp->load_mesh(p, csp::distributed_inputs(p));
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }

    // 3. The oracle: L-B's run, its tile-op trace, and the trace's replay, which must reproduce L-B.
    const csp::TileOpsCheck reference = vp->mesh_reference(handle);
    if (!reference.bad.empty()) {
        std::cerr << "L-B's oracle does not check: " << reference.bad << "\n";
        return 1;
    }
    std::cout << "program  " << program_path << "\n"
              << "deploy   " << deploy_path << "\n"
              << "csp 2    " << vp->mesh_program(handle).actions.size() << " actions\n"
              << "tile-op trace       " << (reference.trace ? std::to_string(reference.trace->ops().size()) + " ops, replayed to L-B"
                                                 : "no trace (" + reference.no_trace + ")")
              << "\n\n";

    // 4. Every level, then its values (L-B's) or the machine's agreement with L-B.
    bool ok = true;
    for (ExecutionLevel level : driver::all_levels()) {
        std::cout << std::left << std::setw(24) << driver::to_string(level);
        // A level that cannot run the program (L-T1 has no cost yet for a reduction's or a box filter's call) fails
        // its line, and the levels after it still run (CodeRabbit on #817: it ended the example unhandled).
        platform::MeshPlatformRun r;
        try {
            r = vp->run_mesh(handle, level);
        } catch (const std::exception& e) {
            std::cout << "FAILED: " << e.what() << "\n";
            ok = false;
            continue;
        }
        switch (level) {
            case ExecutionLevel::Behavioral: {
                const OperandsCheck c = check_operands(*r.values, *reference.lb_result);
                std::cout << "values: " << (c.pass ? "the oracle" : "DIFFER from the oracle's run") << "\n";
                ok = ok && c.pass;
                break;
            }
            case ExecutionLevel::BlockSequential:
            case ExecutionLevel::ResourceTransactional:
                if (r.ok()) {
                    std::cout << "makespan " << r.makespan << " cycles; its values, in its timed order, are L-B's\n";
                } else {
                    std::cout << "FAILED: " << (r.failure.empty() ? r.mismatches.front() : r.failure) << "\n";
                    ok = false;
                }
                break;
            case ExecutionLevel::CycleAccurate:
                if (r.not_run) {
                    std::cout << "not run: " << *r.not_run << "\n";
                } else if (r.ok()) {
                    std::cout << "makespan " << r.makespan << " KPU cycles; every tile it left is L-B's\n";
                } else {
                    std::cout << "FAILED: " << (r.failure.empty() ? r.mismatches.front() : r.failure) << "\n";
                    ok = false;
                }
                break;
        }
    }
    std::cout << "\n" << (ok ? "every level that checks values agrees with L-B"
                             : "a level FAILED or DISAGREES with L-B") << "\n";
    return ok ? 0 : 1;
}
