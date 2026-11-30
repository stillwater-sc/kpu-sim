// ============================================================================
// tests/cycle/test_cycle_machine_dflow.cpp
// A DMM machine's run as a .dflow version 7 record (docs/plans/dflow-v7-level2.md, step 2): every event
// joined to the step it carries out, of a kind that kind can, on a block of the run's structure record;
// and P4's record, with its structure record, is the fixture dflow_check.py checks (CTest
// machine_dflow_check, with --structure for E6).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <sw/kpu/cycle/system/machine_dflow.hpp>
#include <sw/kpu/cycle/system/machine_structure.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gather.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;
namespace rec = sw::kpu::program::record;

TEST_CASE("Machine dflow: every event joins its step, on a block of the run", "[cycle][dmm][dflow7]") {
    const std::string which = GENERATE(std::string("add"), std::string("gemm"), std::string("gather"));
    CAPTURE(which);
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const pf::DeviceSpecification& d = s.device(0);
    const dist::DistributedProgram p = which == "add"    ? dist::gen::generate_distributed_add({32, 32, 16}, d)
                                       : which == "gemm" ? dist::gen::generate_distributed_gemm({32, 32, 32, 16}, d)
                                                         : dist::gen::generate_distributed_gather({32, 16, 64, 32, 16}, d);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    const DistributedPlan plan = plan_distributed(p, d, lb.executed());
    DmmMachine m(d, plan.program, {});
    REQUIRE(m.sim().run_until_idle(100'000'000));
    const rec::DflowLevel2Record r = machine_dflow(p, lb.executed(), plan, d, m, "kpu-sim test");

    REQUIRE(r.steps.size() == lb.executed().size());
    REQUIRE(!r.events.empty());
    const std::string structure = machine_structure(s, 0, m.sim());
    std::set<std::string> blocks;
    for (const auto& b : pf::structure_blocks(structure)) blocks.insert(b.id);
    for (const auto& l : r.lanes) CHECK(blocks.count(l.block) == 1);
    // Every event joined, to a step it carries out.
    const auto& kinds = rec::dflow7_event_kinds();
    const auto& steps = rec::dflow7_step_kinds();
    std::map<std::string, std::set<std::string>> carries = {
        {"DMA", {"load", "store"}}, {"MESH", {"push"}}, {"BLOCK_MOVE", {"feed", "drain"}},
        {"STREAM", {"call"}},       {"VECTOR", {"call"}}, {"COMBINE", {"call"}}, {"DRAIN", {"call"}}};
    std::map<std::string, std::size_t> n;
    for (const auto& e : r.events) {
        const std::string k = kinds.at(e.kind);
        CAPTURE(k, r.lanes.at(e.lane).block);
        ++n[k];
        REQUIRE(e.action != rec::DflowLevel2Record::kNone64);
        CHECK(carries.at(k).count(steps.at(r.steps.at(e.action).kind)) == 1);
        CHECK(e.cycle <= e.end);
        CHECK(e.end <= r.end_ps);
    }
    // One event a step the machine carries out (a store's push is its engine's DMA, a load's receive the
    // load's): no step joined twice.
    std::set<std::uint64_t> actions;
    for (const auto& e : r.events)
        if (kinds.at(e.kind) != "STREAM" && kinds.at(e.kind) != "VECTOR") CHECK(actions.insert(e.action).second);
    CHECK(n["DMA"] > 0);
    CHECK(n["BLOCK_MOVE"] > 0);

    // Each record and its structure, for dflow_check.py (E6 with --structure): P4's gathers and scatters,
    // and the add's and GEMM's mesh pushes.
    {
        const std::string dir = std::string(KPU_BINARY_DIR) + "/machine_dflow_" + (which == "gather" ? "p4" : which);
        std::filesystem::remove_all(dir);
        rec::write_dflow_level2(r, dir);
        std::ofstream(dir + ".structure.json") << structure;
        const rec::DflowLevel2Record b = rec::read_dflow_level2(dir);
        CHECK(b.events.size() == r.events.size());
    }
}
