// ============================================================================
// tests/cycle/test_cycle_machine_transactions.cpp
// A DMM machine's transactions at L-CA (docs/plans/debug-server-hierarchy-views.md §3.3, step 3b-1):
// every component's work items as spans on its block, counted against the program, inside the run, on
// blocks the run's structure record holds, and causal where the machine is: a tile a node receives has
// arrived whole before the node sends it on (store-and-forward).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <sw/kpu/cycle/system/machine_structure.hpp>
#include <sw/kpu/cycle/system/machine_transactions.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <map>
#include <set>
#include <string>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;

TEST_CASE("Machine transactions: every work item a span on its block, counted, causal", "[cycle][dmm][transactions]") {
    const std::string which = GENERATE(std::string("add"), std::string("gemm"));
    CAPTURE(which);
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const pf::DeviceSpecification& d = s.device(0);
    const dist::DistributedProgram p = which == "add" ? dist::gen::generate_distributed_add({32, 32, 16}, d)
                                                      : dist::gen::generate_distributed_gemm({32, 32, 32, 16}, d);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    const DmmProgram prog = plan_distributed(p, d, lb.executed()).program;
    DmmMachine m(d, prog, {});
    REQUIRE(m.sim().run_until_idle(100'000'000));
    const std::vector<MachineTransaction> tx = machine_transactions(m, prog);

    // Counted against the program.
    std::map<std::string, std::size_t> n;
    for (const auto& t : tx) ++n[t.kind];
    std::size_t dma = 0, sends = 0, l2 = 0, commands = 0, results = 0;
    for (const auto& e : prog.engines)
        for (const auto& a : e.program)
            if (a.kind == L3Action::Kind::Load || a.kind == L3Action::Kind::Store || a.kind == L3Action::Kind::Fill) ++dma;
    for (const auto& np : prog.nodes) {
        for (const auto& side : np.sends) sends += side.size();
        for (const auto& a : np.l2)
            if (a.kind == L2Action::Kind::Move || a.kind == L2Action::Kind::Writeback) ++l2;
        commands += np.commands.size();
        for (const auto& c : np.commands) results += c.result ? 1 : 0;
    }
    CHECK(n["DMA_LOAD"] + n["DMA_STORE"] + n["DMA_FILL"] == dma);
    CHECK(n["MESH_PUSH"] + n["STORE_PUSH"] == sends);
    // Every push to a neighbour lands at its receive port, and so does every DMA Load, from the periphery
    // at its edge node.
    CHECK(n["MESH_RECV"] == n["MESH_PUSH"] + n["DMA_LOAD"]);
    CHECK(n["BLOCK_MOVE"] + n["WRITEBACK"] == l2);
    CHECK(n["STREAM"] + n["VECTOR"] == commands);
    CHECK(n["RESULT"] == results);
    CHECK(tx.size() > 0);

    // On the run's blocks, inside the run.
    std::set<std::string> blocks;
    for (const auto& b : pf::structure_blocks(machine_structure(s, 0, m.sim()))) blocks.insert(b.id);
    for (const auto& t : tx) {
        CAPTURE(t.block, t.kind);
        CHECK(blocks.count(t.block) == 1);
        CHECK(t.from < t.to);
        CHECK(t.to <= m.sim().now() + 1000);
    }

    // Store-and-forward: a tile a node received has arrived whole before the node sends it on.
    std::map<std::pair<std::uint64_t, std::uint32_t>, Picoseconds> arrived;   // (tile, node) -> its last beat's end
    for (const auto& t : tx)
        if (t.kind == "MESH_RECV") arrived[{*t.tile, *t.node}] = t.to;
    std::size_t forwarded = 0;
    for (const auto& t : tx) {
        if (t.kind != "MESH_PUSH" && t.kind != "STORE_PUSH") continue;
        const auto a = arrived.find({*t.tile, *t.node});
        if (a == arrived.end()) continue;   // a tile the node loaded or made, not one it received
        CAPTURE(t.block, *t.tile);
        CHECK(t.from >= a->second);
        ++forwarded;
    }
    CHECK(forwarded > 0);
}
