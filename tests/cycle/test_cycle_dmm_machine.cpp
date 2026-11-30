// ============================================================================
// tests/cycle/test_cycle_dmm_machine.cpp
// The DMM machine on the cycle core (#618, step 4; docs/plans/noc-rework-mesh-periphery.md §3.5), built
// from the 2x2 deck: DRAM -> DMA engine -> periphery -> edge port -> node 0 -> mesh -> node 1 -> edge
// port -> periphery -> DMA engine -> DRAM, the retirement plan's rungs A2, A3 and A5 by machine.
//   - one tile loaded into node 0, forwarded east to node 1, stored back from node 1's north edge
//     port: DRAM holds it again, byte for byte, at the Store's address;
//   - two tiles through node 0's one slot: the second Load waits for the slot's credit, which comes
//     back over node 0's edge crossing and the credit ring once node 0 has forwarded the first;
//   - the machine is built from the deck: four nodes, its controllers' clock, the decks' 64-byte movers;
//   - a device that is not a DMM mesh is refused, and so is a send to a slot across an edge port.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/system/dmm_machine.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <cstdint>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
using sw::kpu::program::platform::DeviceSpecification;
using Catch::Matchers::ContainsSubstring;

namespace {

constexpr Picoseconds kLimit = 100'000'000;   // 100 us
constexpr std::uint32_t kTile = 2048;
constexpr std::uint64_t kIn = 0x0, kOut = 0x100000;

DeviceSpecification deck(const char* name) {
    return sw::kpu::program::platform::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + name)
        .device(0);
}
std::vector<std::uint8_t> bytes_of(std::uint64_t tile) {
    std::vector<std::uint8_t> v(kTile);
    for (std::uint32_t i = 0; i < kTile; ++i) v[i] = static_cast<std::uint8_t>(tile * 37 + i * 11 + (i >> 7));
    return v;
}

// `tiles` tiles, one after another, through node 0's slot 0 (east to node 1's slots 0, 1, ...), then
// stored from node 1's north edge port by engine 0, controller 0's first. The 2x2's other engines idle.
DmmProgram round_trip(const DeviceSpecification& d, std::uint32_t tiles) {
    DmmProgram p;
    p.nodes.resize(4);
    p.engines.resize(d.dma.engines);
    for (std::uint32_t e = 0; e < d.dma.engines; ++e) p.engines[e].flow.engine = e;
    DmmProgram::Engine& e0 = p.engines[0];
    e0.flow.node = 0;
    for (std::uint32_t t = 0; t < tiles; ++t) {
        e0.program.push_back(l3_load(0, kIn + t * kTile, kTile));
        e0.flow.loads.push_back({100 + t, 1});
        p.nodes[0].sends[1].push_back({0, 100 + t, 1, t, 1});               // bm_E: node 0 slot 0 -> node 1 slot t
        SendMover::Send store{t, 100 + t, 1, 0, 1};
        store.to_engine = 0;
        p.nodes[1].sends[0].push_back(store);                               // bm_N: onto the periphery, to engine 0
    }
    for (std::uint32_t t = 0; t < tiles; ++t) {
        e0.program.push_back(l3_store(t, kOut + t * kTile, kTile));
        e0.flow.store_sources.push_back(sender_id(1, 0));   // node 1's bm_N
    }
    for (std::uint32_t t = 0; t < tiles; ++t) p.nodes[0].send_credits[1].push_back(t);
    return p;
}

}  // namespace

TEST_CASE("DMM machine: a tile from DRAM through two nodes and back to DRAM, byte for byte", "[cycle][dmm]") {
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    DmmMachine m(d, round_trip(d, 1));
    m.channel(0).preload(kIn, bytes_of(100));
    REQUIRE(m.sim().run_until_idle(kLimit));
    CHECK(m.channel(0).peek(kOut, kTile) == bytes_of(100));
    CHECK(m.port(0).stores_done() == 1);
    CHECK(m.node(0).l3().state(0) == MeshSlots::SlotState::Free);   // forwarded: its one read
    CHECK(m.node(1).l3().state(0) == MeshSlots::SlotState::Free);   // stored: its one read
    // The periphery carried the Load in and the Store out, a beat each way per 64 bytes.
    CHECK(m.data_ring().counts().injected == 2 * kTile / 64);
    CHECK(m.data_ring().counts().ejected == 2 * kTile / 64);
    CHECK(m.credit_ring().counts().injected == 1);                  // node 0's slot, back to the engine
}

TEST_CASE("DMM machine: a slot's credit comes back over the credit ring, and the next Load waits for it",
          "[cycle][dmm]") {
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    DmmMachine m(d, round_trip(d, 3));
    for (std::uint32_t t = 0; t < 3; ++t) m.channel(0).preload(kIn + t * kTile, bytes_of(100 + t));
    REQUIRE(m.sim().run_until_idle(kLimit));
    for (std::uint32_t t = 0; t < 3; ++t) {
        CAPTURE(t);
        CHECK(m.channel(0).peek(kOut + t * kTile, kTile) == bytes_of(100 + t));
    }
    CHECK(m.credit_ring().counts().ejected == 3);
    CHECK(m.engine(0).counts().stalls[static_cast<std::size_t>(Stall::NoCredit)] > 0);   // Loads 2, 3 waited
}

TEST_CASE("DMM machine: built from the deck", "[cycle][dmm]") {
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    DmmMachine m(d, round_trip(d, 1));
    CHECK(m.layout().node_count() == 4);
    CHECK(m.mc().period_ps() == Domain::from_ghz("x", controller_ghz(d)).period_ps());
    CHECK(m.node(0).config().mover_bytes == 64);    // the L3's beat: one access a clock (decided 2026-11-28)
    CHECK(m.node(3).config().l3_slots == d.cluster->l3_tile.capacity_tiles);
}

TEST_CASE("DMM machine: its controllers batch writes, as the deck sets them", "[cycle][dmm]") {
    DeviceSpecification d = deck("kpu_dmm_2x2.json");
    {
        DmmMachine m(d, round_trip(d, 1));
        const auto& c = m.channel(0).controller().lpddr5_config();
        CHECK(c.write_batching);   // on in the cycle core (dma-gather-scatter.md §7 Q6)
        CHECK(c.write_batch == 4);
        CHECK(c.read_idle_clocks == 0);
    }
    d.memory.write_batch = 6;
    d.memory.read_idle_clocks = 9;
    DmmMachine m(d, round_trip(d, 1));
    for (std::uint32_t e = 0; e < d.dma.engines; ++e) {
        CHECK(m.channel(e).controller().lpddr5_config().write_batch == 6);
        CHECK(m.channel(e).controller().lpddr5_config().read_idle_clocks == 9);
    }
}

TEST_CASE("DMM machine: the refusals", "[cycle][dmm]") {
    const DeviceSpecification t4 = deck("kpu_t4.json");
    CHECK_THROWS_WITH(DmmMachine(t4, DmmProgram{}), ContainsSubstring("is not a DMM mesh"));
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    DmmProgram wrap = round_trip(d, 1);
    wrap.nodes[1].sends[0].back().to_engine.reset();   // a send to a slot across an edge port: the wraparound
    CHECK_THROWS_WITH(DmmMachine(d, wrap), ContainsSubstring("a credit link is needed"));
    DmmProgram short_of_nodes = round_trip(d, 1);
    short_of_nodes.nodes.pop_back();
    CHECK_THROWS_WITH(DmmMachine(d, short_of_nodes), ContainsSubstring("3 node programs for 4 nodes"));
    // Two senders' Stores over the same DRAM bytes: the port cannot keep their order, so refused. (Before
    // the fix the later sender's beats could fill the engine's store buffer and stall both.)
    DmmProgram overlap = round_trip(d, 2);
    overlap.engines[0].program.back().dram_address = kOut;   // the second store over the first's bytes
    overlap.engines[0].flow.store_sources.back() = sender_id(1, 1);
    CHECK_THROWS_WITH(DmmMachine(d, overlap), ContainsSubstring("store over the same DRAM bytes from two senders"));
    // The same two Stores from one sender keep their order: accepted.
    DmmProgram one_sender = round_trip(d, 2);
    one_sender.engines[0].program.back().dram_address = kOut;
    CHECK_NOTHROW(DmmMachine(d, one_sender));
}
