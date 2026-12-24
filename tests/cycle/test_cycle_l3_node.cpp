// ============================================================================
// tests/cycle/test_cycle_l3_node.cpp
// One DMM node on the cycle core (#618, step 2c; docs/plans/noc-rework-mesh-periphery.md §3.2): the L3,
// its receive ports and send movers, the feed and drain BlockMovers through their own L3 ports, and the
// four-port L2. Node 0's east side links to node 1, a bare L3 with its west receive port.
//   - the feeds a, b, x read their tiles A, B, X from three banks at once, with no bank conflict; the
//     drain writes each back into the L3, and bm_E forwards A's to node 1, value for value;
//   - the same three tiles in one bank: the feeds' reads conflict, counted, and take longer;
//   - the drain fills one L3 slot twice: its second Writeback waits for the slot's credit, which comes
//     back through its port when bm_E has forwarded the first tile;
//   - the refusals: a Writeback off the drain's port, a send on a side with no link.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/mesh/l3_node.hpp>
#include <sw/kpu/cycle/system/schedule_rates.hpp>

#include <array>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
using Catch::Matchers::ContainsSubstring;
using sw::kpu::isa::MatrixID;

namespace {

constexpr Picoseconds kLimit = 1'000'000'000;
constexpr std::uint32_t kRow = 256, kRows = 8, kTile = kRow * kRows;   // 2 KiB tiles, 8 L2 rows
constexpr std::uint32_t kSlot = 4096;                                  // an L3 slot's bytes

std::vector<std::uint8_t> bytes_of(std::uint64_t tile) {
    std::vector<std::uint8_t> v(kTile);
    for (std::uint32_t i = 0; i < kTile; ++i) v[i] = static_cast<std::uint8_t>(tile * 29 + i * 3 + (i >> 8));
    return v;
}
TileID l2_tile(std::uint32_t t) { return TileID{MatrixID::A, t, 0, 0}; }

// A Move of an L3 slot's tile into an L2 slot on `port`, and the drain's Writeback of it into an L3 slot.
L2Action move(std::uint32_t l2_slot, std::uint32_t t, std::uint32_t l3_slot, std::uint32_t port) {
    L2Action a = l2_move(l2_slot, l2_tile(t), std::uint64_t(l3_slot) * kSlot, kRow, kRows);
    a.mover = port;
    return a;
}
L2Action writeback(std::uint32_t l2_slot, std::uint32_t t, std::uint32_t l3_slot) {
    L2Action a = l2_writeback(l2_slot, l2_tile(t), std::uint64_t(l3_slot) * kSlot, kRow, kRows);
    a.mover = l2_port(NodeMover::C);
    a.l3_slot = l3_slot;
    return a;
}

// Node 0 and, east of it, node 1's L3 and west receive port.
struct Pair {
    Simulator sim;
    Domain& kpu = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    Domain& l2d = sim.add_domain(Domain::from_ghz("l2", 0.25));
    std::unique_ptr<L3Node> node;
    MeshSlots* east = nullptr;
    Cycle cycles = 0;
    Cycle feeds_done = 0;   // the cycle the last feed's Read was served

    Pair(const NodeProgram& p, std::uint32_t banks, const std::vector<std::pair<std::uint32_t, std::uint64_t>>& placed,
         std::uint32_t mover_bytes = 64) {
        NodeConfig c;
        c.node = 0;
        c.l3_banks = banks;
        c.mover_bytes = mover_bytes;
        c.l2.row_bytes = std::max<std::uint32_t>(c.l2.row_bytes, mover_bytes);   // a beat divides the L2's row
        c.sides = {false, true, false, false};
        node = std::make_unique<L3Node>(sim, kpu, l2d, c, p);
        for (const auto& [slot, tile] : placed) node->l3().place(slot, tile, bytes_of(tile), 1);
        east = &sim.add<MeshSlots>("node1.l3", kpu, MeshSlots::Config{1, 8, kSlot, 4, 4, 1});
        auto& w = sim.add<ReceivePort>("node1.rx_W", kpu, *east, 3);
        auto& l = sim.link<MeshBeat>("node0.bm_E->node1.rx_W", node->tx(1), w, 2);
        auto& cr = sim.link<MeshCredit>("node1.rx_W->node0.bm_E", w, node->tx(1), 2);
        node->tx(1).connect(l, cr);
        w.connect(l, cr);
        // The link's other direction: node 1's bm_W, with nothing to send, into node 0's rx_E.
        auto& back = sim.add<SendMover>("node1.bm_W", kpu, *east, 3, std::vector<SendMover::Send>{},
                                        std::vector<std::uint32_t>{}, 1);
        auto& lb = sim.link<MeshBeat>("node1.bm_W->node0.rx_E", back, node->rx(1), 2);
        auto& cb = sim.link<MeshCredit>("node0.rx_E->node1.bm_W", node->rx(1), back, 2);
        back.connect(lb, cb);
        node->rx(1).connect(lb, cb);
        sim.add_invariant("feeds done", [this] {
            if (feeds_done) return;
            for (std::uint32_t k = 0; k < kFeeds; ++k) {
                const MoverPort& port = node->port(static_cast<NodeMover>(kSends + k));
                if (port.reads_done() < port.reads()) return;
            }
            feeds_done = kpu.cycle();
        });
    }
    void run() {
        REQUIRE(sim.run_until_idle(kLimit));
        cycles = kpu.cycle();
    }
};

// A, B, X (tiles 1, 2, 3) in L3 slots `in`, fed into L2 slots 0, 1, 2; written back as tiles 11, 12, 13
// into L3 slots `out`; tile 11 forwarded east into node 1's slot 0.
NodeProgram three_feeds(const std::uint32_t in[3], const std::uint32_t out[3]) {
    NodeProgram p;
    for (std::uint32_t k = 0; k < 3; ++k) {
        p.l2.push_back(move(k, 1 + k, in[k], k));
        p.l3_reads[k].push_back({in[k], 1 + k, kTile});
    }
    for (std::uint32_t k = 0; k < 3; ++k) {
        p.l2.push_back(writeback(k, 1 + k, out[k]));
        p.l2.push_back(l2_release(k, l2_tile(1 + k)));
        p.l3_writes[3].push_back({out[k], 11 + k, kTile, 1});
    }
    p.sends[1] = {{out[0], 11, 1, 0, 1}};
    p.send_credits[1] = {0};
    return p;
}

}  // namespace

TEST_CASE("node: three feeds read A, B, X from three banks at once; the drain writes back; bm_E forwards",
          "[cycle][mesh][node]") {
    const std::uint32_t in[3] = {0, 1, 2}, out[3] = {4, 5, 6};   // 8 banks: eight different banks
    Pair r(three_feeds(in, out), 8, {{0, 1}, {1, 2}, {2, 3}});
    r.run();
    CHECK(r.node->l3().bank_conflicts() == 0);
    for (std::uint32_t k = 0; k < 3; ++k) {
        CHECK(r.node->l3().state(in[k]) == MeshSlots::SlotState::Free);   // its one read was the feed
        CHECK(r.node->port(static_cast<NodeMover>(4 + k)).reads_done() == 1);
    }
    CHECK(r.node->port(NodeMover::C).writes_done() == 3);
    REQUIRE(r.east->holds(0, 11));
    CHECK(r.east->bytes(0) == bytes_of(1));                              // A, through L2 and back, then east
    for (std::uint32_t k = 1; k < 3; ++k) {
        REQUIRE(r.node->l3().holds(out[k], 11 + k));
        CHECK(r.node->l3().bytes(out[k]) == bytes_of(1 + k));
    }
    CHECK(r.node->l3().state(out[0]) == MeshSlots::SlotState::Free);     // forwarded: its one read
    CHECK(r.node->l2().releases() == 3);
}

TEST_CASE("node: a 128-byte mover bus moves two L3 beats a beat, values intact", "[cycle][mesh][node]") {
    // A wider mover bus than the L3's beat (cluster.l3_tile.block_movers.bytes_per_cycle = 128): each beat
    // of the bus is two of the L3's, read and written one access at a time. (The decks declare 64.)
    const std::uint32_t in[3] = {0, 1, 2}, out[3] = {4, 5, 6};
    Pair r(three_feeds(in, out), 8, {{0, 1}, {1, 2}, {2, 3}}, 128);
    r.run();
    REQUIRE(r.east->holds(0, 11));
    CHECK(r.east->bytes(0) == bytes_of(1));
    for (std::uint32_t k = 1; k < 3; ++k) {
        REQUIRE(r.node->l3().holds(out[k], 11 + k));
        CHECK(r.node->l3().bytes(out[k]) == bytes_of(1 + k));
    }
    // Every byte crossed the L3 as its own 64-byte access: 3 tiles read, 3 written, 1 forwarded.
    std::uint64_t reads = 0, writes = 0;
    for (const auto& b : r.node->l3().bank_stats()) {
        reads += b.reads;
        writes += b.writes;
    }
    CHECK(reads == 4 * kTile / 64);
    CHECK(writes == 3 * kTile / 64);
}

TEST_CASE("node: three feeds whose tiles share a bank take turns, and the conflicts are counted", "[cycle][mesh][node]") {
    const std::uint32_t apart[3] = {0, 1, 2}, apart_out[3] = {4, 5, 6};
    const std::uint32_t shared[3] = {0, 4, 8}, shared_out[3] = {9, 10, 11};   // 4 banks: 0, 4, 8 are bank 0
    Pair free_banks(three_feeds(apart, apart_out), 8, {{0, 1}, {1, 2}, {2, 3}});
    Pair one_bank(three_feeds(shared, shared_out), 4, {{0, 1}, {4, 2}, {8, 3}});
    // The run's end is the drain's three Writebacks, one after another; the feeds' reads end earlier.
    free_banks.run();
    one_bank.run();
    CHECK(free_banks.node->l3().bank_conflicts() == 0);
    CHECK(one_bank.node->l3().bank_conflicts() > 0);
    CHECK(one_bank.node->l3().bank_stats()[0].conflicts > 0);
    CHECK(one_bank.feeds_done > free_banks.feeds_done);   // the reads took turns at bank 0
    REQUIRE(one_bank.east->holds(0, 11));
    CHECK(one_bank.east->bytes(0) == bytes_of(1));
}

TEST_CASE("node: the drain's second fill of an L3 slot waits for the credit its forward returns", "[cycle][mesh][node]") {
    // A and B (tiles 1, 2) in L3 slots 0, 1, fed by bm_a through L2 slot 0 in turn; the drain writes each
    // into L3 slot 4 as tiles 21, 22, and bm_E forwards each east.
    NodeProgram p;
    p.l2 = {move(0, 1, 0, 0), writeback(0, 1, 4), l2_release(0, l2_tile(1)),
            move(0, 2, 1, 0), writeback(0, 2, 4), l2_release(0, l2_tile(2))};
    p.l3_reads[0] = {{0, 1, kTile}, {1, 2, kTile}};
    p.l3_writes[3] = {{4, 21, kTile, 1}, {4, 22, kTile, 1}};
    p.sends[1] = {{4, 21, 1, 0, 1}, {4, 22, 1, 1, 1}};
    p.send_credits[1] = {0, 1};
    Pair r(p, 4, {{0, 1}, {1, 2}});
    r.run();
    REQUIRE(r.east->holds(0, 21));
    REQUIRE(r.east->holds(1, 22));
    CHECK(r.east->bytes(0) == bytes_of(1));
    CHECK(r.east->bytes(1) == bytes_of(2));
    CHECK(r.node->l3().state(4) == MeshSlots::SlotState::Free);
    CHECK(r.node->port(NodeMover::C).writes_done() == 2);
    // The drain waited for slot 4's credit before its second Writeback.
    CHECK(r.node->mover(NodeMover::C).counts().stalls[static_cast<std::size_t>(Stall::NoCredit)] > 0);
}

TEST_CASE("node: its configuration is the deployment's cluster", "[cycle][mesh][node]") {
    using sw::kpu::program::platform::read_spec_file;
    const auto spec = read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const auto& d = spec.device(0);
    const NodeConfig c = NodeConfig::from(d, 3);
    CHECK(c.node == 3);
    CHECK(c.l3_slots == d.cluster->l3_tile.capacity_tiles);
    CHECK(c.l3_banks == d.cluster->l3_tile.banks);
    CHECK(c.l3_bank_ports == d.cluster->l3_tile.bank_ports);
    CHECK(c.l2.slots == d.cluster->compute_tile.l2.slots);
    CHECK(c.l2.movers == 4);
    CHECK(c.mover_bytes == 64);                               // the deck's movers: the L3's beat a clock
    // A mover rate the cycle core cannot take is refused, naming the field.
    auto other = d;
    other.cluster->l3_tile.block_movers.bytes_per_cycle = 32;
    CHECK_THROWS_WITH(NodeConfig::from(other, 0), ContainsSubstring("cluster.l3_tile.block_movers.bytes_per_cycle is 32"));
    // A bus of whole beats divides the row, or (a row narrower than the bus, #993) is a whole number of rows: a
    // 128-byte bus moves a 64-byte row a clock, and refuses a 192-byte row, which it neither divides nor holds whole.
    other.cluster->l3_tile.block_movers.bytes_per_cycle = 128;
    CHECK(NodeConfig::from(other, 0).mover_bytes == 128);
    other.cluster->compute_tile.l2.row_bytes = 192;
    CHECK_THROWS_WITH(NodeConfig::from(other, 0), ContainsSubstring("dividing the L2's 192-byte row, or a whole number of its rows"));
    other.cluster->compute_tile.l2.row_bytes = 128;
    CHECK(NodeConfig::from(other, 0).mover_bytes == 128);
}

TEST_CASE("node: a deck whose array is not output-stationary is refused, never run as os (#913)", "[cycle][mesh][node]") {
    using sw::kpu::program::platform::read_spec_file;
    const auto spec = read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1_pe16.json");
    auto d = spec.device(0);
    REQUIRE(d.cluster->compute_tile.fabric.dataflow == "os");
    CHECK_NOTHROW(NodeConfig::from(d, 0));
    for (const std::string map : {"ws", "is"}) {
        CAPTURE(map);
        d.cluster->compute_tile.fabric.dataflow = map;
        CHECK_THROWS_WITH(NodeConfig::from(d, 0),
                          ContainsSubstring("cluster.compute_tile.fabric.dataflow is '" + map + "'") &&
                              ContainsSubstring("runs output-stationary (os) only"));
    }
    // A deck whose maps are stated (#915): os's vectors run; any other map, or a second one, is refused.
    d.cluster->compute_tile.fabric.dataflow = "os";
    d.cluster->compute_tile.fabric.schedules = {{{1, 1, 1}, {0, 0, 1}}};
    CHECK_NOTHROW(NodeConfig::from(d, 0));
    d.cluster->compute_tile.fabric.schedules = {{{2, 2, 1}, {0, 0, 1}}};
    CHECK_THROWS_WITH(NodeConfig::from(d, 0), ContainsSubstring("fabric.schedules[0] is tau = (2, 2, 1), u = (0, 0, 1)"));
    // One map: a second, even os's own vectors again, is refused (CodeRabbit, #921).
    for (const auto& second : {std::array<int, 3>{1, 1, 1}, std::array<int, 3>{2, 2, 1}}) {
        d.cluster->compute_tile.fabric.schedules = {{{1, 1, 1}, {0, 0, 1}}, {second, {0, 0, 1}}};
        CHECK_THROWS_WITH(NodeConfig::from(d, 0), ContainsSubstring("fabric.schedules lists 2 maps"));
    }
    d.cluster->compute_tile.fabric.schedules.clear();   // omitted: the one entry os names
    CHECK_NOTHROW(NodeConfig::from(d, 0));
}

TEST_CASE("node: the refusals", "[cycle][mesh][node]") {
    Simulator sim;
    Domain& kpu = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    Domain& l2d = sim.add_domain(Domain::from_ghz("l2", 0.25));
    NodeConfig c;
    c.sides = {false, true, false, false};
    NodeProgram off_port;
    L2Action w = l2_writeback(0, l2_tile(1), 0, kRow, kRows);
    w.mover = 0;
    off_port.l2 = {move(0, 1, 0, 0), w, l2_release(0, l2_tile(1))};
    CHECK_THROWS_WITH(L3Node(sim, kpu, l2d, c, off_port), ContainsSubstring("the drain (port 3) writes back"));
    {   // A schedule the PE array cannot run, set directly (#916; CodeRabbit, local review): refused when built.
        namespace sch = sw::kpu::schedule;
        NodeConfig skew = c;
        skew.array_schedule = sch::derive({{2, 2, 1}, {0, 0, 1}, "skew 2"}, sch::Rdg::matmul(), skew.fabric_rows,
                                          skew.fabric_cols, sch::Links::pe_array());
        CHECK_THROWS_WITH(L3Node(sim, kpu, l2d, skew, NodeProgram{}),
                          ContainsSubstring("its schedule is tau = (2, 2, 1), u = (0, 0, 1)") &&
                              ContainsSubstring("runs output-stationary"));
    }
    // A feed's port takes no writes: its port has no write port.
    {
        Simulator q;
        Domain& k = q.add_domain(Domain::from_ghz("kpu", 1.0));
        MeshSlots& l3 = q.add<MeshSlots>("l3", k, MeshSlots::Config{0, 4, kSlot, 5, 4, 1});
        MoverPort& feed = q.add<MoverPort>("l3.a", k, l3, MoverPort::Config{4, std::nullopt, 0},
                                           std::vector<MoverPort::Read>{}, std::vector<MoverPort::Write>{});
        struct Writer : Component {
            Writer(Domain& d) : Component("writer", d) {}
            Link<Beat>* out = nullptr;
            bool sent = false;
            void evaluate(Cycle now) override {
                if (!sent && out->can_push(now)) {
                    Beat b;
                    b.bytes.assign(64, 0);
                    out->push(now, b);
                    sent = true;
                }
            }
            bool idle() const override { return sent; }
        };
        Writer& w = q.add<Writer>(k);
        auto& link = q.link<Beat>("writes", w, feed, 2);
        w.out = &link;
        feed.connect(nullptr, nullptr, &link, nullptr);
        CHECK_THROWS_WITH(q.run_until_idle(kLimit), ContainsSubstring("on a port with no write port"));
    }
    // A drain Writeback that names no L3 slot would write without the slot's credit.
    NodeProgram no_slot;
    L2Action unnamed = l2_writeback(0, l2_tile(1), 4 * kSlot, kRow, kRows);
    unnamed.mover = l2_port(NodeMover::C);
    no_slot.l2 = {move(0, 1, 0, 0), unnamed, l2_release(0, l2_tile(1))};
    no_slot.l3_writes[3] = {{4, 21, kTile, 1}};
    c.node = 6;
    CHECK_THROWS_WITH(L3Node(sim, kpu, l2d, c, no_slot), ContainsSubstring("names no L3 slot"));
    // A Write that is not whole beats of the mover's bus: a 128-byte beat would run past it.
    {
        Simulator q;
        Domain& k = q.add_domain(Domain::from_ghz("kpu", 1.0));
        MeshSlots& l3 = q.add<MeshSlots>("l3", k, MeshSlots::Config{0, 4, kSlot, 5, 4, 1});
        CHECK_THROWS_WITH(q.add<MoverPort>("l3.c", k, l3, MoverPort::Config{7, 4, 0, 128}, std::vector<MoverPort::Read>{},
                                           std::vector<MoverPort::Write>{{0, 9, 192, 1}}),
                          ContainsSubstring("not whole 128-byte beats of the mover's bus"));
        // A 128-byte beat at byte 64 of a 128-byte Write runs past it: refused before its first piece lands.
        MoverPort& drain = q.add<MoverPort>("l3.c2", k, l3, MoverPort::Config{7, 4, 0, 128},
                                            std::vector<MoverPort::Read>{}, std::vector<MoverPort::Write>{{1, 9, 128, 1}});
        struct Writer : Component {
            explicit Writer(Domain& d) : Component("writer", d) {}
            Link<Beat>* out = nullptr;
            bool sent = false;
            void evaluate(Cycle now) override {
                if (!sent && out->can_push(now)) {
                    Beat b;
                    b.address = kSlot + 64;
                    b.bytes.assign(128, 7);
                    out->push(now, b);
                    sent = true;
                }
            }
            bool idle() const override { return sent; }
        };
        Writer& w = q.add<Writer>(k);
        auto& link = q.link<Beat>("writes", w, drain, 2);
        w.out = &link;
        drain.connect(nullptr, nullptr, &link, nullptr);
        CHECK_THROWS_WITH(q.run_until_idle(kLimit), ContainsSubstring("outside Write 0"));
        CHECK(l3.state(1) == MeshSlots::SlotState::Free);
    }
    NodeProgram no_link;
    no_link.sends[0] = {{0, 1, 2, 0, 1}};
    c.node = 5;
    CHECK_THROWS_WITH(L3Node(sim, kpu, l2d, c, no_link), ContainsSubstring("sends on side N, which has no link"));
}

TEST_CASE("node: the schedule's rates beside the deck's L2, and the bounds they name (#918)", "[cycle][mesh][node][schedule]") {
    using sw::kpu::program::platform::read_spec_file;
    const auto d = read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1_pe16.json").device(0);
    // The machine's clocks: a 1 GHz array, a 250 MHz L2.
    const ScheduleRates r = schedule_rates(d, 1.0, 0.25);
    // os on 16 x 16: one vector a clock a side, and under double buffering one fill row a clock an operand.
    CHECK(r.derivation.map.tau == sw::kpu::schedule::Vec3{1, 1, 1});
    CHECK(r.reads_needed[0] == 1.0);
    CHECK(r.reads_needed[1] == 1.0);
    CHECK(r.fill_needed[0] == 1.0);
    CHECK(r.fill_needed[1] == 1.0);
    // The L2: 4 banks x 2 read ports a 250 MHz clock serve 2 rows an array clock, the two sides' need exactly. A fill
    // is the mover's crossing's: 4 entries every 2 L2 clocks, 8 array clocks, 0.5 rows a clock (its bus carries 1, the
    // write ports 1). So the reads are within, and each operand is fill-bound: step 1b's 756 -> 931 on k64.
    CHECK(r.reads_provided == 2.0);
    CHECK(r.fill_provided == 0.5);
    // The two fills share the L2's write ports: 4 banks x 1 a 250 MHz clock take 1 row an array clock, and they need 2.
    CHECK(r.writes_provided == 1.0);
    CHECK_THAT(r.fill_limit, ContainsSubstring("the mover's crossing, 4 entries every 2 L2 clocks"));
    REQUIRE(r.bounds.size() == 3);
    CHECK_THAT(r.bounds[0], ContainsSubstring("fill-bound: A needs 1 row a clock while a tile streams, the L2 provides 0.5"));
    CHECK_THAT(r.bounds[1], ContainsSubstring("fill-bound: B needs 1"));
    CHECK_THAT(r.bounds[2], ContainsSubstring("fill-bound: the two fills need 2 rows a clock, the L2's write ports take 1"));
    CHECK_THAT(r.describe(), ContainsSubstring("reads A 1, B 1 a clock (the L2 serves 2)"));
    // At 500 MHz the crossing turns over in 4 array clocks: a fill of 1 row a clock, the bus's, and no bound.
    const ScheduleRates fast = schedule_rates(d, 1.0, 0.5);
    CHECK(fast.fill_provided == 1.0);
    CHECK(fast.reads_provided == 4.0);
    CHECK(fast.writes_provided == 2.0);
    CHECK(fast.bounds.empty());
    // At 125 MHz the reads are bound too: 4 banks x 2 ports serve 1 row an array clock, and the sides need 2.
    const ScheduleRates slow = schedule_rates(d, 1.0, 0.125);
    CHECK(slow.reads_provided == 1.0);
    CHECK_THAT(slow.bounds.front(), ContainsSubstring("read-bound: the two sides need 2 rows a clock, the L2 serves 1"));
    CHECK_THAT(slow.bounds.back(), ContainsSubstring("the two fills need 2 rows a clock, the L2's write ports take 0.5"));
}

TEST_CASE("node: a row narrower than the mover's bus fills one row a clock, not the bus's width of them (#993)",
          "[cycle][mesh][node][schedule]") {
    using sw::kpu::program::platform::read_spec_file;
    const auto d = read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1_pe4.json").device(0);
    REQUIRE(d.cluster->compute_tile.l2.row_bytes == 4);   // a 4 x 4 int8 array's row: 4 bytes of a 64-byte bus
    // With the L2 at the array's clock the crossing turns over in 2 clocks (2 rows a clock) and the write ports take
    // 8: the bus is the bound, and it is the mover's one L2 write a clock, not 64 / 4 = 16 rows.
    const ScheduleRates r = schedule_rates(d, 1.0, 1.0);
    CHECK(r.fill_provided == 1.0);
    CHECK_THAT(r.fill_limit, ContainsSubstring("the mover's one L2 write a clock, a 4-byte row of its 64-byte bus"));
}
