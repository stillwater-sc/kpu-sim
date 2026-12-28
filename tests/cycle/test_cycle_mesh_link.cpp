// ============================================================================
// tests/cycle/test_cycle_mesh_link.cpp
// The DMM mesh's one-hop link on the cycle core (#618, step 1; docs/plans/noc-rework-mesh-periphery.md
// §3.1, §3.2): a send mover, its link and credit link, and the receive port across it, writing into
// the neighbour's named L3 slot.
//
// By hand, on wired nodes:
//   - one tile crosses one link into its named slot, value for value, one beat a cycle;
//   - a 1x3 chain: the middle node's slot is the channel's only one, so each tile waits for the credit
//     of the one before, which comes back when the middle node's send mover has forwarded it;
//   - a node's four links in and four out all run at once: the exchange takes one transfer's time;
//   - the runs are the same whatever order the components are added in;
//   - the refusals: a write into a live slot, a beat for another node, a send whose source is freed
//     before it finishes, and a send whose channel owns no credit for its slot, which waits (a
//     deadlock), never takes another free slot;
//   - the counters: sends, beats and tiles, each an item.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/mesh/mesh_beat.hpp>
#include <sw/kpu/cycle/mesh/mesh_slots.hpp>
#include <sw/kpu/cycle/mesh/receive_port.hpp>
#include <sw/kpu/cycle/mesh/send_mover.hpp>
#include <sw/kpu/cycle/simulator.hpp>

#include <cstdint>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
using Catch::Matchers::ContainsSubstring;

namespace {

std::vector<std::uint8_t> tile_bytes(std::uint64_t tile, std::uint32_t n) {
    std::vector<std::uint8_t> b(n);
    for (std::uint32_t i = 0; i < n; ++i) b[i] = static_cast<std::uint8_t>(tile * 31 + i * 7 + 3);
    return b;
}

constexpr Picoseconds kLimit = 10'000'000;   // 10 us at 1 GHz: every run here ends far sooner

// Nodes wired by hand. Each link is a data link (sender -> receive port, `queue` beats) and its
// credit link, the same adjacency reversed.
struct Rig {
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    std::vector<LinkBase*> data;

    MeshSlots& node(std::uint32_t id, std::uint32_t slots = 8, std::uint32_t banks = 4, std::uint32_t bank_ports = 1) {
        return sim.add<MeshSlots>("node" + std::to_string(id), d, MeshSlots::Config{id, slots, 4096, 4, banks, bank_ports});
    }
    ReceivePort& rx(MeshSlots& n, std::uint32_t port) {
        return sim.add<ReceivePort>(n.name() + ".rx" + std::to_string(port), d, n, port);
    }
    SendMover& tx(MeshSlots& n, const std::string& side, std::vector<SendMover::Send> csp,
                  std::vector<std::uint32_t> credits) {
        const std::uint32_t port = side == "N" ? 0 : side == "E" ? 1 : side == "S" ? 2 : 3;   // by role
        return sim.add<SendMover>(n.name() + ".bm_" + side, d, n, port, std::move(csp), std::move(credits));
    }
    void wire(SendMover& from, ReceivePort& to, std::size_t queue = 2) {
        auto& l = sim.link<MeshBeat>(from.name() + "->" + to.name(), from, to, queue);
        auto& c = sim.link<MeshCredit>(to.name() + "->" + from.name() + ".credit", to, from, 2);
        from.connect(l, c);
        to.connect(l, c);
        data.push_back(&l);
    }
    Cycle run() {
        REQUIRE(sim.run_until_idle(kLimit));
        return d.cycle();
    }
};

}  // namespace

namespace {
// Pushes the beats it is given, one a cycle, in its order.
struct BeatFeeder : Component {
    BeatFeeder(std::string n, Domain& d) : Component(std::move(n), d) {}
    Link<MeshBeat>* out = nullptr;
    Link<MeshCredit>* credits = nullptr;
    std::vector<MeshBeat> beats;
    std::size_t next = 0;
    void evaluate(Cycle now) override {
        while (credits->can_pop(now)) credits->pop(now);
        if (next < beats.size() && out->can_push(now)) out->push(now, beats[next++]);
    }
    bool idle() const override { return next == beats.size(); }
};
}  // namespace

TEST_CASE("mesh link: a receive span closes when its tile's last byte lands, in any order", "[cycle][mesh]") {
    // CodeRabbit on #674: the span closed at the first beat reaching the tile's end, and on the latest span,
    // not its own. Here a 192-byte tile lands as its beats at 0, 128 and then 64: the span ends with 64's.
    Rig r;
    MeshSlots& b = r.node(1);
    ReceivePort& w = r.rx(b, 3);
    auto& f = r.sim.add<BeatFeeder>("feeder", r.d);
    auto& l = r.sim.link<MeshBeat>("feeder->rx", f, w, 4);
    auto& c = r.sim.link<MeshCredit>("rx->feeder", w, f, 2);
    f.out = &l;
    f.credits = &c;
    w.connect(l, c);
    const std::vector<std::uint8_t> bytes = tile_bytes(9, 192);
    for (const std::uint32_t off : {0u, 128u, 64u})
        f.beats.push_back(MeshBeat{off + 1, 1, 2, 9, off, 192, 1, 0,
                                   std::vector<std::uint8_t>(bytes.begin() + off, bytes.begin() + off + 64), std::nullopt});
    r.run();
    REQUIRE(b.holds(2, 9));
    CHECK(b.bytes(2) == bytes);
    REQUIRE(w.spans().size() == 1);
    REQUIRE(w.spans()[0].completed);
    CHECK(*w.spans()[0].completed == w.spans()[0].started + 2);   // the third beat, a cycle after each
}

TEST_CASE("mesh link: a tile crosses one link into its named slot, one beat a cycle", "[cycle][mesh]") {
    Rig r;
    MeshSlots& a = r.node(0);
    MeshSlots& b = r.node(1);
    const std::uint32_t size = 1000;   // 15 whole beats and a part
    a.place(0, 7, tile_bytes(7, size), 1);
    SendMover& e = r.tx(a, "E", {{0, 7, 1, 3, 2}}, {3});
    ReceivePort& w = r.rx(b, 3);
    r.wire(e, w);
    const Cycle cycles = r.run();

    REQUIRE(b.holds(3, 7));
    CHECK(b.bytes(3) == tile_bytes(7, size));
    CHECK(b.reads_left(3) == 2);                            // the residency's reads, as the send stated
    CHECK(a.state(0) == MeshSlots::SlotState::Free);        // its one read was the forward
    CHECK(r.data[0]->counts().arrivals == 16);              // 16 beats
    CHECK(e.counts().busy == 16);                           // one a cycle: the link never starved it
    CHECK(cycles <= 16 + 3);                                // the beats, plus the link's latency
    // The counters: one send, 16 beats through the port, a tile into each store, A's freed.
    CHECK(e.counts().arrivals == 1);
    CHECK(e.counts().completions == 1);
    CHECK(w.counts().completions == 16);
    CHECK(w.counts().occupancy == 0);
    CHECK(a.counts().completions == 1);
    CHECK(a.counts().occupancy == 0);
    CHECK(b.counts().arrivals == 1);
    CHECK(b.counts().occupancy == 1);                       // B's tile is still live
}

TEST_CASE("mesh link: a 1x3 chain, each tile waiting for the middle slot's credit", "[cycle][mesh]") {
    Rig r;
    MeshSlots& a = r.node(0);
    MeshSlots& b = r.node(1);
    MeshSlots& c = r.node(2);
    const std::uint32_t size = 512;   // 8 beats
    for (std::uint32_t t = 0; t < 3; ++t) a.place(t, 10 + t, tile_bytes(10 + t, size), 1);
    // A's channel to B owns one slot, B's slot 5; B forwards each tile on to C's slots 0, 1, 2.
    SendMover& ae = r.tx(a, "E", {{0, 10, 1, 5, 1}, {1, 11, 1, 5, 1}, {2, 12, 1, 5, 1}}, {5});
    SendMover& be = r.tx(b, "E", {{5, 10, 2, 0, 1}, {5, 11, 2, 1, 1}, {5, 12, 2, 2, 1}}, {0, 1, 2});
    ReceivePort& bw = r.rx(b, 3);
    ReceivePort& cw = r.rx(c, 3);
    r.wire(ae, bw);
    r.wire(be, cw);
    const Cycle cycles = r.run();

    for (std::uint32_t t = 0; t < 3; ++t) {
        REQUIRE(c.holds(t, 10 + t));
        CHECK(c.bytes(t) == tile_bytes(10 + t, size));
    }
    CHECK(b.state(5) == MeshSlots::SlotState::Free);
    CHECK(ae.holds_credit(5));                             // the last forward's credit came home
    CHECK(r.data[0]->counts().arrivals == 24);
    // The middle slot serializes the chain: a tile lands in B, then B forwards it, before the next
    // may start. Without the credit's wait, A's three tiles would take 24 cycles end to end.
    CHECK(ae.counts().stalls[static_cast<std::size_t>(Stall::NoCredit)] > 0);
    CHECK(cycles >= 3 * 2 * 8);
}

namespace {

// A centre node and its four neighbours: each neighbour sends the centre a tile, and the centre sends
// each neighbour one, all at once. `reverse` adds the components in the opposite order.
struct Star {
    Rig r;
    MeshSlots* centre = nullptr;
    std::vector<MeshSlots*> around;
    Cycle cycles = 0;

    // The centre reads slots 4..7 and writes slots 0..3: with 8 banks they are 8 banks, and nothing
    // conflicts; with 4, slot k and slot 4 + k share bank k.
    Star(std::uint32_t links, bool reverse, std::uint32_t banks = 8, std::uint32_t bank_ports = 1) {
        const std::uint32_t size = 1024;   // 16 beats
        const char* side[] = {"N", "E", "S", "W"};
        const char* opposite[] = {"S", "W", "N", "E"};
        struct Pending {
            SendMover* from;
            ReceivePort* to;
        };
        std::vector<Pending> wires;
        auto build_centre = [&] {
            centre = &r.node(0, 8, banks, bank_ports);
            for (std::uint32_t k = 0; k < links; ++k) centre->place(4 + k, 100 + k, tile_bytes(100 + k, size), 1);
        };
        auto build_around = [&] {
            for (std::uint32_t k = 0; k < links; ++k) {
                around.push_back(&r.node(1 + k));
                around.back()->place(0, 200 + k, tile_bytes(200 + k, size), 1);
            }
        };
        if (reverse) {
            build_around();
            build_centre();
        } else {
            build_centre();
            build_around();
        }
        for (std::uint32_t i = 0; i < links; ++i) {
            const std::uint32_t k = reverse ? links - 1 - i : i;
            // out: the centre's send mover on side k to the neighbour's opposite receive port, slot 1.
            SendMover& out = r.tx(*centre, side[k], {{4 + k, 100 + k, 1 + k, 1, 1}}, {1});
            ReceivePort& in_n = r.rx(*around[k], (k + 2) % 4);
            // in: the neighbour's send mover back to the centre's receive port k, the centre's slot k.
            SendMover& back = r.tx(*around[k], opposite[k], {{0, 200 + k, 0, k, 1}}, {k});
            ReceivePort& in_c = r.rx(*centre, k);
            wires.push_back({&out, &in_n});
            wires.push_back({&back, &in_c});
        }
        for (const Pending& w : wires) r.wire(*w.from, *w.to);
        cycles = r.run();
    }
};

}  // namespace

TEST_CASE("mesh link: a node's four links in and four out run at once", "[cycle][mesh]") {
    const Star one(1, false), four(4, false);
    CHECK(four.cycles == one.cycles);                     // eight transfers in the time of two
    CHECK(four.centre->bank_conflicts() == 0);            // eight streams in eight banks
    for (std::uint32_t k = 0; k < 4; ++k) {
        REQUIRE(four.centre->holds(k, 200 + k));
        CHECK(four.centre->bytes(k) == tile_bytes(200 + k, 1024));
        REQUIRE(four.around[k]->holds(1, 100 + k));
        CHECK(four.around[k]->bytes(1) == tile_bytes(100 + k, 1024));
    }
    for (const LinkBase* l : four.r.data) CHECK(l->counts().arrivals == 16);
}

TEST_CASE("mesh link: the L3's arbiter serializes only the accesses whose banks conflict", "[cycle][mesh]") {
    const Star free_banks(4, false, 8, 1), shared(4, false, 4, 1), two_ports(4, false, 4, 2);
    // Four banks, one port each: the centre's read of slot 4 + k and its write into slot k meet in
    // bank k, so each bank's two streams take turns.
    CHECK(shared.centre->bank_conflicts() > 0);
    CHECK(shared.cycles > free_banks.cycles);
    for (const auto& b : shared.centre->bank_stats()) {
        CHECK(b.reads == 16);
        CHECK(b.writes == 16);
        CHECK(b.conflicts > 0);
    }
    // Two ports a bank serve both streams at once: no conflict, and the time of the free banks.
    CHECK(two_ports.centre->bank_conflicts() == 0);
    CHECK(two_ports.cycles == free_banks.cycles);
    // Whatever the conflicts, every value arrives.
    for (std::uint32_t k = 0; k < 4; ++k) {
        CHECK(shared.centre->bytes(k) == tile_bytes(200 + k, 1024));
        CHECK(shared.around[k]->bytes(1) == tile_bytes(100 + k, 1024));
    }
}

TEST_CASE("mesh link: four tiles in four banks are read at once", "[cycle][mesh]") {
    // The A, B, C, D of a node: four tiles, four slots in four banks, four movers reading at once.
    Rig r;
    MeshSlots& a = r.node(0, 8, 4, 1);
    const char* side[] = {"N", "E", "S", "W"};
    std::vector<MeshSlots*> to;
    for (std::uint32_t k = 0; k < 4; ++k) {
        a.place(k, 300 + k, tile_bytes(300 + k, 1024), 1);
        to.push_back(&r.node(1 + k));
        SendMover& m = r.tx(a, side[k], {{k, 300 + k, 1 + k, 0, 1}}, {0});
        r.wire(m, r.rx(*to.back(), (k + 2) % 4));
    }
    const Cycle cycles = r.run();
    CHECK(a.bank_conflicts() == 0);
    CHECK(cycles <= 16 + 4);                               // the beats, plus the grant and the link
    for (std::uint32_t k = 0; k < 4; ++k) CHECK(to[k]->bytes(0) == tile_bytes(300 + k, 1024));

    // The same four tiles in slots 0, 4, 1, 5: two banks, so pairs take turns.
    Rig q;
    MeshSlots& b = q.node(0, 8, 4, 1);
    const std::uint32_t slot[] = {0, 4, 1, 5};
    for (std::uint32_t k = 0; k < 4; ++k) {
        b.place(slot[k], 300 + k, tile_bytes(300 + k, 1024), 1);
        MeshSlots& n = q.node(1 + k);
        SendMover& m = q.tx(b, side[k], {{slot[k], 300 + k, 1 + k, 0, 1}}, {0});
        q.wire(m, q.rx(n, (k + 2) % 4));
    }
    const Cycle paired = q.run();
    CHECK(b.bank_conflicts() > 0);
    CHECK(paired >= 2 * 16);
}

TEST_CASE("mesh link: the run does not depend on the order components are added in", "[cycle][mesh]") {
    const Star forward(4, false), backward(4, true);
    CHECK(forward.cycles == backward.cycles);
    for (std::uint32_t k = 0; k < 4; ++k) {
        CHECK(forward.centre->bytes(k) == backward.centre->bytes(k));
        CHECK(forward.around[k]->bytes(1) == backward.around[k]->bytes(1));
    }
}

TEST_CASE("mesh link: a residency of reads 0 is held to the end, however often it is read", "[cycle][mesh]") {
    // P5's broadcast: the edge node keeps its tile (`reads 0`) and pushes it on east and south.
    Rig r;
    MeshSlots& a = r.node(0);
    MeshSlots& e = r.node(1);
    MeshSlots& s = r.node(2);
    a.place(0, 5, tile_bytes(5, 512), 0);
    SendMover& to_e = r.tx(a, "E", {{0, 5, 1, 0, 0}}, {0});
    SendMover& to_s = r.tx(a, "S", {{0, 5, 2, 0, 0}}, {0});
    ReceivePort& ew = r.rx(e, 3);
    ReceivePort& sn = r.rx(s, 0);
    r.wire(to_e, ew);
    r.wire(to_s, sn);
    r.run();
    CHECK(a.holds(0, 5));                                   // read twice, still held
    for (MeshSlots* n : {&e, &s}) {
        REQUIRE(n->holds(0, 5));
        CHECK(n->bytes(0) == tile_bytes(5, 512));
        CHECK(n->reads_left(0) == 0);
    }
    CHECK_FALSE(to_e.holds_credit(0));                      // a held slot's credit never comes back
}

TEST_CASE("mesh link: a mover's state names what it waits for", "[cycle][mesh]") {
    Rig r;
    MeshSlots& a = r.node(0);
    // A Store's send to an engine: no slot credit, so with its tile absent it waits for its tile.
    SendMover::Send store{0, 9, 1, 0, 1};
    store.to_engine = 2;
    SendMover& s = r.tx(a, "N", {store}, {});
    CHECK_THAT(s.describe(), ContainsSubstring("-> engine 2 waiting for its tile"));
    // A send to a slot: with its tile there and no credit, it waits for the credit; without the tile,
    // for the tile, whatever its credits.
    SendMover& e = r.tx(a, "E", {{1, 7, 1, 3, 1}}, {});
    CHECK_THAT(e.describe(), ContainsSubstring("waiting for its tile"));
    a.place(1, 7, tile_bytes(7, 64), 1);
    CHECK_THAT(e.describe(), ContainsSubstring("-> 1:3 waiting for its credit"));
    SendMover& w = r.tx(a, "W", {{1, 7, 1, 3, 1}}, {3});
    CHECK_THAT(w.describe(), ContainsSubstring("ready"));
}

TEST_CASE("mesh link: the refusals", "[cycle][mesh]") {
    const std::uint32_t size = 256;

    SECTION("a write into a live slot") {
        // Two channels both granted the centre's slot 0: a mis-planned program. The second tile's
        // beats land in a slot live with the first's.
        Rig r;
        MeshSlots& c = r.node(0);
        MeshSlots& w = r.node(1);
        MeshSlots& e = r.node(2);
        w.place(0, 1, tile_bytes(1, size), 1);
        e.place(0, 2, tile_bytes(2, size), 1);
        SendMover& from_w = r.tx(w, "E", {{0, 1, 0, 0, 1}}, {0});
        SendMover& from_e = r.tx(e, "W", {{0, 2, 0, 0, 1}}, {0});
        ReceivePort& cw = r.rx(c, 3);
        ReceivePort& ce = r.rx(c, 1);
        r.wire(from_w, cw);
        r.wire(from_e, ce);
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("a write into a live slot"));
    }
    SECTION("a beat for another node") {
        Rig r;
        MeshSlots& a = r.node(0);
        MeshSlots& b = r.node(1);
        a.place(0, 1, tile_bytes(1, size), 1);
        SendMover& e = r.tx(a, "E", {{0, 1, /*to_node*/ 2, 0, 1}}, {0});
        ReceivePort& w = r.rx(b, 3);
        r.wire(e, w);
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("not this one"));
    }
    SECTION("a send whose channel owns no credit for its slot waits; it never takes another free slot") {
        Rig r;
        MeshSlots& a = r.node(0);
        MeshSlots& b = r.node(1);
        a.place(0, 1, tile_bytes(1, size), 1);
        SendMover& e = r.tx(a, "E", {{0, 1, 1, 3, 1}}, {0, 1, 2});   // credits for slots 0-2, not 3
        ReceivePort& w = r.rx(b, 3);
        r.wire(e, w);
        r.sim.set_deadlock_window(100);
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("deadlock"));
        CHECK(b.state(3) == MeshSlots::SlotState::Free);
        CHECK(e.sends_done() == 0);
    }
    SECTION("a send whose source is freed before its last beat") {
        // Slot 0's residency states one read, but two movers read it. E's link runs a beat a cycle and
        // finishes first, freeing the slot; S's, with room for one beat, is still sending.
        Rig r;
        MeshSlots& a = r.node(0);
        MeshSlots& b = r.node(1);
        MeshSlots& c = r.node(2);
        a.place(0, 1, tile_bytes(1, 1024), 1);
        SendMover& e = r.tx(a, "E", {{0, 1, 1, 0, 1}}, {0});
        SendMover& s = r.tx(a, "S", {{0, 1, 2, 0, 1}}, {0});
        ReceivePort& bw = r.rx(b, 3);
        ReceivePort& cn = r.rx(c, 0);
        r.wire(e, bw);
        r.wire(s, cn, 1);
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("before its send finished"));
    }
    SECTION("a store and a mover refuse what they cannot hold") {
        Rig r;
        MeshSlots& a = r.node(0, 2);
        CHECK_THROWS_WITH(a.place(2, 1, tile_bytes(1, size), 1), ContainsSubstring("past its 2"));
        CHECK_THROWS_WITH(r.tx(a, "E", {{5, 1, 1, 0, 1}}, {0}), ContainsSubstring("its node has 2 slots"));
        CHECK_THROWS_WITH(r.tx(a, "E", {}, {0, 0}), ContainsSubstring("given twice"));
    }
}

TEST_CASE("mesh link: two last reads in one clock credit the same reader, whatever their order (#1023)", "[cycle][mesh]") {
    // Two read ports a bank, so two readers can finish a tile in one commit. The slot's credit names its last reader,
    // which must not be whichever component the simulator evaluated last.
    const EventRef a{EventRef::Unit::Send, 1, 0, 0}, b{EventRef::Unit::Mover, 0, 3, 0};
    for (const bool a_first : {true, false}) {
        CAPTURE(a_first);
        Rig r;
        MeshSlots& s = r.node(0, 8, 4, 2);
        MeshBeat beat{1, 0, 0, 9, 0, 64, 2, 5, tile_bytes(9, 64), std::nullopt, EventRef{EventRef::Unit::Dma, 0, 0, EventRef::kPeriphery}};
        s.write(0, beat);
        s.commit(0);
        REQUIRE(s.holds(0, 9));
        CHECK(s.ready_cause(0).first == beat.by);   // its producer, as its beats name it
        s.finish_read(0, 9, a_first ? a : b);
        s.finish_read(0, 9, a_first ? b : a);
        s.commit(1);
        const auto freed = s.credit(0);
        REQUIRE(freed);
        CHECK(freed->by == a);   // Send (4) sorts after Mover (1): the same last reader either way
    }
}
