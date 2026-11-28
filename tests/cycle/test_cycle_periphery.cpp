// ============================================================================
// tests/cycle/test_cycle_periphery.cpp
// The periphery ring on the cycle core (#618, step 3b; docs/plans/noc-rework-mesh-periphery.md §3.3),
// on the 2x2 DMM deck's ten stops (eight edge ports, two memory controllers):
//   - every payload reaches its stop once, the shorter way round;
//   - under saturation the bubble rule keeps a free slot on both rings, and holds injections back;
//   - the refusals: an edge-to-edge or controller-to-controller flow, a one-block queue;
//   - end to end, across two clock domains: a DMA engine's stand-in on the controllers' clock sends
//     two tiles over the data ring to node 3's edge port, through the clock crossing, into one slot;
//     the slot's credit comes back over its crossing and the credit ring, so the second tile waits for
//     it; node 3's send mover forwards each tile on into node 2, values intact;
//   - the same run twice gives the same cycles.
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
#include <sw/kpu/cycle/periphery/periphery_ring.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/platform/mesh_layout.hpp>

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
using namespace sw::kpu::program::platform;
using Catch::Matchers::ContainsSubstring;

namespace {

constexpr Picoseconds kLimit = 50'000'000;

MeshLayout layout_2x2() {
    static const DeploymentSpec spec = read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    std::string why;
    auto L = MeshLayout::of(spec.device(0), &why);
    REQUIRE(L.has_value());
    return *L;
}

std::vector<std::uint8_t> tile_bytes(std::uint64_t tile, std::uint32_t n) {
    std::vector<std::uint8_t> b(n);
    for (std::uint32_t i = 0; i < n; ++i) b[i] = static_cast<std::uint8_t>(tile * 13 + i * 5 + 1);
    return b;
}

// A test payload: where it goes, and a tag to find it by.
struct Probe {
    std::uint64_t id = 0;
    std::uint32_t dst = 0;
    std::uint32_t tag = 0;
};

// Pushes its probes in order, while its link has a credit.
class Injector : public Component {
public:
    Injector(std::string name, Domain& d, std::vector<Probe> probes) : Component(std::move(name), d), probes_(std::move(probes)) {}
    void connect(Link<Probe>& out) { out_ = &out; }
    void evaluate(Cycle now) override {
        if (next_ < probes_.size() && out_->can_push(now)) {
            out_->push(now, probes_[next_++]);
            counters().busy();
        }
    }
    [[nodiscard]] bool idle() const override { return next_ == probes_.size(); }
    void reset() override { next_ = 0; }

private:
    std::vector<Probe> probes_;
    Link<Probe>* out_ = nullptr;
    std::size_t next_ = 0;
};

// Takes everything that arrives, every cycle.
class Sink : public Component {
public:
    Sink(std::string name, Domain& d, std::uint32_t stop) : Component(std::move(name), d), stop_(stop) {}
    void connect(Link<Probe>& in) { in_ = &in; }
    void evaluate(Cycle now) override {
        while (in_->can_pop(now)) {
            const Probe p = in_->pop(now);
            CHECK(p.dst == stop_);
            got.push_back(p.tag);
            counters().busy();
        }
    }
    [[nodiscard]] bool idle() const override { return true; }
    void reset() override { got.clear(); }
    std::vector<std::uint32_t> got;

private:
    std::uint32_t stop_;
    Link<Probe>* in_ = nullptr;
};

// A ring of probes on the 2x2's stops: one injector and one sink per stop.
struct ProbeRing {
    Simulator sim;
    Domain& mc = sim.add_domain(Domain::from_ghz("mc", 1.6));
    MeshLayout L = layout_2x2();
    std::unique_ptr<PeripheryRing<Probe>> ring;
    std::vector<Sink*> sinks;

    ProbeRing(const std::vector<std::vector<Probe>>& from, typename PeripheryRing<Probe>::Config cfg = {}) {
        const std::uint32_t n = static_cast<std::uint32_t>(L.stops().size());
        ring = std::make_unique<PeripheryRing<Probe>>(sim, mc, "ring", L.stops(), cfg,
                                                      [](const Probe& p) { return p.dst; },
                                                      [](const Probe&) { return 0u; }, std::vector<std::uint32_t>(n, 1));
        for (std::uint32_t i = 0; i < n; ++i) {
            auto& inj = sim.add<Injector>("inj" + std::to_string(i), mc, from.at(i));
            auto& sink = sim.add<Sink>("sink" + std::to_string(i), mc, i);
            auto& in = sim.link<Probe>("inj" + std::to_string(i) + "->ring", inj, ring->stop(i), 2);
            auto& out = sim.link<Probe>("ring->sink" + std::to_string(i), ring->stop(i), sink, 2);
            inj.connect(in);
            sink.connect(out);
            ring->stop(i).connect_local(0, &in, &out);
            sinks.push_back(&sink);
        }
    }
    std::uint32_t distance(std::uint32_t a, std::uint32_t b) const {
        const std::uint32_t n = static_cast<std::uint32_t>(L.stops().size());
        const std::uint32_t cw = (b + n - a) % n;
        return std::min(cw, n - cw);
    }
};

std::vector<std::uint32_t> edge_stops(const MeshLayout& L) {
    std::vector<std::uint32_t> v;
    for (std::uint32_t i = 0; i < L.stops().size(); ++i)
        if (L.stops()[i].kind == PeripheryStop::Kind::EdgePort) v.push_back(i);
    return v;
}
std::vector<std::uint32_t> mc_stops(const MeshLayout& L) {
    std::vector<std::uint32_t> v;
    for (std::uint32_t i = 0; i < L.stops().size(); ++i)
        if (L.stops()[i].kind == PeripheryStop::Kind::Controller) v.push_back(i);
    return v;
}

}  // namespace

TEST_CASE("periphery ring: every payload reaches its stop once, the shorter way round", "[cycle][periphery]") {
    const MeshLayout L = layout_2x2();
    REQUIRE(L.stops().size() == 10);
    const auto edges = edge_stops(L), mcs = mc_stops(L);
    REQUIRE(mcs.size() == 2);
    std::vector<std::vector<Probe>> from(L.stops().size());
    std::map<std::uint32_t, std::uint32_t> want;   // tag -> stop
    std::uint32_t tag = 0;
    std::uint64_t expect_forwarded = 0;
    auto add = [&](std::uint32_t a, std::uint32_t b, const ProbeRing* r) {
        from[a].push_back({tag, b, tag});
        want[tag++] = b;
        if (r) expect_forwarded += r->distance(a, b) - 1;
    };
    // Every controller to every edge port, and every edge port to each controller.
    {
        const ProbeRing shape({std::vector<std::vector<Probe>>(L.stops().size())});
        for (std::uint32_t m : mcs)
            for (std::uint32_t e : edges) add(m, e, &shape);
        for (std::uint32_t e : edges)
            for (std::uint32_t m : mcs) add(e, m, &shape);
    }
    ProbeRing r(from);
    REQUIRE(r.sim.run_until_idle(kLimit));
    std::map<std::uint32_t, std::uint32_t> got;
    for (std::uint32_t i = 0; i < r.sinks.size(); ++i)
        for (std::uint32_t t : r.sinks[i]->got) CHECK(got.emplace(t, i).second);   // once
    CHECK(got == want);
    const RingCounts c = r.ring->counts();
    CHECK(c.injected == want.size());
    CHECK(c.ejected == want.size());
    CHECK(c.forwarded == expect_forwarded);   // each took the shorter way: its distance's hops, no more
}

TEST_CASE("periphery ring: under saturation the bubble keeps a free slot on both rings", "[cycle][periphery]") {
    const MeshLayout L = layout_2x2();
    const auto edges = edge_stops(L), mcs = mc_stops(L);
    std::vector<std::vector<Probe>> from(L.stops().size());
    std::uint32_t tag = 0;
    for (int round = 0; round < 24; ++round) {
        for (std::uint32_t m : mcs)
            for (std::uint32_t e : edges) from[m].push_back({tag, e, tag}), ++tag;
        for (std::uint32_t e : edges) from[e].push_back({tag, mcs[round % 2], tag}), ++tag;
    }
    ProbeRing r(from);
    REQUIRE(r.sim.run_until_idle(kLimit));   // the free-slot check runs every cycle
    std::size_t delivered = 0;
    for (const Sink* s : r.sinks) delivered += s->got.size();
    CHECK(delivered == tag);
    const RingCounts c = r.ring->counts();
    CHECK(c.bubble_waits > 0);                    // injections were held back for the bubble
    CHECK(r.ring->peak() < L.stops().size() * 2);
    CHECK(r.ring->peak() >= L.stops().size());    // and the ring was busy, not idle
}

namespace {
std::vector<std::vector<Probe>> saturating(const MeshLayout& L) {
    const auto edges = edge_stops(L), mcs = mc_stops(L);
    std::vector<std::vector<Probe>> from(L.stops().size());
    std::uint32_t tag = 0;
    for (int round = 0; round < 24; ++round) {
        for (std::uint32_t m : mcs)
            for (std::uint32_t e : edges) from[m].push_back({tag, e, tag}), ++tag;
        for (std::uint32_t e : edges) from[e].push_back({tag, mcs[round % 2], tag}), ++tag;
    }
    return from;
}
}  // namespace

TEST_CASE("periphery ring: the peak is measured whatever the checks, and a reset clears it", "[cycle][periphery]") {
    const MeshLayout L = layout_2x2();
    SECTION("with the checks off") {
        ProbeRing r(saturating(L));
        r.sim.set_checks(false);
        REQUIRE(r.sim.run_until_idle(kLimit));
        CHECK(r.ring->peak() >= L.stops().size());
    }
    SECTION("without the bubble rule") {
        ProbeRing r(saturating(L), {2, false});
        REQUIRE(r.sim.run_until_idle(kLimit));
        CHECK(r.ring->peak() >= L.stops().size());
    }
    SECTION("a reset starts the measures afresh, and the run again gives the same") {
        ProbeRing r(saturating(L));
        REQUIRE(r.sim.run_until_idle(kLimit));
        const std::size_t peak = r.ring->peak();
        const RingCounts c = r.ring->counts();
        REQUIRE(peak > 0);
        r.sim.reset();
        CHECK(r.ring->peak() == 0);
        CHECK(r.ring->counts().injected == 0);
        REQUIRE(r.sim.run_until_idle(kLimit));
        CHECK(r.ring->peak() == peak);
        CHECK(r.ring->counts().forwarded == c.forwarded);
        CHECK(r.ring->counts().bubble_waits == c.bubble_waits);
    }
}

TEST_CASE("periphery ring: the refusals", "[cycle][periphery]") {
    const MeshLayout L = layout_2x2();
    const auto edges = edge_stops(L), mcs = mc_stops(L);
    SECTION("an edge-to-edge flow: the mesh's wraparound is not carried") {
        std::vector<std::vector<Probe>> from(L.stops().size());
        from[edges[0]].push_back({0, edges[3], 0});
        ProbeRing r(from);
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("both edge ports: the periphery carries DMA flows only"));
    }
    SECTION("a controller-to-controller flow") {
        std::vector<std::vector<Probe>> from(L.stops().size());
        from[mcs[0]].push_back({0, mcs[1], 0});
        ProbeRing r(from);
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("both controllers"));
    }
    SECTION("a one-block queue, which leaves no room for the bubble") {
        Simulator sim;
        Domain& mc = sim.add_domain(Domain::from_ghz("mc", 1.6));
        CHECK_THROWS_WITH((PeripheryRing<Probe>(sim, mc, "ring", L.stops(), {1, true}, [](const Probe& p) { return p.dst; },
                                                [](const Probe&) { return 0u; },
                                                std::vector<std::uint32_t>(L.stops().size(), 1))),
                          ContainsSubstring("needs two blocks"));
    }
}

namespace {

// Rung A2 and A3 of the retirement plan's ladder, by hand: DMA (its stand-in) -> data ring -> edge
// port -> crossing -> node 3's receive port -> slot; node 3's send mover -> node 2. The credit goes
// back over the crossing and the credit ring.
struct EndToEnd {
    Simulator sim;
    Domain& mc = sim.add_domain(Domain::from_ghz("mc", 1.6));
    Domain& kpu = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    MeshLayout L = layout_2x2();
    PeripheryMap map{L};
    std::unique_ptr<PeripheryRing<MeshBeat>> data;
    std::unique_ptr<PeripheryRing<MeshCredit>> credits;
    MeshSlots* buffer = nullptr;
    MeshSlots* node2 = nullptr;
    MeshSlots* node3 = nullptr;
    SendMover* engine = nullptr;
    SendMover* forward = nullptr;
    static constexpr std::uint32_t kPer = 2;      // DMA engines per controller (the deck's)
    static constexpr std::uint32_t kSize = 1024;  // 16 beats a tile

    EndToEnd() {
        const std::uint32_t n = static_cast<std::uint32_t>(L.stops().size());
        std::vector<std::uint32_t> locals(n);
        for (std::uint32_t i = 0; i < n; ++i) locals[i] = L.stops()[i].kind == PeripheryStop::Kind::Controller ? kPer : 1;
        const PeripheryMap* m = &map;
        data = std::make_unique<PeripheryRing<MeshBeat>>(
            sim, mc, "periphery", L.stops(), PeripheryRing<MeshBeat>::Config{},
            [m](const MeshBeat& b) { return m->port_stop(*m->load_port(b.node)); }, [](const MeshBeat&) { return 0u; },
            locals);
        credits = std::make_unique<PeripheryRing<MeshCredit>>(
            sim, mc, "periphery.credit", L.stops(), PeripheryRing<MeshCredit>::Config{},
            [m](const MeshCredit& c) { return m->controller_stop(c.to / kPer); },
            [](const MeshCredit& c) { return c.to % kPer; }, locals);

        // Engine 1 (controller 0's second): its staging buffer holds two tiles.
        buffer = &sim.add<MeshSlots>("dma1.buffer", mc, MeshSlots::Config{99, 2, 4096, 1});
        buffer->place(0, 40, tile_bytes(40, kSize), 1);
        buffer->place(1, 41, tile_bytes(41, kSize), 1);
        // Both into node 3's slot 2, the channel's only one: the second waits for the first's credit.
        engine = &sim.add<SendMover>("dma1", mc, *buffer, 0,
                                     std::vector<SendMover::Send>{{0, 40, 3, 2, 1}, {1, 41, 3, 2, 1}},
                                     std::vector<std::uint32_t>{2}, 1);
        node3 = &sim.add<MeshSlots>("node3", kpu, MeshSlots::Config{3, 8, 4096, 4});
        node2 = &sim.add<MeshSlots>("node2", kpu, MeshSlots::Config{2, 8, 4096, 4});
        auto& rx3 = sim.add<ReceivePort>("node3.rx1", kpu, *node3, 1);   // its east side: the edge
        auto& rx2 = sim.add<ReceivePort>("node2.rx1", kpu, *node2, 1);   // from its east neighbour
        forward = &sim.add<SendMover>("node3.bm_W", kpu, *node3, 3,
                                      std::vector<SendMover::Send>{{2, 40, 2, 0, 1}, {2, 41, 2, 1, 1}},
                                      std::vector<std::uint32_t>{0, 1});

        const std::uint32_t mc0 = map.controller_stop(0);
        const std::uint32_t edge = map.port_stop(*map.load_port(3));
        auto& to_ring = sim.link<MeshBeat>("dma1->periphery", *engine, data->stop(mc0), 2);
        auto& back = sim.link<MeshCredit>("periphery.credit->dma1", credits->stop(mc0), *engine, 2);
        engine->connect(to_ring, back);
        data->stop(mc0).connect_local(1, &to_ring, nullptr);
        credits->stop(mc0).connect_local(1, nullptr, &back);
        // The edge port: the one clock crossing of the flow, each way.
        auto& in3 = sim.crossing<MeshBeat>("periphery->node3.rx1", data->stop(edge), rx3, 2);
        auto& cr3 = sim.crossing<MeshCredit>("node3.rx1->periphery.credit", rx3, credits->stop(edge), 2);
        data->stop(edge).connect_local(0, nullptr, &in3);
        credits->stop(edge).connect_local(0, &cr3, nullptr);
        rx3.connect(in3, cr3);
        auto& l32 = sim.link<MeshBeat>("node3.bm_W->node2.rx1", *forward, rx2, 2);
        auto& c23 = sim.link<MeshCredit>("node2.rx1->node3.bm_W.credit", rx2, *forward, 2);
        forward->connect(l32, c23);
        rx2.connect(l32, c23);
    }
};

}  // namespace

TEST_CASE("periphery ring: a DMA flow to an edge node and on, its credit back over the credit ring",
          "[cycle][periphery][mesh]") {
    const PeripheryMap probe(layout_2x2());   // built from a temporary: the map keeps no reference to it
    REQUIRE(probe.load_port(3).has_value());
    CHECK(probe.load_port(0) == probe.load_port(0));
    CHECK(*probe.load_port(3) != *probe.load_port(0));
    EndToEnd e;
    REQUIRE(e.sim.run_until_idle(kLimit));
    for (std::uint32_t t = 0; t < 2; ++t) {
        REQUIRE(e.node2->holds(t, 40 + t));
        CHECK(e.node2->bytes(t) == tile_bytes(40 + t, EndToEnd::kSize));
    }
    CHECK(e.node3->state(2) == MeshSlots::SlotState::Free);
    CHECK(e.engine->holds_credit(2));                     // the second tile's credit came home too
    CHECK(e.engine->counts().stalls[static_cast<std::size_t>(Stall::NoCredit)] > 0);   // it waited for the first's
    const RingCounts d = e.data->counts(), c = e.credits->counts();
    CHECK(d.injected == 32);
    CHECK(d.ejected == 32);
    CHECK(c.injected == 2);
    CHECK(c.ejected == 2);
}

TEST_CASE("periphery ring: the same run twice gives the same cycles", "[cycle][periphery]") {
    EndToEnd a, b;
    REQUIRE(a.sim.run_until_idle(kLimit));
    REQUIRE(b.sim.run_until_idle(kLimit));
    CHECK(a.sim.now() == b.sim.now());
    CHECK(a.kpu.cycle() == b.kpu.cycle());
    CHECK(a.mc.cycle() == b.mc.cycle());
}
