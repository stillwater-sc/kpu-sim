#pragma once
// ============================================================================
// include/sw/kpu/cycle/periphery/periphery_ring.hpp
// The periphery ring on the cycle core (#618, step 3b; docs/plans/noc-rework-mesh-periphery.md §3.3):
// the one routed fabric of the DMM machine, around the mesh, joining the memory controllers' DMA
// engines to the mesh's edge ports. It runs on the memory controllers' clock (memory.controller_ghz).
//
// THE STOPS are MeshLayout::stops(), clockwise from edge port 0: every edge port and every memory
// controller, in ring order. A stop has a link to each neighbour stop in each direction, so the
// ring is two unidirectional rings, clockwise and counter-clockwise; each link's capacity is the
// stop input's queue (periphery.queue_blocks), and the sender holds its credits. A stop also has
// local links: injections from the components attached there (a controller's DMA engines; an edge
// port's node) and ejections to them.
//
// ONE RING, ONE PAYLOAD. The template carries any payload: the data ring carries MeshBeats, the
// credit ring MeshCredits (§7, decision 2: credits on a ring of their own, on the same stops, routed
// the same way). `route` names a payload's destination stop, and `local` the ejection link it leaves
// by there.
//
// ROUTING. An injected payload goes the shorter way round to its destination stop, clockwise on a
// tie; a payload on a ring stays on it until it is ejected at its stop.
//
// ONLY DMA FLOWS (§7, decision 5 of docs/plans/distributed-csp-programs.md; check D2): a payload
// goes between an edge port and a memory controller, either way. One between two edge ports (the
// mesh's wraparound) or two controllers is refused at injection.
//
// THE BUBBLE RULE, ported from the folded torus's hub (noc/noc_hub.hpp). A payload that ENTERS the
// ring, at its injection, may take a slot in the next queue only if a second slot stays free there:
// it needs two credits. One continuing along the ring needs one. So each unidirectional ring always
// keeps a free slot, a payload on it can always move, and with sinks that drain no cycle of waits
// forms. PeripheryRing checks the free slot on both rings every cycle, and measures their peak
// occupancy every cycle whether or not the checks run.
//
// ARBITRATION is greedy and stateless, as the hub's: each output (clockwise, counter-clockwise, then
// the ejections) takes the oldest payload (born, then id) at the head of an input that is routed to
// it and that its credits allow. A payload on the ring was born before any being injected now, so
// ring traffic goes first. Each input gives at most one payload a cycle, and each output takes at
// most one.
//
// COUNTERS. A payload forwarded, injected or ejected is an arrival and a completion (a stop holds
// nothing: its queues are its input links). A stop is busy in a cycle it moves one, stalled (no
// credit) when a head waited for its output's credits. ring() adds the moves and the bubble waits.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/platform/mesh_layout.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

using program::platform::PeripheryStop;

template <class T>
struct RingFlit {
    std::uint64_t id = 0;        // unique per ring, for the trace
    Cycle born = 0;              // the cycle it was injected
    std::uint32_t src = 0, dst = 0;
    T item;
};

struct RingCounts {
    std::uint64_t forwarded = 0, injected = 0, ejected = 0;
    std::uint64_t bubble_waits = 0;   // an injection that had one credit and needed two
};

template <class T>
class RingStop : public Component {
public:
    using Route = std::function<std::uint32_t(const T&)>;
    enum Dir : std::size_t { Cw = 0, Ccw = 1 };

    RingStop(std::string name, Domain& d, std::uint32_t index, std::vector<PeripheryStop::Kind> kinds, bool bubble,
             Route route, Route local, std::uint32_t locals, std::shared_ptr<std::uint64_t> ids)
        : Component(std::move(name), d), index_(index), kinds_(std::move(kinds)), bubble_(bubble),
          route_(std::move(route)), local_(std::move(local)), inject_(locals, nullptr), eject_(locals, nullptr),
          ids_(std::move(ids)) {}

    void connect_ring(Dir dir, Link<RingFlit<T>>& in, Link<RingFlit<T>>& out) {
        in_[dir] = &in;
        out_[dir] = &out;
    }
    // Local link k: its injections into the ring and its ejections from it. Either may be absent.
    void connect_local(std::uint32_t k, Link<T>* inject, Link<T>* eject) {
        inject_.at(k) = inject;
        eject_.at(k) = eject;
    }

    void evaluate(Cycle now) override {
        for (std::size_t d = 0; d < 2; ++d)
            if (!in_[d] || !out_[d]) throw std::logic_error(where(now) + ": its ring links are not connected");
        const std::size_t outs = 2 + eject_.size();
        struct Head {
            std::size_t in;       // 0, 1: a ring input; 2 + k: local injection k
            std::size_t out;      // 0, 1: a ring direction; 2 + k: ejection k
            RingFlit<T> flit;     // a copy for the order; the payload moves when granted
            bool enters;
        };
        std::vector<Head> heads;
        for (std::size_t d = 0; d < 2; ++d)
            if (in_[d]->can_pop(now)) {
                const RingFlit<T>& f = in_[d]->peek(now);
                heads.push_back({d, f.dst == index_ ? 2 + eject_of(f.item, now) : d, f, false});
            }
        for (std::size_t k = 0; k < inject_.size(); ++k)
            if (inject_[k] && inject_[k]->can_pop(now)) {
                const T& item = inject_[k]->peek(now);
                RingFlit<T> f{0, now, index_, route_(item), item};
                check_flow(f, now);
                heads.push_back({2 + k, direction(f.dst), std::move(f), true});
            }
        std::stable_sort(heads.begin(), heads.end(), [](const Head& a, const Head& b) {
            return a.flit.born != b.flit.born ? a.flit.born < b.flit.born : a.flit.id < b.flit.id;
        });
        bool moved = false, waited = false;
        std::vector<bool> taken(heads.size(), false);
        for (std::size_t o = 0; o < outs; ++o) {
            for (std::size_t h = 0; h < heads.size(); ++h) {
                if (taken[h] || heads[h].out != o) continue;
                const bool ring = o < 2;
                if (!ring && !eject_[o - 2])
                    throw std::logic_error(where(now) + ": a payload for ejection " + std::to_string(o - 2) +
                                           ", which has no link");
                const std::size_t need = ring && bubble_ && heads[h].enters ? 2 : 1;
                const std::size_t have = ring ? out_[o]->credits(now) : eject_[o - 2]->credits(now);
                if (have < need) {
                    waited = true;
                    if (need == 2 && have == 1) ++counts_.bubble_waits;
                    continue;
                }
                RingFlit<T> f = take(heads[h].in, now);
                if (ring) {
                    if (heads[h].enters) {
                        f.id = ++*ids_;
                        ++counts_.injected;
                    } else {
                        ++counts_.forwarded;
                    }
                    out_[o]->push(now, std::move(f));
                } else {
                    eject_[o - 2]->push(now, std::move(f.item));
                    ++counts_.ejected;
                }
                taken[h] = true;
                counters().accept();
                counters().complete();
                moved = true;
                break;
            }
        }
        if (moved) counters().busy();
        else if (waited) counters().stall(Stall::NoCredit);
    }

    [[nodiscard]] bool idle() const override { return true; }   // it holds nothing: its queues are links
    // The ring's own end-of-cycle work (its occupancy) and its reset, run by the stop that carries them.
    void commit(Cycle now) override {
        if (on_commit_) on_commit_(now);
    }
    void reset() override {
        counts_ = {};
        if (on_reset_) on_reset_();
    }
    void on_commit(std::function<void(Cycle)> f) { on_commit_ = std::move(f); }
    void on_reset(std::function<void()> f) { on_reset_ = std::move(f); }
    [[nodiscard]] const RingCounts& ring() const { return counts_; }
    [[nodiscard]] std::uint32_t index() const { return index_; }

private:
    [[nodiscard]] std::string where(Cycle now) const {
        return "cycle::RingStop " + name() + " at cycle " + std::to_string(now);
    }
    [[nodiscard]] std::size_t stops() const { return kinds_.size(); }
    [[nodiscard]] std::size_t direction(std::uint32_t dst) const {
        const std::size_t n = stops();
        const std::size_t cw = (dst + n - index_) % n, ccw = (index_ + n - dst) % n;
        return cw <= ccw ? Cw : Ccw;
    }
    std::size_t eject_of(const T& item, Cycle now) const {
        const std::uint32_t k = local_(item);
        if (k >= eject_.size())
            throw std::logic_error(where(now) + ": a payload for ejection " + std::to_string(k) + " of " +
                                   std::to_string(eject_.size()));
        return k;
    }
    void check_flow(const RingFlit<T>& f, Cycle now) const {
        if (f.dst >= stops())
            throw std::logic_error(where(now) + ": a payload for stop " + std::to_string(f.dst) + " of " +
                                   std::to_string(stops()));
        if (f.dst == index_) throw std::logic_error(where(now) + ": a payload injected for its own stop");
        if (kinds_[f.src] == kinds_[f.dst])
            throw std::logic_error(where(now) + ": a payload from stop " + std::to_string(f.src) + " to stop " +
                                   std::to_string(f.dst) + ", both " +
                                   (kinds_[f.src] == PeripheryStop::Kind::EdgePort ? "edge ports" : "controllers") +
                                   ": the periphery carries DMA flows only, between a controller and an edge port");
    }
    RingFlit<T> take(std::size_t in, Cycle now) {
        if (in < 2) return in_[in]->pop(now);
        T item = inject_[in - 2]->pop(now);
        return RingFlit<T>{0, now, index_, route_(item), std::move(item)};
    }

    std::uint32_t index_;
    std::vector<PeripheryStop::Kind> kinds_;
    bool bubble_;
    Route route_, local_;
    Link<RingFlit<T>>* in_[2] = {nullptr, nullptr};
    Link<RingFlit<T>>* out_[2] = {nullptr, nullptr};
    std::vector<Link<T>*> inject_, eject_;
    std::shared_ptr<std::uint64_t> ids_;
    RingCounts counts_;
    std::function<void(Cycle)> on_commit_;
    std::function<void()> on_reset_;
};

// The ring: one stop per PeripheryStop, both directions' links, and the free-slot check.
template <class T>
class PeripheryRing {
public:
    struct Config {
        std::uint32_t queue_blocks = 2;   // periphery.queue_blocks
        bool bubble = true;
        std::string network = {};         // the ring links' network in the structure record (LinkBase::network)
    };
    using Route = typename RingStop<T>::Route;

    // `locals[i]`: how many local links stop i has.
    PeripheryRing(Simulator& sim, Domain& d, const std::string& name, const std::vector<PeripheryStop>& stops, Config cfg,
                  Route route, Route local, std::vector<std::uint32_t> locals)
        : state_(std::make_shared<State>()) {
        if (stops.size() < 2) throw std::invalid_argument("cycle::PeripheryRing " + name + ": fewer than two stops");
        if (cfg.queue_blocks < 2)
            throw std::invalid_argument("cycle::PeripheryRing " + name +
                                        ": a stop's queue needs two blocks, one for the block and one for the bubble");
        if (locals.size() != stops.size())
            throw std::invalid_argument("cycle::PeripheryRing " + name + ": a local link count per stop");
        std::vector<PeripheryStop::Kind> kinds;
        for (const PeripheryStop& s : stops) kinds.push_back(s.kind);
        auto ids = std::make_shared<std::uint64_t>(0);
        for (std::uint32_t i = 0; i < stops.size(); ++i) {
            const std::string label = (stops[i].kind == PeripheryStop::Kind::EdgePort ? "port" : "mc") +
                                      std::to_string(stops[i].of);
            stops_.push_back(&sim.add<RingStop<T>>(name + "." + label, d, i, kinds, cfg.bubble, route, local, locals[i], ids));
        }
        const std::uint32_t n = static_cast<std::uint32_t>(stops_.size());
        std::vector<Link<RingFlit<T>>*> cw(n), ccw(n);   // cw[i]: i -> i+1; ccw[i]: i -> i-1
        for (std::uint32_t i = 0; i < n; ++i) {
            RingStop<T>& a = *stops_[i];
            RingStop<T>& next = *stops_[(i + 1) % n];
            RingStop<T>& prev = *stops_[(i + n - 1) % n];
            cw[i] = &sim.link<RingFlit<T>>(a.name() + "->" + next.name() + ".cw", a, next, cfg.queue_blocks);
            ccw[i] = &sim.link<RingFlit<T>>(a.name() + "->" + prev.name() + ".ccw", a, prev, cfg.queue_blocks);
            cw[i]->set_network(cfg.network);
            ccw[i]->set_network(cfg.network);
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            stops_[i]->connect_ring(RingStop<T>::Cw, *cw[(i + n - 1) % n], *cw[i]);
            stops_[i]->connect_ring(RingStop<T>::Ccw, *ccw[(i + 1) % n], *ccw[i]);
        }
        state_->rings = {cw, ccw};
        state_->domain = &d;
        state_->name = name;
        state_->slots = std::size_t(n) * cfg.queue_blocks;
        state_->ids = ids;
        // The occupancy is measured every cycle, whatever the checks: stop 0 carries it, at commit,
        // when the cycle's pushes and pops are all in the links. The free slot is a check.
        auto st = state_;
        stops_[0]->on_commit([st](Cycle now) { st->measure(now); });
        stops_[0]->on_reset([st] { st->clear(); });
        if (cfg.bubble) sim.add_invariant(name + " keeps a free slot on each ring", [st] { st->check(); });
    }

    [[nodiscard]] RingStop<T>& stop(std::uint32_t i) const { return *stops_.at(i); }
    [[nodiscard]] std::size_t size() const { return stops_.size(); }
    // The most payloads either ring held at the end of a cycle.
    [[nodiscard]] std::size_t peak() const { return state_->peak; }
    [[nodiscard]] RingCounts counts() const {
        RingCounts c;
        for (const RingStop<T>* s : stops_) {
            c.forwarded += s->ring().forwarded;
            c.injected += s->ring().injected;
            c.ejected += s->ring().ejected;
            c.bubble_waits += s->ring().bubble_waits;
        }
        return c;
    }

private:
    struct State {
        std::vector<std::vector<Link<RingFlit<T>>*>> rings;
        const Domain* domain = nullptr;
        std::string name;
        std::size_t slots = 0, peak = 0;
        std::shared_ptr<std::uint64_t> ids;
        Cycle checked = ~Cycle{0};
        [[nodiscard]] std::size_t held(std::size_t r, Cycle now) const {
            std::size_t n = 0;
            for (Link<RingFlit<T>>* l : rings[r]) n += l->in_flight(now) + l->buffered(now);
            return n;
        }
        void measure(Cycle now) {
            for (std::size_t r = 0; r < rings.size(); ++r) peak = std::max(peak, held(r, now));
        }
        void clear() {
            peak = 0;
            checked = ~Cycle{0};
            *ids = 0;
        }
        void check() {
            if (domain->cycle() == 0) return;
            const Cycle now = domain->cycle() - 1;
            if (now == checked) return;
            checked = now;
            for (std::size_t r = 0; r < rings.size(); ++r) {
                const std::size_t held = this->held(r, now);
                if (held >= slots)
                    throw std::logic_error(name + "'s " + (r == 0 ? "clockwise" : "counter-clockwise") + " ring holds " +
                                           std::to_string(held) + " payloads in its " + std::to_string(slots) +
                                           " slots: no bubble left");
            }
        }
    };
    std::vector<RingStop<T>*> stops_;
    std::shared_ptr<State> state_;
};

// Where the DMM machine's DMA flows join the ring, from its MeshLayout: each edge port's stop, each
// controller's, and the edge port a node's Loads arrive at. That port is the node's first side of W,
// N, E, S on the edge: the rule distributed_coverage.hpp measures by, so the timing and the coverage
// report charge the same ports.
class PeripheryMap {
public:
    // Everything is read from `L` here: the map keeps no reference to it.
    explicit PeripheryMap(const program::platform::MeshLayout& L) {
        using program::platform::Edge;
        port_stop_.assign(L.edge_ports().size(), 0);
        mc_stop_.assign(L.controller_count(), 0);
        for (std::uint32_t i = 0; i < L.stops().size(); ++i) {
            const PeripheryStop& s = L.stops()[i];
            (s.kind == PeripheryStop::Kind::EdgePort ? port_stop_ : mc_stop_).at(s.of) = i;
        }
        for (std::uint32_t t = 0; t < L.node_count(); ++t) {
            std::optional<std::uint32_t> port;
            for (const Edge e : {Edge::W, Edge::N, Edge::E, Edge::S})
                if (const auto p = L.edge_port(t, e)) {
                    port = static_cast<std::uint32_t>(*p);
                    break;
                }
            load_port_.push_back(port);
        }
    }
    [[nodiscard]] std::uint32_t port_stop(std::uint32_t port) const { return port_stop_.at(port); }
    [[nodiscard]] std::uint32_t controller_stop(std::uint32_t mc) const { return mc_stop_.at(mc); }
    // The edge port node t's Loads arrive at; a node off the edge has none.
    [[nodiscard]] std::optional<std::uint32_t> load_port(std::uint32_t t) const { return load_port_.at(t); }

private:
    std::vector<std::uint32_t> port_stop_, mc_stop_;
    std::vector<std::optional<std::uint32_t>> load_port_;
};

}  // namespace sw::kpu::cycle
