#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_transactional.hpp
// L-T1 on csp 2 (the one-format migration's M3b; the user's revision of D3, 2026-12-05,
// docs/plans/parametric-domain-flow-program.md §4.1). L-T1 moves whole tiles: the first transaction view of the
// machine, at a complexity a person can check, since anyone can work out roughly how many clocks a tile move takes.
// It feeds the tile-flow view. On csp 2 every action is already a tile move on a named process, channel and slots,
// so L-T1 is native to the format.
//
// THE COSTS ARE THE FLAT L-T1'S (retired with the flat format, M6-4), leg for leg, from the same device descriptor,
// except a tile's bytes, which are L-CA's: each element at its operand's width, padded to whole 64-byte beats
// (tile_bytes, #786, #415), so an int8 tile moves a quarter of an fp32 one's bytes:
//
//   load  X to l3[n]:s                dma[...]   DRAM -> L3        bytes / dma_bytes_per_cycle
//   feed  X from l3 to l2             bm.*[n]    L3 -> L2          bytes / bm_bytes_per_cycle     (the old Move)
//   call  f(...): each operand        str[n]     L2 -> L1          bytes / str_bytes_per_cycle    (the old Feed)
//                 the tile function   cf[n]      a gemm chain on the systolic array, timed output-stationary (the
//                                                old chain: K = macs over the C tile's PEs a call, skew, the
//                                                top-link rule); any other call, or no fabric, macs / macs_per_cycle
//                 its result          str[n]     L1 -> L2, on the drain lanes after its last call  (the old Drain)
//   drain X from l2 to l3             bm.c[n]    L2 -> L3          bytes / bm_bytes_per_cycle     (the old Writeback)
//   push  X from l3 to dma            bm.N[n]    L3 -> DMA buffer  bytes / bm_bytes_per_cycle     (the store's eject)
//   store X                           dma[...]   DMA buffer -> DRAM  bytes / dma_bytes_per_cycle  (the store's write)
//   push  X from l3[a] to l3[b]       bm.*[a]    one NoC hop        bytes / noc_bytes_per_cycle   (new: the mesh)
//
// The L1 stations (#962, docs/plans/streamer-combiner-instructions.md): the Streamer's and the Combiner's own actions,
// where a program states them:
//   stream X row|col n to l1[t].a:m   str[t]     L2 -> an L1 lane  one vector's bytes / str_bytes_per_cycle, under
//                                                the lane's credit (the leg "lane")
//   call pass(lanes) to Y at east     cf[t]      across the array  lanes - 1 + the array's columns (A lanes, east) or
//                                                rows (B lanes, south): skewed one a cycle, unchanged
//   call gemm(...) to C at north      cf[t]      as any gemm, with no drain-out: its result stays in L1 for the collect
//   collect Y from l1[t].<edge> ...   cmb[t]     L1 -> L2          bytes / str_bytes_per_cycle (the drain-out's rate)
//
// The Streamer stays implicit (the user's D1): its legs are each call's operand streams and its result's drain, on
// the node's streamer, whose lanes are the descriptor's streamers shared among the compute tiles (feed lanes, and as
// many drain lanes when a fabric is declared, as today's L-T1 has).
//
// THE SCHEDULE is one pass in the order L-B ran the actions (DistributedBehavioral::executed()). L-B runs an action
// only once its data, its slot's credit and its channel's packet are there, so every dependency points backwards in
// that order, as it does in a flat program's order for today's L-T1. An action starts at the latest of:
//   - the data it reads is ready (the leg that filled its slot finished);
//   - its slot is free (the last read of the slot's previous residency finished; a credit is a slot);
//   - its process is free (a process is one mover, so it issues in order and runs one leg at a time);
//   - a store's packet has been pushed, and a push has a store-buffer credit.
// Each process is one lane: csp 2 names every mover, so lanes give no concurrency a program did not state. That is
// where a makespan can differ from today's L-T1, which pools the movers; a tile move's cost cannot.
//
// UNCALIBRATED, as L-T1 always says.
//
// THE VALUES (#795): every level computes values. L-T1 applies each action's values (ActionValues, the same code L-B
// runs) in ITS OWN TIMED ORDER, not in L-B's: each action at its main leg (the load, feed, drain, push, hop or store
// leg, or a call's compute leg; never a stream or a drain-out). At the leg's start, the action must be able to run
// on the values then (its sources hold their tiles, its destination is free, a store's packet is at the front of
// its buffer); at the leg's finish it runs. At one cycle, the actions that finish run before those that start, so a
// slot filled at t can be read from t, as the schedule allows. A schedule that reads a slot before its fill has run,
// or fills a slot before its last read has, therefore fails here, naming the action and the cycle; one that is right
// leaves every slot and DRAM as L-B does, bit for bit (the same computation repeated: CLAUDE.md), which
// value_differences() checks.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/characterize/device_model.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/numeric.hpp>
#include <sw/kpu/program/tile_program.hpp>
#include <sw/kpu/program/tile_work.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::program::csp {

// A program the timed levels (L-T1, L-T2) have no cost for yet: a vector or a reduction call. It is not the
// program's failure, and a run reports the level "not timed". Every other exception from these levels (a slot read
// that holds nothing, a resource the deployment does not have) is the run's failure (CodeRabbit on #871).
struct NotTimed : std::logic_error {
    using std::logic_error::logic_error;
};

// A tile's bytes at the timed levels, as L-CA moves them (DistributedLayout::tile_bytes, #786, #415): its elements at
// its operand's number system's width (an int8 element is 1 byte, an int32 or fp32 one 4), the tile clipped at the
// operand's edge, padded up to whole 64-byte beats. Not the device's element_bytes: that is the fabric's operand
// width, and one program moves operands of several number systems.
inline std::uint64_t element_width(const std::string& type) {
    return (std::uint64_t(numeric::get(type).bits) + 7) / 8;
}
inline std::uint64_t tile_bytes(const TensorOperand& o, const TileCoord& t) {
    const std::uint64_t elems =
        std::uint64_t(o.row_end(t.ti) - o.row_begin(t.ti)) * std::uint64_t(o.col_end(t.tj) - o.col_begin(t.tj));
    return (elems * element_width(o.type) + 63) / 64 * 64;
}
// One vector of a tile, as a stream moves it into an L1 lane (#962): a row's elements or a column's, at its operand's
// width, padded to whole 64-byte beats as a tile is.
inline std::uint64_t vector_bytes(const TensorOperand& o, const TileCoord& t, bool column) {
    const std::uint64_t elems = column ? std::uint64_t(o.row_end(t.ti) - o.row_begin(t.ti))
                                       : std::uint64_t(o.col_end(t.tj) - o.col_begin(t.tj));
    return (elems * element_width(o.type) + 63) / 64 * 64;
}

class DistributedTransactional {
public:
    using Cycle = std::uint64_t;
    static constexpr std::uint32_t kNoChain = 0xFFFFFFFFu;

    // One leg of one action: what the tile-flow view draws.
    // Lane and Collect (#962) are the Streamer's and the Combiner's own actions: a stated stream of one vector into an
    // L1 lane, and a collect from a receiving buffer into L2. Appended, so the record's leg numbers keep their meaning.
    enum class Leg : std::uint8_t { Load, Feed, Stream, Compute, DrainOut, Drain, Push, Hop, Store, Lane, Collect };
    static const char* name(Leg l) {
        switch (l) {
            case Leg::Load:     return "load";
            case Leg::Feed:     return "feed";
            case Leg::Stream:   return "stream";
            case Leg::Compute:  return "compute";
            case Leg::DrainOut: return "drain-out";
            case Leg::Drain:    return "drain";
            case Leg::Push:     return "push";
            case Leg::Hop:      return "hop";
            case Leg::Store:    return "store";
            case Leg::Lane:     return "lane";
            case Leg::Collect:  return "collect";
        }
        return "?";
    }
    struct Record {
        std::size_t action = 0;          // its index in the program's actions
        Leg leg = Leg::Load;
        std::string process;             // dma[0, 0], bm.a[3], str[3] (the implicit Streamer), cf[3]
        std::size_t lane = 0;
        TileCoord tile;
        std::optional<SlotRef> slot;     // the slot it fills (a load, a feed, a drain, a hop; a call's result)
        Cycle ready = 0, start = 0, finish = 0;
        std::uint32_t chain = kNoChain, chain_pos = 0;
    };
    // One accumulator's gemm calls on a node's systolic array, as today's L-T1 times them.
    struct Chain {
        TileCoord tile;
        Dim node = 0;
        std::uint32_t rows = 0, cols = 0;
        Cycle in0 = 0, front = 0, in1 = 0, last = 0, out1 = 0, link_delay = 0;
        std::uint32_t calls = 0;
        bool closed = false;
    };
    // One residency's hold on its slot, for the record (the tile-flow view's swimlanes): from the leg that took the
    // slot's credit to its last read; a residency held to the end (`reads 0`) runs to the makespan.
    struct Hold {
        TileCoord tile;
        SlotRef slot;
        Cycle t0 = 0, t1 = 0;
        bool held = false;
        std::uint32_t reads = 0;        // the reads it served: an L2 copy's feeds, its reuse count
        bool result = false;            // an L2 result's slot (a call's), not an operand's copy
        bool seeded = false;            // a preload's (#1057): in its slot from time 0, delivered by no leg
    };
    struct Summary {
        Cycle makespan = 0;
        std::size_t actions = 0, legs = 0, chains = 0;
        std::map<std::string, Cycle> busy;   // by process kind: dma, bm, str, cf
    };

    // One action's main leg in the schedule: when the action takes effect (THE VALUES, above).
    struct Span {
        std::size_t action = 0;
        Cycle start = 0, finish = 0;
    };

    explicit DistributedTransactional(const characterize::DeviceDescriptor& dev) : dev_(dev) {}
    virtual ~DistributedTransactional() = default;
    DistributedTransactional(const DistributedTransactional&) = default;
    DistributedTransactional& operator=(const DistributedTransactional&) = default;

    // Time `p`, whose operands' shapes and values `inputs` holds, in the order `executed` (L-B's run of it), then
    // apply its values in the timed order: value_failure() says why they could not be, and values() holds them.
    Summary run(const DistributedProgram& p, const TileProgram& inputs, const std::vector<std::size_t>& executed) {
        // A preload (#1057) is L-B's and the tile-op trace's so far: its slots are timed in step 2 of
        // docs/plans/csp-preload.md. Until then, not run, rather than a feed of a slot this level thinks empty.
        if (!p.preloads.empty())
            throw NotTimed(level_ + ": a preload (" + p.preloads.front().tile.to_string() + " in " + p.preloads.front().to.to_string() +
                           ") is not timed yet (#1057 step 2)");
        p_ = &p;
        shapes_ = &inputs;
        reset();
        // The preloads (#1057): each slot holds its tile from time 0, ready and taken at 0, with no leg of its own. Its
        // hold is seeded (Residency::Seeded): the record says nothing delivered it.
        for (const MeshPreload& pl : p.preloads) fill(pl.to, pl.tile, pl.reads, 0, 0).seeded = true;
        for (const std::size_t i : executed) step(i);
        for (Chain& c : chains_)
            if (!c.closed) close_chain(c);
        for (const auto& [s, l] : live_) close_hold(s, l, true);   // held to the end (`reads 0`)
        sum_.chains = chains_.size();
        value_failure_ = apply_timed(values_, p, inputs, spans(executed), level_);
        return sum_;
    }

    // The values the timed order left (DRAM and every slot), and why it could not run them (empty: it did).
    const ActionValues& values() const { return values_; }
    const std::string& value_failure() const { return value_failure_; }

    // Each action's main leg, in the order `executed`: a call's compute leg, any other action's only leg.
    std::vector<Span> spans(const std::vector<std::size_t>& executed) const {
        std::map<std::size_t, Span> main;
        for (const Record& r : records_)
            if (r.leg != Leg::Stream && r.leg != Leg::DrainOut) main[r.action] = Span{r.action, r.start, r.finish};
        std::vector<Span> out;
        for (const std::size_t i : executed) {
            const auto it = main.find(i);
            if (it == main.end()) throw std::logic_error("L-T1: action " + std::to_string(i) + " has no leg of its own");
            out.push_back(it->second);
        }
        return out;
    }

    // Apply `p`'s actions to `v`, from `inputs`, in the order the spans' cycles give (THE VALUES, above); ties at one
    // cycle in the spans' order. Empty when every action could run when the schedule says; otherwise the first that
    // could not, with its cycle and the reason.
    static std::string apply_timed(ActionValues& v, const DistributedProgram& p, const TileProgram& inputs,
                                   const std::vector<Span>& spans, const std::string& level = "L-T1") {
        try {
            v.reset(p, inputs);
        } catch (const std::exception& e) {
            return level + "'s values: " + e.what();
        }
        std::map<std::size_t, const MeshProcess*> owner;
        for (const MeshProcess& pr : p.processes)
            for (const std::size_t k : pr.actions) owner[k] = &pr;
        struct Event {
            Cycle t;
            bool start;        // the check at the leg's start; else the action runs, at its finish
            std::size_t k;     // its span
        };
        std::vector<Event> ev;
        for (std::size_t k = 0; k < spans.size(); ++k) {
            // A leg of no duration runs at once; its run checks it as a start would.
            if (spans[k].start < spans[k].finish) ev.push_back(Event{spans[k].start, true, k});
            ev.push_back(Event{spans[k].finish, false, k});
        }
        std::stable_sort(ev.begin(), ev.end(), [](const Event& x, const Event& y) {
            if (x.t != y.t) return x.t < y.t;
            if (x.start != y.start) return !x.start;   // what finishes at t runs before what starts at t
            return x.k < y.k;
        });
        for (const Event& e : ev) {
            const MeshAction& a = p.actions.at(spans[e.k].action);
            const auto pr = owner.find(spans[e.k].action);
            const std::string w = pr == owner.end() ? "action " + std::to_string(spans[e.k].action) : ActionValues::where(*pr->second, a);
            if (const std::string why = v.wait_reason(a); !why.empty())
                return level + "'s schedule " + std::string(e.start ? "starts " : "finishes ") + w + " at cycle " +
                       std::to_string(e.t) + ", where its values cannot run yet: " + why;
            if (e.start) continue;
            try {
                v.execute(a, w);
            } catch (const std::exception& x) {
                return level + "'s values: " + x.what();
            }
        }
        try {
            v.check_end();
        } catch (const std::exception& x) {
            return level + "'s values: " + x.what();
        }
        return {};
    }

    const std::vector<Record>& records() const { return records_; }
    const std::vector<Chain>& chains() const { return chains_; }
    const std::vector<Hold>& holds() const { return holds_; }
    // The tile slot `s` held at cycle t: holds are half-open, [t0, t1), since a slot's next residency may start on
    // the cycle its last read ends; a zero-length hold is its own instant (CodeRabbit on #787).
    std::optional<TileCoord> tile_in(const SlotRef& s, Cycle t) const {
        for (const Hold& h : holds_)
            if (h.slot == s && h.t0 <= t && (t < h.t1 || (h.t0 == h.t1 && t == h.t0))) return h.tile;
        return std::nullopt;
    }
    // The tile a reader of slot `s` over [start, finish] read: the hold that covers it, its last read the reader's own
    // at the latest. A zero-length reader at a boundary its read closes (start == finish == the hold's end) covers the
    // hold it closes and, when the next starts there too, that one: the later, which owns the boundary, is the one.
    std::optional<TileCoord> tile_read(const SlotRef& s, Cycle start, Cycle finish) const {
        const Hold* best = nullptr;
        for (const Hold& h : holds_)
            if (h.slot == s && h.t0 <= start && finish <= h.t1 && (!best || h.t0 > best->t0)) best = &h;
        if (best) return best->tile;
        return tile_in(s, start);
    }

protected:
    // The level, for the messages of its values (L-T2 times the same legs: distributed_resource.hpp).
    std::string level_ = "L-T1";

    // Where a leg runs, once it may start at `earliest` (its data, its slot's credit, its process or lane): L-T1 runs
    // it then, for `duration`, its tile move's cost. A finer level decomposes the leg and times it on its own
    // resources (L-T2, DistributedResource), keeping every rule above, which this class applies.
    struct Placed {
        Cycle start = 0, finish = 0;
    };
    virtual Placed place(std::size_t /*action*/, Leg /*leg*/, const TileCoord& /*tile*/, Cycle earliest, Cycle duration) {
        return Placed{earliest, earliest + duration};
    }

private:
    characterize::DeviceDescriptor dev_;
    ActionValues values_;
    std::string value_failure_;
    const DistributedProgram* p_ = nullptr;
    const TileProgram* shapes_ = nullptr;
    std::vector<Record> records_;
    std::vector<Chain> chains_;
    std::vector<Hold> holds_;
    Summary sum_;

    struct Slot {
        TileCoord tile;
        Cycle ready = 0;                // its data is there
        std::uint32_t reads_left = 0;
        bool held = false;
        Cycle last_read = 0;            // the latest read's finish
        std::uint32_t chain = kNoChain; // a result: its chain
        std::uint32_t merges_left = 0;
        Cycle result_done = 0;          // a result: its last call's finish (a chain: out1 is the chain's)
        Cycle taken = 0;                // when its slot's credit was taken: the filling leg's start
        std::uint32_t reads_served = 0;
        bool result = false;
        bool seeded = false;            // a preload's (#1057)
    };
    std::map<SlotRef, Slot> live_;
    std::map<SlotRef, Cycle> free_;     // a slot's credit returns: the last read of its previous residency
    std::map<std::string, Cycle> proc_free_, proc_last_start_;
    struct Streamer {
        std::vector<Cycle> feed, drain;
        Cycle feed_last = 0, drain_last = 0;
        Cycle out1 = 0;                 // the node's array: the last chain's out1 (the top-link rule)
        std::uint32_t chain = kNoChain; // the chain on the node's array
    };
    std::map<Dim, Streamer> nodes_;
    std::map<std::size_t, std::deque<Cycle>> pushed_;   // per DMA channel: the pushes' finishes, in order
    std::map<std::size_t, std::vector<Cycle>> stored_;  //   and every store's finish (a store-buffer credit each)
    std::map<std::size_t, std::size_t> pushes_;         //   and how many pushes it has taken
    // DRAM's order (a read after a write, a write after a read or a write), by tile for plain loads and stores, and by
    // the backing operand for an indexed one (a gather reads rows of `rows`, a scatter writes them), with no row
    // overlap known: so a plain access waits for its operand's indexed ones, and an indexed one for every access of its
    // operand (CodeRabbit on #785).
    struct DramOrder {
        std::map<std::string, Cycle> tile_read, tile_write;      // a tile's latest plain load and store
        std::map<std::string, Cycle> any_read, any_write;        // an operand's latest of any
        std::map<std::string, Cycle> idx_read, idx_write;        // an operand's latest gather and scatter
    } dram_;

    void reset() {
        records_.clear();
        chains_.clear();
        holds_.clear();
        sum_ = Summary{};
        live_.clear();
        free_.clear();
        proc_free_.clear();
        proc_last_start_.clear();
        nodes_.clear();
        pushed_.clear();
        stored_.clear();
        pushes_.clear();
        dram_ = DramOrder{};
        owner_.clear();   // each run's program's own processes (CodeRabbit, local review of M3b-1)
        value_failure_.clear();
    }

    static Cycle get(const std::map<SlotRef, Cycle>& m, const SlotRef& k) {
        const auto it = m.find(k);
        return it == m.end() ? 0 : it->second;
    }
    bool fabric() const { return dev_.pe_rows > 0 && dev_.pe_cols > 0; }
    Cycle tile_bytes(const TileCoord& t) const { return csp::tile_bytes(shapes_->operand(t.operand), t); }
    static Cycle transfer(double rate, Cycle bytes) { return quantize_cycles(double(bytes) / std::max(1.0, rate), bytes > 0); }
    std::size_t streamer_lanes() const {
        const std::size_t tiles = std::max<std::size_t>(1, dev_.compute_tiles);
        return std::max<std::size_t>(1, std::max<std::size_t>(1, dev_.streamers) / tiles);
    }
    Streamer& streamer(Dim node) {
        auto it = nodes_.find(node);
        if (it == nodes_.end()) {
            Streamer s;
            s.feed.assign(streamer_lanes(), 0);
            if (fabric()) s.drain.assign(streamer_lanes(), 0);
            it = nodes_.emplace(node, s).first;
        }
        return it->second;
    }
    static std::string kind_of(const std::string& process) { return process.substr(0, process.find_first_of(".[")); }

    Record& record(std::size_t action, Leg leg, const std::string& process, std::size_t lane, const TileCoord& tile,
                   Cycle ready, Cycle start, Cycle duration) {
        Record r;
        r.action = action;
        r.leg = leg;
        r.process = process;
        r.lane = lane;
        r.tile = tile;
        r.ready = ready;
        r.start = start;
        r.finish = start + duration;
        sum_.busy[kind_of(process)] += duration;
        sum_.makespan = std::max(sum_.makespan, r.finish);
        ++sum_.legs;
        records_.push_back(r);
        return records_.back();
    }
    // One leg on a named process (one lane, in order).
    Record& on_process(std::size_t action, Leg leg, const std::string& process, const TileCoord& tile, Cycle ready, Cycle duration) {
        const Placed at = place(action, leg, tile, std::max({ready, proc_free_[process], proc_last_start_[process]}), duration);
        proc_free_[process] = at.finish;
        proc_last_start_[process] = at.start;
        return record(action, leg, process, 0, tile, ready, at.start, at.finish - at.start);
    }
    // One leg on a node's implicit Streamer: a feed lane, or a drain lane (a declared fabric's results).
    Record& on_streamer(std::size_t action, Leg leg, Dim node, const TileCoord& tile, Cycle ready, Cycle duration, bool drain) {
        Streamer& s = streamer(node);
        const bool own = drain && fabric();
        auto& lanes = own ? s.drain : s.feed;
        Cycle& issue = own ? s.drain_last : s.feed_last;
        const auto i = static_cast<std::size_t>(std::min_element(lanes.begin(), lanes.end()) - lanes.begin());
        const Placed at = place(action, leg, tile, std::max({ready, lanes[i], issue}), duration);
        lanes[i] = at.finish;
        issue = at.start;
        return record(action, leg, "str[" + std::to_string(node) + "]", own ? s.feed.size() + i : i, tile, ready, at.start,
                      at.finish - at.start);
    }

    // A slot read by a leg that finishes at `t`: its last read frees it.
    void read(const SlotRef& s, Cycle t) {
        auto it = live_.find(s);
        if (it == live_.end()) throw std::logic_error("L-T1: a read of " + s.to_string() + ", which holds no tile");
        it->second.last_read = std::max(it->second.last_read, t);
        ++it->second.reads_served;
        if (it->second.held) return;
        if (--it->second.reads_left == 0) {
            free_[s] = it->second.last_read;
            close_hold(s, it->second, false);
            live_.erase(it);
        }
    }
    Slot& fill(const SlotRef& s, const TileCoord& tile, std::uint32_t reads, Cycle ready, Cycle taken) {
        Slot l;
        l.tile = tile;
        l.reads_left = reads;
        l.held = reads == 0;
        l.ready = ready;
        l.taken = taken;
        return live_[s] = l;
    }
    void close_hold(const SlotRef& s, const Slot& l, bool held) {
        Hold h;
        h.tile = l.tile;
        h.slot = s;
        h.t0 = l.taken;
        h.t1 = held ? sum_.makespan : std::max(l.last_read, l.ready);
        h.held = held;
        h.reads = l.reads_served;
        h.result = l.result;
        h.seeded = l.seeded;
        holds_.push_back(h);
    }
    const Slot& slot(const SlotRef& s) const {
        const auto it = live_.find(s);
        if (it == live_.end()) throw std::logic_error("L-T1: " + s.to_string() + " holds no tile");
        return it->second;
    }

    static Cycle skew(const Chain& c) { return Cycle(c.rows - 1) + Cycle(c.cols - 1); }
    Cycle close_chain(Chain& c) {
        Streamer& s = streamer(c.node);
        c.last = c.in1 + skew(c);
        const Cycle out = c.last + c.rows;
        const Cycle link = s.out1 ? s.out1 + c.rows : 0;
        c.out1 = std::max(out, link);
        c.link_delay = c.out1 - out;
        c.closed = true;
        s.out1 = c.out1;
        if (s.chain != kNoChain && &chains_[s.chain] == &c) s.chain = kNoChain;
        sum_.makespan = std::max(sum_.makespan, c.out1);
        return c.out1;
    }
    // A gemm opening a result on a declared fabric whose array holds its C tile: a chain, timed output-stationary.
    std::uint32_t open_chain(const TileCoord& y, Dim node) {
        if (!fabric()) return kNoChain;
        const TensorOperand& o = shapes_->operand(y.operand);
        const Dim rows = o.row_end(y.ti) - o.row_begin(y.ti), cols = o.col_end(y.tj) - o.col_begin(y.tj);
        if (rows > dev_.pe_rows || cols > dev_.pe_cols) return kNoChain;
        Streamer& s = streamer(node);
        if (s.chain != kNoChain && !chains_[s.chain].closed) close_chain(chains_[s.chain]);   // its calls were over
        Chain c;
        c.tile = y;
        c.node = node;
        c.rows = static_cast<std::uint32_t>(std::max<Dim>(1, rows));
        c.cols = static_cast<std::uint32_t>(std::max<Dim>(1, cols));
        chains_.push_back(c);
        s.chain = static_cast<std::uint32_t>(chains_.size() - 1);
        return s.chain;
    }

    // The tile-op trace op of a call, for its work (tile_work_of: today's L-T1's MACs).
    TileOp op_of(const MeshAction& a, const TileCoord& y) const {
        TileOp op;
        op.outputs = {y};
        const auto t = [&](std::size_t k) { return slot(a.args.at(k)).tile; };
        if (a.op == "gemm") { op.kind = TileOpKind::MatMulAccum; op.inputs = {t(0), t(1)}; }
        else if (a.op == "gemm_sub") { op.kind = TileOpKind::MatMulAccum; op.alpha = -1.0f; op.inputs = {t(1), t(2)}; }
        else if (a.op == "getrf") op.kind = TileOpKind::LuDiagFactor;
        else if (a.op == "laswp") op.kind = TileOpKind::PivotApply;
        else if (a.op == "trsm_ll") { op.kind = TileOpKind::TrsmLowerLeft; op.inputs = {t(0)}; }
        else if (a.op == "trsm_ur") { op.kind = TileOpKind::TrsmUpperRight; op.inputs = {t(0)}; }
        else throw NotTimed("L-T1: call " + a.op + " has no cost yet (a vector or a reduction call)");
        return op;
    }

    void step(std::size_t i) {
        const MeshAction& a = p_->actions.at(i);
        const ProcessId& pid = process_of(i);
        const std::string proc = pid.to_string();
        ++sum_.actions;
        switch (a.kind) {
            case MeshAction::Kind::Stream: {   // #962: one vector of an L2 tile into an L1 lane, on the stated Streamer
                const Slot& src = slot(*a.from);
                const Cycle ready = std::max(src.ready, get(free_, *a.to));   // its data, and the lane's credit
                const Cycle bytes = vector_bytes(shapes_->operand(a.tile.operand), a.tile, a.vector->column);
                // On the node's Streamer lanes, which a call's implicit operand streams take too: one Streamer, so a
                // stated stream and an implicit one never overlap on a lane (CodeRabbit, local review of 4a).
                Record& r = on_streamer(i, Leg::Lane, pid.node, a.tile, ready, transfer(dev_.str_bytes_per_cycle, bytes), false);
                r.slot = *a.to;
                read(*a.from, r.finish);
                fill(*a.to, a.tile, a.reads, r.finish, r.start);
                return;
            }
            case MeshAction::Kind::Collect: {   // #962: a receiving buffer's result through the Combiner into L2
                Cycle ready = std::max(slot(*a.from).ready, get(free_, *a.to));
                for (const SlotRef& s : a.args) ready = std::max(ready, slot(s).ready);   // its stages' operands
                // At the rate the result path writes L2 (the implicit Streamer's drain-out, which a collect replaces).
                Record& r = on_process(i, Leg::Collect, proc, a.tile, ready, transfer(dev_.str_bytes_per_cycle, tile_bytes(a.tile)));
                r.slot = *a.to;
                read(*a.from, r.finish);
                for (const SlotRef& s : a.args) read(s, r.finish);
                fill(*a.to, a.tile, a.reads, r.finish, r.start).result = true;   // a result in L2, as a drain-out's
                return;
            }
            case MeshAction::Kind::Load: {
                const std::string t = a.tile.to_string();
                const Cycle ready = std::max(get(free_, *a.to), a.rows.empty()
                    ? std::max(dram_.tile_write[t], dram_.idx_write[a.tile.operand])
                    : std::max(dram_.any_write[a.rows], dram_.any_write[a.index]));   // its index, read from DRAM too
                Record& r = on_process(i, Leg::Load, proc, a.tile, ready, transfer(dev_.dma_bytes_per_cycle, tile_bytes(a.tile)));
                r.slot = *a.to;
                fill(*a.to, a.tile, a.reads, r.finish, r.start);
                const Cycle f = r.finish;
                if (a.rows.empty()) dram_.tile_read[t] = std::max(dram_.tile_read[t], f);
                else dram_.idx_read[a.rows] = std::max(dram_.idx_read[a.rows], f);
                const std::string& o = a.rows.empty() ? a.tile.operand : a.rows;
                dram_.any_read[o] = std::max(dram_.any_read[o], f);
                if (!a.rows.empty()) {   // a gather reads its index vector from DRAM too (CodeRabbit on #785)
                    dram_.idx_read[a.index] = std::max(dram_.idx_read[a.index], f);
                    dram_.any_read[a.index] = std::max(dram_.any_read[a.index], f);
                }
                return;
            }
            case MeshAction::Kind::Feed:
            case MeshAction::Kind::Push:
            case MeshAction::Kind::Drain: {
                const SlotRef& from = *a.from;
                const Slot& src = slot(from);
                Cycle ready = src.ready;
                if (a.kind == MeshAction::Kind::Drain && src.chain != kNoChain) {
                    // The result leaves the array into L2 first (the implicit Streamer's drain leg).
                    Chain& c = chains_[src.chain];
                    if (!c.closed) close_chain(c);
                }
                for (const SlotRef& s : a.args) ready = std::max(ready, slot(s).ready);   // its epilogue's operands
                // A permuted feed (LU's laswp on the BlockMover's write) reads its pivot too (CodeRabbit, local review).
                if (a.permute_from) ready = std::max(ready, slot(*a.permute_from).ready);
                const Cycle bytes = tile_bytes(a.tile);
                if (!a.to) {                                // a push into a DMA engine's store buffer
                    // Its credit: the buffer holds `credits` tiles, so the n-th push waits for the (n - credits)-th
                    // store to have emptied a place.
                    const std::size_t credits = std::max<std::uint32_t>(1, p_->channels.at(a.channel).credit_count());
                    std::size_t& n = pushes_[a.channel];
                    if (n >= credits) {
                        const auto& st = stored_[a.channel];
                        if (st.size() <= n - credits) throw std::logic_error("L-T1: a push with no store-buffer credit");
                        ready = std::max(ready, st[n - credits]);
                    }
                    ++n;
                    Record& r = on_process(i, Leg::Push, proc, a.tile, ready, transfer(dev_.bm_bytes_per_cycle, bytes));
                    pushed_[a.channel].push_back(r.finish);
                    read(from, r.finish);
                    for (const SlotRef& s : a.args) read(s, r.finish);
                    return;
                }
                ready = std::max(ready, get(free_, *a.to));
                const bool hop = a.kind == MeshAction::Kind::Push && a.to->pool == SlotRef::Pool::L3 && a.to->node != from.node;
                const Leg leg = hop ? Leg::Hop : a.kind == MeshAction::Kind::Drain ? Leg::Drain
                                : a.kind == MeshAction::Kind::Feed ? Leg::Feed : Leg::Push;
                // A hop at the NoC's declared rate, fractional or not; the other legs as today's L-T1 (at least one
                // byte a cycle) (CodeRabbit on #785).
                if (hop && !(dev_.noc_bytes_per_cycle > 0.0))
                    throw std::logic_error("L-T1: a NoC hop on a device whose NoC moves no bytes (noc_bytes_per_cycle " +
                                           std::to_string(dev_.noc_bytes_per_cycle) + ")");
                const Cycle cost = hop ? quantize_cycles(double(bytes) / dev_.noc_bytes_per_cycle, bytes > 0)
                                       : transfer(dev_.bm_bytes_per_cycle, bytes);
                Record& r = on_process(i, leg, proc, a.tile, ready, cost);
                r.slot = *a.to;
                const Cycle f = r.finish, taken = r.start;
                read(from, f);
                for (const SlotRef& s : a.args) read(s, f);
                if (a.permute_from) read(*a.permute_from, f);
                fill(*a.to, a.written(), a.reads, f, taken);
                return;
            }
            case MeshAction::Kind::Store: {
                auto& q = pushed_[a.channel];
                if (q.empty()) throw std::logic_error("L-T1: a store with nothing pushed");
                // After its push, and after every earlier read of the tile has read DRAM and its earlier write has
                // landed (a write after a read, and after a write); loads of one tile stay concurrent.
                const std::string t = a.tile.to_string();
                const std::string& o = a.rows.empty() ? a.tile.operand : a.rows;
                const Cycle ready = std::max(q.front(), a.rows.empty()
                    ? std::max({dram_.tile_read[t], dram_.tile_write[t], dram_.idx_read[o], dram_.idx_write[o]})
                    : std::max({dram_.any_read[o], dram_.any_write[o], dram_.any_write[a.index]}));
                q.pop_front();
                Record& r = on_process(i, Leg::Store, proc, a.tile, ready, transfer(dev_.dma_bytes_per_cycle, tile_bytes(a.tile)));
                stored_[a.channel].push_back(r.finish);
                if (a.rows.empty()) dram_.tile_write[t] = std::max(dram_.tile_write[t], r.finish);
                else dram_.idx_write[o] = std::max(dram_.idx_write[o], r.finish);
                dram_.any_write[o] = std::max(dram_.any_write[o], r.finish);
                if (!a.rows.empty()) {   // a scatter reads its index vector too
                    dram_.idx_read[a.index] = std::max(dram_.idx_read[a.index], r.finish);
                    dram_.any_read[a.index] = std::max(dram_.any_read[a.index], r.finish);
                }
                return;
            }
            case MeshAction::Kind::Call:
                call(i, a, pid);
                return;
        }
    }

    const ProcessId& process_of(std::size_t action) {
        if (owner_.empty())
            for (const MeshProcess& pr : p_->processes)
                for (const std::size_t k : pr.actions) owner_[k] = &pr.id;
        return *owner_.at(action);
    }
    std::map<std::size_t, const ProcessId*> owner_;

    void call(std::size_t i, const MeshAction& a, const ProcessId& pid) {
        const Dim node = pid.node;
        const std::string proc = pid.to_string();
        if (a.op == "pass") {
            // The identity array program (#962): its lanes' vectors enter the array skewed, one a cycle, and each crosses
            // it unchanged to the receiving buffer on its far edge: A lanes the array's columns to the east, B lanes its
            // rows to the south. No Streamer leg: the lanes are in L1 already.
            if (!fabric()) throw NotTimed(level_ + ": a pass crosses the array, and the device declares no fabric");
            // It takes the node's array, so the chain open there has had its calls, as a gemm timed as one leg closes it:
            // a later merge into that chain's result is one leg in turn (CodeRabbit on #966).
            {
                Streamer& st = streamer(node);
                if (st.chain != kNoChain && !chains_[st.chain].closed) close_chain(chains_[st.chain]);
            }
            Cycle ready = get(free_, *a.to);
            for (const SlotRef& s : a.args) ready = std::max(ready, slot(s).ready);
            const Cycle across = a.args.front().station == SlotRef::Station::A ? dev_.pe_cols : dev_.pe_rows;
            Record& r = on_process(i, Leg::Compute, proc, a.tile, ready, Cycle(a.args.size() - 1) + across);
            r.slot = *a.to;
            for (const SlotRef& s : a.args) read(s, r.finish);
            fill(*a.to, a.tile, a.reads, r.finish, r.start).result = true;
            return;
        }
        // Each operand streams from L2 into the array, on the node's Streamer (today's Feed), its own work's
        // operands only: an epilogue's operands are read where it applies, and a laswp's pivot is the panel
        // unit's row swaps, not a stream (today's L-T1 streams only the tile it swaps).
        const std::size_t own = a.op == "gemm" ? 2 + (a.init ? 1 : 0) : a.args.size();
        const std::size_t first = a.op == "laswp" ? 1 : 0;
        Cycle ready = first ? slot(a.args[0]).ready : 0;
        for (std::size_t k = first; k < own; ++k) {
            const Slot& s = slot(a.args[k]);
            if (s.chain != kNoChain && !chains_[s.chain].closed) close_chain(chains_[s.chain]);
            Record& r = on_streamer(i, Leg::Stream, node, s.tile, s.ready, transfer(dev_.str_bytes_per_cycle, tile_bytes(s.tile)), false);
            ready = std::max(ready, r.finish);
        }
        for (std::size_t k = own; k < a.args.size(); ++k) ready = std::max(ready, slot(a.args[k]).ready);
        const TileCoord y = a.accumulate ? slot(*a.to).tile : a.tile;
        if (!a.accumulate) ready = std::max(ready, get(free_, *a.to));   // the result has a home before any compute
        if (a.to2) ready = std::max(ready, get(free_, *a.to2));          //   and so has getrf's pivot (CodeRabbit, local review)
        const TileWork w = tile_work_of(*shapes_, op_of(a, y), dev_.element_bytes);
        // A gemm's chain: one it opens, or its result's. A chain the next accumulator closed by taking the node's
        // array is over: a call coming back to it is one leg, as today's L-T1 times accumulators interleaved on one
        // array (CodeRabbit, local review of M3b-1).
        std::uint32_t c = kNoChain;
        if (a.op == "gemm") c = a.accumulate ? slot(*a.to).chain : open_chain(y, node);
        if (c != kNoChain && chains_[c].closed) c = kNoChain;
        // A gemm timed as one leg takes the node's array too: the chain open there has had its calls (CodeRabbit on
        // #785), so it closes, and a later call of it is one leg in turn.
        if (c == kNoChain && (a.op == "gemm" || a.op == "gemm_sub") && fabric()) {   // gemm_sub runs on the array too
            Streamer& s = streamer(node);
            if (s.chain != kNoChain && !chains_[s.chain].closed) close_chain(chains_[s.chain]);
        }
        Cycle f = 0, taken = 0;
        if (c == kNoChain) {
            // A merge timed as one leg reads its partial: after the update before it, and, when its chain was closed
            // by another taking the array, after the chain's results left it (CodeRabbit, local review of M3b-1).
            if (a.accumulate) {
                const Slot& res = slot(*a.to);
                ready = std::max(ready, res.result_done);
                if (res.chain != kNoChain && chains_[res.chain].closed) ready = std::max(ready, chains_[res.chain].out1);
            }
            Record& r = on_process(i, Leg::Compute, proc, y, ready, quantize_cycles(w.macs / std::max(1.0, dev_.fabric_macs_per_cycle), w.macs > 0.0));
            if (!a.accumulate) r.slot = *a.to;
            f = r.finish;
            taken = r.start;
        } else {
            Chain& ch = chains_[c];
            if (a.accumulate) ready = std::max(ready, slot(*a.to).result_done);   // the chain's previous call
            Record& r = on_process(i, Leg::Compute, proc, y, ready, quantize_cycles(w.macs / double(ch.rows * ch.cols), w.macs > 0.0));
            r.chain = c;
            r.chain_pos = ++ch.calls;
            if (ch.calls == 1) {
                ch.in0 = r.start;
                ch.front = ch.in0 + skew(ch);
            }
            ch.in1 = r.finish;
            if (!a.accumulate) r.slot = *a.to;
            f = r.finish;
            taken = r.start;
        }
        for (const SlotRef& s : a.args) read(s, f);
        if (!a.accumulate) {
            Slot& res = fill(*a.to, y, a.reads, 0, taken);
            res.result = true;
            res.chain = c;
            res.merges_left = a.merges;
            res.result_done = f;
            if (a.to2) fill(*a.to2, *a.tile2, a.reads2, f, taken).result = true;
        } else {
            Slot& res = live_.at(*a.to);
            res.result_done = f;
            if (res.merges_left > 0) --res.merges_left;
        }
        Slot& res = live_.at(*a.to);
        if (res.merges_left == 0 && a.to->pool == SlotRef::Pool::L1) {
            // A result into the north receiving buffer (#962) stays in L1 for the Combiner's collect: it is there once
            // the chain's last row leaves the array (its out1), and no drain-out moves it.
            // No earlier than its last call's finish: a merge timed as one leg after its chain closed ends past out1 (a
            // receiver takes no merges today, so this holds for one that does; CodeRabbit, local review of 4a).
            Cycle out = f;
            if (res.chain != kNoChain) {
                Chain& ch = chains_[res.chain];
                out = std::max(out, ch.closed ? ch.out1 : close_chain(ch));
            }
            res.ready = out;
        } else if (res.merges_left == 0) {
            // The result's last call: it leaves the array into L2 (today's Drain), after the chain's out1.
            Cycle out = f;
            if (res.chain != kNoChain) {
                Chain& ch = chains_[res.chain];
                out = std::max(out, ch.closed ? ch.out1 : close_chain(ch));
            }
            Record& d = on_streamer(i, Leg::DrainOut, node, y, std::max(f, out), transfer(dev_.str_bytes_per_cycle, tile_bytes(y)), true);
            d.slot = *a.to;
            res.ready = d.finish;
        }
    }
};

// L-T1's values against L-B's, bit for bit (the same computation repeated): every slot either leaves a residency in,
// its tile and its words, and DRAM. Empty when they agree; otherwise each difference, DRAM's first only.
inline std::vector<std::string> value_differences(const ActionValues& got, const ActionValues& want) {
    std::vector<std::string> out;
    for (const auto& [s, l] : want.slots()) {
        const auto g = got.slots().find(s);
        if (g == got.slots().end()) out.push_back(s.to_string() + " should hold " + l.tile);
        else if (g->second.tile != l.tile) out.push_back(s.to_string() + " holds " + g->second.tile + ", not " + l.tile);
        else if (g->second.value.size() != l.value.size() ||
                 std::memcmp(g->second.value.data(), l.value.data(), l.value.size() * sizeof(float)) != 0)
            out.push_back(s.to_string() + ": " + l.tile + "'s words differ from L-B's");
    }
    for (const auto& [s, l] : got.slots())
        if (!want.slots().count(s)) out.push_back(s.to_string() + " holds " + l.tile + "; L-B leaves it free");
    if (const std::string d = compare_values(got.dram(), want.dram()); !d.empty()) out.push_back("DRAM: " + d);
    return out;
}

}  // namespace sw::kpu::program::csp
