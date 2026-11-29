#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/run_distributed.hpp
// A level-2 program at L-CA (#618, step 5a; docs/plans/noc-rework-mesh-periphery.md §3.5): the
// program's processes run as the DMM machine's components, on the cycle core, and every tile they
// leave in the machine is checked against L-B's.
//
// PLANNING (plan_distributed). Each process becomes its component's program, in its own order:
//   dma[m, e]      its engine's L3 program: a Load per `load`, a Store per `store`; its flow: the node
//                  its Loads go to, and each Load's tile and reads (one flow per engine, check D1)
//   bm.N .. bm.W   its node's send mover: a send per `push`, to a neighbour's slot or (out of an edge
//                  port) to a DMA engine; its credits: the slots of the channel it sends on
//   bm.a, b, x     its node's feed mover: an L2 Move per `feed` (the tile dense, a lane a row), and its
//                  port's Read of the L3 slot
//   bm.c           its node's drain: an L2 Writeback per `drain` into the L3 slot, and its port's Write
// A node's L2 program is one list its four movers share: its Moves and Writebacks, and a Release after
// a residency's last read. The level-2 program has no order across processes, so the L2 list takes the
// order L-B executed them in (DistributedBehavioral::executed()): one valid interleaving.
//
// THE LAYOUT, the runner's own: a tile is its elements row-major, a 32-bit word each, padded with
// zeros to whole 64-byte beats. In DRAM each operand's tiles are tile-major from a base of its own,
// a tile's stride its padded size. Every engine's channel starts with every input's tiles (each engine
// has its own channel, dmm_machine.hpp); a Store writes to a second image, so what the machine stored
// is read apart from what it was given. In L3 a slot's tile starts at the slot (slot * slot bytes).
//
// THE CHECK (run_distributed). The machine runs to idle, or to the simulator's deadlock report. Then:
//   - every slot L-B leaves holding a tile, L3 or L2, holds that tile in the machine, word for word;
//     and no slot the machine holds is one L-B left free;
//   - every tile the program stored is in the engine's channel, word for word with L-B's DRAM.
// Bit equality is the bar: L-CA repeats L-B's computation (CLAUDE.md).
//
// NOT YET (step 5b): a `call` (the compute tile's Streamer, array and Combiner), gathers and scatters
// (run-time indices at the DMA), and operands whose elements are not 32-bit words. Each is refused,
// naming it, before anything runs.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/system/dmm_machine.hpp>
#include <sw/kpu/program/csp/behavioral.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

namespace dist = sw::kpu::program::csp;
using sw::kpu::program::Dim;
using sw::kpu::program::TileCoord;
using sw::kpu::program::TileProgram;

// Where the runner put each tile, and what each L-B tile is called in the machine.
struct DistributedLayout {
    std::map<std::string, std::uint64_t> in_base, out_base;   // operand -> its tiles' first byte in DRAM
    std::map<std::string, std::uint32_t> stride;              // operand -> a tile's padded bytes
    std::map<std::string, std::uint64_t> key;                 // a tile's name -> the machine's tile tag
    std::map<std::string, TileCoord> coord;                   // a tile's name -> the tile
    std::uint32_t slot_bytes = 4096;

    struct Shape {
        Dim rows = 0, cols = 0;   // the tile's own, at the operand's edge too
    };
    static Shape shape(const dist::Operand2& o, const TileCoord& t) {
        const Dim r0 = t.ti * o.tile_rows, c0 = o.is_vector ? 0 : t.tj * o.tile_cols;
        return {std::min(o.rows, r0 + o.tile_rows) - r0, o.is_vector ? 1 : std::min(o.cols, c0 + o.tile_cols) - c0};
    }
    static std::uint32_t padded(std::uint64_t bytes) { return static_cast<std::uint32_t>((bytes + 63) / 64 * 64); }
    std::uint64_t tile_key(const TileCoord& t) {
        const auto [it, fresh] = key.emplace(t.to_string(), key.size() + 1);
        if (fresh) coord[t.to_string()] = t;
        return it->second;
    }
    [[nodiscard]] std::uint64_t index(const dist::Operand2& o, const TileCoord& t) const {
        return std::uint64_t(t.ti) * o.tile_grid_cols() + t.tj;
    }
};

struct DistributedPlan {
    DmmProgram program;
    DistributedLayout layout;
    std::vector<std::uint32_t> store_engine;   // per action: the engine of a Store (else unused)
};

class DistributedUnsupported : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// What L-CA cannot run yet, checked before anything runs (L-B included, which would run a program's
// calls and gathers in full before the plan refused them): empty when the program is all moves.
inline std::string unsupported(const dist::DistributedProgram& p, const program::platform::DeviceSpecification& d) {
    using dist::Action2;
    const std::uint32_t bus = NodeConfig::from(d, 0).mover_bytes;   // the feeds' and drain's bus
    for (const dist::Operand2& o : p.operands)
        if (o.type != "int32" && o.type != "uint32" && o.type != "fp32")
            return "operand " + o.name + " is " + o.type + "; L-CA runs 32-bit words so far (step 5b)";
    // A DMA engine takes its Stores' tiles in its program's order, from one channel: two receive
    // channels into one engine would need the engine to tell their tiles apart (step 5b).
    std::map<std::string, std::string> into;   // engine -> the channel its Stores receive from
    for (const dist::Process2& pr : p.processes)
        for (std::size_t ai : pr.actions) {
            const Action2& a = p.actions[ai];
            const std::string at = pr.id.to_string() + ": " + (a.line ? "line " + std::to_string(a.line) + ": " : "");
            if (a.kind == Action2::Kind::Call) return at + "a call (" + a.op + "): the compute tile joins the node in step 5b";
            if (!a.rows.empty()) return at + "a gather or scatter (run-time indices at the DMA arrive in step 5b)";
            // A feed or drain moves its tile dense, in whole beats of the mover's bus.
            if (a.kind == Action2::Kind::Feed || a.kind == Action2::Kind::Drain) {
                const dist::Operand2* o = p.operand(a.tile.operand);
                if (!o) continue;   // validate_structure names it
                const auto sh = DistributedLayout::shape(*o, a.tile);
                const std::uint32_t bytes = DistributedLayout::padded(std::uint64_t(sh.rows) * sh.cols * 4);
                if (bytes % bus != 0)
                    return at + a.tile.to_string() + "'s " + std::to_string(bytes) +
                           " bytes are not whole beats of the movers' " + std::to_string(bus) + "-byte bus";
            }
            if (a.kind == Action2::Kind::Store) {
                const std::string& ch = p.channels.at(a.channel).name;
                const auto [it, fresh] = into.emplace(pr.id.to_string(), ch);
                if (!fresh && it->second != ch)
                    return at + "its Stores receive from channels " + it->second + " and " + ch +
                           "; an engine takes one receive channel so far (step 5b)";
            }
        }
    return {};
}

inline DistributedPlan plan_distributed(const dist::DistributedProgram& p, const program::platform::DeviceSpecification& d,
                                        const std::vector<std::size_t>& order) {
    using dist::Action2;
    using dist::Role;
    const auto refuse = [&](const std::string& why) -> DistributedPlan {
        throw DistributedUnsupported("run_distributed: dcsp " + p.name + ": " + why);
    };
    DistributedPlan out;
    DistributedLayout& L = out.layout;
    const std::uint32_t engines = static_cast<std::uint32_t>(d.dma.engines);
    const std::uint32_t mcs = static_cast<std::uint32_t>(d.memory.controllers.value_or(1));
    const std::uint32_t per = mcs ? engines / mcs : 0;
    const NodeConfig node_cfg = NodeConfig::from(d, 0);
    L.slot_bytes = node_cfg.l3_slot_bytes;

    // The operands: 32-bit words, tiles that fit an L2 slot, a base in DRAM each.
    std::uint64_t next = 0;
    for (const dist::Operand2& o : p.operands) {
        const Dim cols = o.is_vector ? 1 : o.tile_cols;
        if (o.tile_rows > node_cfg.l2.rows_per_slot || std::uint64_t(cols) * 4 > node_cfg.l2.row_bytes)
            return refuse("operand " + o.name + "'s " + std::to_string(o.tile_rows) + " x " + std::to_string(cols) +
                          " tile does not fit an L2 slot of " + std::to_string(node_cfg.l2.rows_per_slot) + " rows of " +
                          std::to_string(node_cfg.l2.row_bytes) + " bytes");
        const std::uint32_t stride = DistributedLayout::padded(std::uint64_t(o.tile_rows) * cols * 4);
        if (stride > L.slot_bytes) return refuse("operand " + o.name + "'s tile is larger than an L3 slot");
        const std::uint64_t span = std::uint64_t(stride) * o.tile_grid_rows() * o.tile_grid_cols();
        L.stride[o.name] = stride;
        L.in_base[o.name] = next;
        next += (span + 0xFFF) / 0x1000 * 0x1000;
        L.out_base[o.name] = next;
        next += (span + 0xFFF) / 0x1000 * 0x1000;
    }
    const auto bytes_of = [&](const TileCoord& t) {
        const dist::Operand2& o = *p.operand(t.operand);
        const auto s = DistributedLayout::shape(o, t);
        return DistributedLayout::padded(std::uint64_t(s.rows) * s.cols * 4);
    };

    out.program.nodes.resize(p.node_count());
    out.program.engines.resize(engines);
    for (std::uint32_t e = 0; e < engines; ++e) out.program.engines[e].flow.engine = e;
    // An engine's node is its Loads' (one, D1); an engine that only Stores takes its Stores' edge node.
    // Set apart, so the program's process order cannot decide which one a Load is checked against.
    std::vector<std::optional<std::uint32_t>> load_node(engines), store_node(engines);
    if (std::string why = unsupported(p, d); !why.empty()) return refuse(why);
    out.store_engine.assign(p.actions.size(), 0);

    const auto engine_of = [&](Dim mc, Dim e) -> std::uint32_t {
        const std::uint64_t g = std::uint64_t(mc) * per + e;
        if (e >= per || g >= engines) refuse("dma[" + std::to_string(mc) + ", " + std::to_string(e) + "] is not one of the deck's engines");
        return static_cast<std::uint32_t>(g);
    };
    const auto feed_port = [](Role r) -> std::uint32_t {
        return r == Role::FeedA ? 0 : r == Role::FeedB ? 1 : 2;
    };

    // Each process's own program, in its own order.
    for (const dist::Process2& pr : p.processes) {
        const dist::ProcessId& id = pr.id;
        for (std::size_t ai : pr.actions) {
            const Action2& a = p.actions[ai];
            const std::string at = id.to_string() + ": " + (a.line ? "line " + std::to_string(a.line) + ": " : "");
            if (!a.rows.empty()) return refuse(at + "a gather or scatter (run-time indices at the DMA arrive in step 5b)");
            switch (a.kind) {
                case Action2::Kind::Load: {
                    const std::uint32_t g = engine_of(id.mc, id.engine);
                    DmmProgram::Engine& eng = out.program.engines[g];
                    if (load_node[g] && *load_node[g] != a.to->node) return refuse(at + "an engine's Loads go to one node (D1)");
                    load_node[g] = static_cast<std::uint32_t>(a.to->node);
                    const dist::Operand2& o = *p.operand(a.tile.operand);
                    eng.program.push_back(l3_load(a.to->slot, L.in_base[o.name] + L.index(o, a.tile) * L.stride[o.name],
                                                  bytes_of(a.tile)));
                    eng.flow.loads.push_back({L.tile_key(a.tile), a.reads});
                    break;
                }
                case Action2::Kind::Store: {
                    const std::uint32_t g = engine_of(id.mc, id.engine);
                    const dist::Operand2& o = *p.operand(a.tile.operand);
                    out.program.engines[g].program.push_back(
                        l3_store(0, L.out_base[o.name] + L.index(o, a.tile) * L.stride[o.name], bytes_of(a.tile)));
                    out.store_engine[ai] = g;
                    break;
                }
                case Action2::Kind::Push: {
                    NodeProgram& np = out.program.nodes.at(id.node);
                    const std::uint32_t side = static_cast<std::uint32_t>(id.role);
                    SendMover::Send s{a.from->slot, L.tile_key(a.tile), 0, 0, a.reads};
                    if (a.to) {
                        s.to_node = static_cast<std::uint32_t>(a.to->node);
                        s.to_slot = a.to->slot;
                    } else {
                        const dist::Channel2& c = p.channels.at(a.channel);
                        const std::uint32_t g = engine_of(c.mc, c.engine);
                        s.to_engine = g;
                        if (!store_node[g]) store_node[g] = static_cast<std::uint32_t>(id.node);
                    }
                    np.sends[side].push_back(s);
                    break;
                }
                case Action2::Kind::Feed: {
                    NodeProgram& np = out.program.nodes.at(id.node);
                    const std::uint32_t k = feed_port(id.role);
                    np.l3_reads[k].push_back({a.from->slot, L.tile_key(a.tile), bytes_of(a.tile)});
                    break;
                }
                case Action2::Kind::Drain: {
                    NodeProgram& np = out.program.nodes.at(id.node);
                    np.l3_writes[3].push_back({a.to->slot, L.tile_key(a.tile), bytes_of(a.tile), a.reads});
                    break;
                }
                case Action2::Kind::Call:
                    return refuse(at + "a call (" + a.op + "): the compute tile joins the node in step 5b");
            }
        }
    }
    for (std::uint32_t g = 0; g < engines; ++g)
        out.program.engines[g].flow.node = load_node[g] ? *load_node[g] : store_node[g] ? *store_node[g] : 0;
    // Each send mover's credits: the slots of the channel it sends on to a neighbour.
    for (const dist::Channel2& c : p.channels)
        if (dist::is_send(c.from.role) && c.to == dist::Channel2::To::L3) {
            auto& credits = out.program.nodes.at(c.from.node).send_credits[static_cast<std::uint32_t>(c.from.role)];
            credits.insert(credits.end(), c.slots.begin(), c.slots.end());
        }

    // Each node's L2 program, in the order L-B ran its actions: a Move per feed, a Writeback per drain,
    // and a Release after a residency's last read.
    struct L2Residency {
        TileID id;
        std::uint32_t reads_left = 0;
        bool held = false;
    };
    std::vector<std::map<std::uint32_t, L2Residency>> live(p.node_count());
    for (std::size_t ai : order) {
        const Action2& a = p.actions.at(ai);
        if (a.kind != Action2::Kind::Feed && a.kind != Action2::Kind::Drain) continue;
        const dist::Operand2& o = *p.operand(a.tile.operand);
        const auto sh = DistributedLayout::shape(o, a.tile);
        const std::uint32_t key = static_cast<std::uint32_t>(L.tile_key(a.tile));
        const TileID tid{sw::kpu::isa::MatrixID::A, key, 0, 0};
        if (a.kind == Action2::Kind::Feed) {
            const Dim t = a.to->node;
            NodeProgram& np = out.program.nodes.at(t);
            const dist::ProcessId* who = nullptr;
            for (const dist::Process2& pr : p.processes)
                if (std::find(pr.actions.begin(), pr.actions.end(), ai) != pr.actions.end()) who = &pr.id;
            L2Action m = l2_move_dense(a.to->slot, tid, std::uint64_t(a.from->slot) * L.slot_bytes, sh.rows, sh.cols, 4, false);
            m.mover = feed_port(who->role);
            np.l2.push_back(m);
            live[t][a.to->slot] = L2Residency{tid, a.reads, a.reads == 0};
        } else {
            const Dim t = a.from->node;
            NodeProgram& np = out.program.nodes.at(t);
            L2Action w = l2_writeback_dense(a.from->slot, tid, std::uint64_t(a.to->slot) * L.slot_bytes, sh.rows, sh.cols, 4);
            w.mover = l2_port(NodeMover::C);
            w.l3_slot = a.to->slot;
            np.l2.push_back(w);
            auto it = live[t].find(a.from->slot);
            if (it == live[t].end()) return refuse("a drain of an L2 slot no feed filled");
            if (!it->second.held && --it->second.reads_left == 0) {
                np.l2.push_back(l2_release(a.from->slot, tid));
                live[t].erase(it);
            }
        }
    }
    return out;
}

struct DistributedRun {
    bool ok = false;
    std::string failure;                    // the first problem: a refusal, a deadlock, a violation
    std::vector<std::string> mismatches;    // tiles the machine left unlike L-B's
    Picoseconds time = 0;                   // the run's simulated time
    Cycle kpu_cycles = 0;
};

inline DistributedRun run_distributed(const dist::DistributedProgram& p, const program::platform::DeviceSpecification& d,
                                      const TileProgram& inputs, const DmmOptions& o = DmmOptions{},
                                      Picoseconds limit = 10'000'000'000) {
    DistributedRun r;
    if (std::string bad = dist::validate_structure(p); !bad.empty()) {
        r.failure = bad;
        return r;
    }
    if (const auto v = dist::check_distributed(p, d); !v.empty()) {
        r.failure = v.front().rule + " " + v.front().message;
        return r;
    }
    if (std::string why = unsupported(p, d); !why.empty())   // before L-B, which would run it in full
        throw DistributedUnsupported("run_distributed: dcsp " + p.name + ": " + why);
    dist::DistributedBehavioral lb;   // the oracle, and the order the L2 programs take
    lb.run(p, inputs);
    const DistributedPlan plan = plan_distributed(p, d, lb.executed());
    const DistributedLayout& L = plan.layout;
    DmmMachine m(d, plan.program, o);

    // Every engine's channel starts with every input's tiles.
    const auto words = [](const std::vector<float>& v) {
        std::vector<std::uint8_t> b(v.size() * 4);
        if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    for (const dist::Operand2& op : p.operands) {
        if (op.io == "out" || op.io == "temp") continue;
        const auto& values = inputs.operand(op.name);
        for (Dim ti = 0; ti < op.tile_grid_rows(); ++ti)
            for (Dim tj = 0; tj < op.tile_grid_cols(); ++tj) {
                std::vector<std::uint8_t> b = words(program::csp::BehavioralInterpreter::extract_tile(values, ti, tj));
                const TileCoord t{op.name, ti, tj};
                for (std::uint32_t e = 0; e < d.dma.engines; ++e)
                    m.channel(e).preload(L.in_base.at(op.name) + L.index(op, t) * L.stride.at(op.name), b);
            }
    }

    try {
        if (!m.sim().run_until_idle(limit)) {
            r.failure = "the run did not finish within " + std::to_string(limit) + " ps";
            return r;
        }
    } catch (const std::exception& e) {
        r.failure = e.what();
        return r;
    }
    r.time = m.sim().now();
    r.kpu_cycles = m.kpu().cycle();

    // Every slot, L3 and L2, against L-B's.
    const auto name_of = [&](std::uint64_t key) {
        for (const auto& [n, k] : L.key)
            if (k == key) return n;
        return std::string("tile ") + std::to_string(key);
    };
    for (Dim t = 0; t < p.node_count(); ++t) {
        const L3Node& n = m.node(static_cast<std::uint32_t>(t));
        for (std::uint32_t s = 0; s < n.config().l3_slots; ++s) {
            const auto want = lb.slot(dist::SlotRef{dist::SlotRef::Pool::L3, t, s});
            const bool held = n.l3().state(s) == MeshSlots::SlotState::Ready;
            const std::string where = "l3[" + std::to_string(t) + "]:" + std::to_string(s);
            if (!want) {
                if (n.l3().state(s) != MeshSlots::SlotState::Free)
                    r.mismatches.push_back(where + " holds a tile; L-B leaves it free");
                continue;
            }
            const auto k = L.key.find(want->first);
            if (!held || k == L.key.end() || !n.l3().holds(s, k->second)) {
                r.mismatches.push_back(where + " should hold " + want->first);
                continue;
            }
            const auto b = words(want->second);
            if (!std::equal(b.begin(), b.end(), n.l3().bytes(s).begin()))
                r.mismatches.push_back(where + ": " + want->first + "'s words differ from L-B's");
        }
        for (std::uint32_t s = 0; s < n.config().l2.slots; ++s) {
            const auto want = lb.slot(dist::SlotRef{dist::SlotRef::Pool::L2, t, s});
            const std::string where = "l2[" + std::to_string(t) + "]:" + std::to_string(s);
            const L2& l2 = n.l2();
            const bool live = l2.live(s);
            if (!want) {
                if (live) r.mismatches.push_back(where + " holds " + name_of(l2.tile(s).ti) + "; L-B leaves it free");
                continue;
            }
            const auto k = L.key.find(want->first);
            if (!live || k == L.key.end() || l2.tile(s).ti != k->second) {
                r.mismatches.push_back(where + " should hold " + want->first);
                continue;
            }
            // A lane a tile row: the slot's row k holds the tile's row k.
            const TileCoord& tc = L.coord.at(want->first);
            const auto sh = DistributedLayout::shape(*p.operand(tc.operand), tc);
            const auto b = words(want->second);
            const std::size_t lane = std::size_t(sh.cols) * 4;
            for (std::uint32_t row = 0; row < sh.rows; ++row) {
                const auto got = l2.bank_row(l2.bank(s, row), l2.index(s, row));
                if (!std::equal(b.begin() + row * lane, b.begin() + (row + 1) * lane, got.begin())) {
                    r.mismatches.push_back(where + ": " + want->first + "'s row " + std::to_string(row) +
                                           " differs from L-B's");
                    break;
                }
            }
        }
    }
    // Every stored tile, in its engine's channel, against L-B's DRAM.
    for (std::size_t ai = 0; ai < p.actions.size(); ++ai) {
        const dist::Action2& a = p.actions[ai];
        if (a.kind != dist::Action2::Kind::Store) continue;
        const dist::Operand2& op = *p.operand(a.tile.operand);
        const auto want =
            words(program::csp::BehavioralInterpreter::extract_tile(lb.result().operand(op.name), a.tile.ti, a.tile.tj));
        const auto got = m.channel(plan.store_engine[ai]).peek(L.out_base.at(op.name) + L.index(op, a.tile) * L.stride.at(op.name),
                                                           want.size());
        if (got != want) r.mismatches.push_back("DRAM: stored " + a.tile.to_string() + " differs from L-B's");
    }
    r.ok = r.mismatches.empty();
    if (!r.ok) r.failure = r.mismatches.front();
    return r;
}

}  // namespace sw::kpu::cycle
