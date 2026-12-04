#pragma once
// ============================================================================
// include/sw/kpu/program/csp/gen/distributed_gemm.hpp
// The P1 generator (#608; docs/plans/distributed-csp-programs.md §3.4): C = A . B as a program
// bound to a DMM mesh, edge-streamed and systolic, every hop one hop.
//
// THE DISTRIBUTION. C is stationary and block-distributed: node (r, c) owns an a x b block of C's
// tiles, rows [r*a, (r+1)*a), columns [c*b, (c+1)*b). C's tile grid must divide over the mesh.
//
// THE STREAMS, k outer:
//   A   enters each mesh row at its west edge node through a DMA engine, and moves east one hop at
//       a time: every node feeds it to its compute tile (bm.a) and pushes it on (bm.E). Node (r, c)
//       sees A[i, k] for its rows i, in the order k, then i.
//   B   enters each mesh column at its north edge node, and moves south the same way (bm.b, bm.S).
//   C   accumulates in the compute tile's L2 over k (a result expecting Kt - 1 merges), drains to L3
//       (bm.c), and moves north one hop at a time (bm.N), each node sending its own tiles and then
//       those from below; row 0 pushes them out of its north edge port to its DMA engine, which
//       stores them.
// Every edge node that takes a stream in (row 0 and column 0) has one DMA engine, on one channel
// (D1: one CSP per flow): the corner's carries A and B. A program needs that many engines.
//
// THE SLOTS, per node. L3: A in 2a, B in 2b, C's drains in 2, C in transit from the south in 2 (rows
// above the last). L2: a for A, b for B, a*b for the accumulators. A tile in a pool goes to slot
// n % pool, for the n-th tile of its stream; the reads it serves are its consumers: a feed, plus the
// push onward when there is a node beyond.
//
// THE INIT (#759; the flat generator's --init): each C tile's chain may open from an init, `call gemm(a, b) init d`.
//   bias-row  b[j] (a vector of C's width, in C's number system) enters each mesh column at its north edge node
//             with B, and moves south one hop at a time on its own channel. Node (r, c) holds its b tiles, each
//             fed to L2 once per row of C tiles it opens (a feeds), and pushed on south.
//   bias      D[i, j] (a tensor shaped as C) enters each mesh column at its north edge node with B, and moves
//             south: node (r, c) feeds the tiles of its own block and pushes on those of the rows below it.
//   accumulate  as bias, from C's own value: C is inout, loaded, and stored back, by the same DMA engine (each
//             has a DRAM channel of its own), which is why a tile init comes from the north, where C leaves.
// The init rides B's channels, one CSP per flow (D1), in a slot range of its own. A node's init pool holds every init tile it sees at once, so its pushes, which come before A's or B's on
// the same mover, never wait behind its own stream. The init tiles are fed to L2 by bm.x into two init slots,
// in the order the chains open, and each read once by its chain's first call.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/platform/mesh_layout.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp::gen {

struct DistributedGemm {
    Dim m = 0, n = 0, k = 0, tile = 0;
    std::string ab_type = "int8", c_type = "int32";
    std::string name = "gemm";
    std::string init = "none";   // none | bias | bias-row | accumulate (above)
};

class DistributedGenError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

inline DistributedProgram generate_distributed_gemm(const DistributedGemm& g, const platform::DeviceSpecification& d) {
    const auto fail = [&](const std::string& why) -> DistributedProgram {
        throw DistributedGenError("distributed gemm " + std::to_string(g.m) + "x" + std::to_string(g.n) + "x" +
                                  std::to_string(g.k) + " on \"" + d.name + "\": " + why);
    };
    if (g.m == 0 || g.n == 0 || g.k == 0 || g.tile == 0) return fail("M, N, K and the tile must be non-zero");
    std::string why;
    const auto L = platform::MeshLayout::of(d, &why);
    if (!L) return fail("not a mesh: " + why);
    const Dim R = L->rows(), C = L->cols();
    const auto tiles = [&](Dim x) { return x / g.tile + (x % g.tile != 0); };
    const Dim Mt = tiles(g.m), Nt = tiles(g.n), Kt = tiles(g.k);
    if (Mt % R != 0 || Nt % C != 0)
        return fail("C's " + std::to_string(Mt) + "x" + std::to_string(Nt) + " tiles do not divide over the " + std::to_string(R) +
                    "x" + std::to_string(C) + " mesh");
    const Dim a = Mt / R, b = Nt / C;
    if (g.init != "none" && g.init != "bias" && g.init != "bias-row" && g.init != "accumulate")
        return fail("init '" + g.init + "': none, bias, bias-row or accumulate");
    const bool row_init = g.init == "bias-row", tile_init = g.init == "bias" || g.init == "accumulate";
    const bool any_init = row_init || tile_init;
    const std::string X = g.init == "accumulate" ? "C" : "D";   // a tile init's operand
    // Pools, and the room the cluster gives them. The init pool (I0) holds every init tile a node sees: a bias
    // row's b tiles, or a tile init's tiles of this node's block and of every column east of it.
    const std::uint32_t pa = 2 * a, pb = 2 * b, pc = 2, pt = 2;
    const std::uint32_t A0 = 0, B0 = pa, C0 = pa + pb, T0 = C0 + pc, I0 = T0 + (R > 1 ? pt : 0);
    const auto init_pool = [&](Dim r) -> std::uint32_t { return row_init ? b : tile_init ? a * b * (R - r) : 0; };
    const Dim l3 = d.cluster->l3_tile.capacity_tiles, l2 = d.cluster->compute_tile.l2.slots;
    if (I0 + init_pool(0) > l3)
        return fail("a node needs " + std::to_string(I0 + init_pool(0)) + " L3 slots, and the tile has " + std::to_string(l3));
    const std::uint32_t L2I = a + b + a * b;   // the two init slots in L2, after the accumulators
    if (L2I + (any_init ? 2 : 0) > l2)
        return fail("a compute tile needs " + std::to_string(L2I + (any_init ? 2 : 0)) + " L2 slots, and it has " +
                    std::to_string(l2));
    const Dim mcs = d.memory.controllers.value_or(1), per_mc = d.dma.engines / mcs;
    const Dim inputs = R + C - 1;
    if (inputs > d.dma.engines)
        return fail(std::to_string(inputs) + " edge nodes take a stream in, one DMA engine each, and the device has " +
                    std::to_string(d.dma.engines));

    DistributedProgram p;
    p.name = g.name;
    p.rows = R;
    p.cols = C;
    p.operands = {MeshOperand{"A", false, g.m, g.k, g.tile, g.tile, g.ab_type, "in"},
                  MeshOperand{"B", false, g.k, g.n, g.tile, g.tile, g.ab_type, "in"},
                  MeshOperand{"C", false, g.m, g.n, g.tile, g.tile, g.c_type, g.init == "accumulate" ? "inout" : "out"}};
    if (row_init) p.operands.push_back(MeshOperand{"b", true, g.n, 1, g.tile, 1, g.c_type, "in"});
    if (g.init == "bias") p.operands.push_back(MeshOperand{"D", false, g.m, g.n, g.tile, g.tile, g.c_type, "in"});
    const auto node = [&](Dim r, Dim c) { return L->node(r, c); };
    const auto L3s = [](Dim t, std::uint32_t s) { return SlotRef{SlotRef::Pool::L3, t, s}; };
    const auto L2s = [](Dim t, std::uint32_t s) { return SlotRef{SlotRef::Pool::L2, t, s}; };
    const auto pool = [](std::uint32_t base, std::uint32_t n) {
        std::vector<std::uint32_t> v;
        for (std::uint32_t i = 0; i < n; ++i) v.push_back(base + i);
        return v;
    };
    std::map<std::string, std::size_t> proc;                  // process -> index
    const auto process = [&](const ProcessId& id) -> MeshProcess& {
        const auto [it, fresh] = proc.emplace(id.to_string(), p.processes.size());
        if (fresh) p.processes.push_back(MeshProcess{id, {}});
        return p.processes[it->second];
    };
    const auto act = [&](const ProcessId& id, MeshAction x) {
        process(id).actions.push_back(p.actions.size());
        p.actions.push_back(std::move(x));
    };
    const auto channel = [&](const std::string& name, const ProcessId& from, MeshChannel::To to, Dim t, Dim mc, Dim e,
                             std::vector<std::uint32_t> slots, std::uint32_t credits) {
        p.channels.push_back(MeshChannel{name, from, to, t, mc, e, std::move(slots), credits});
        return p.channels.size() - 1;
    };
    const auto mover = [&](Role r, Dim t) { return ProcessId{r, t, 0, 0}; };

    // The DMA engines, one per input edge node, spread over the controllers.
    std::map<Dim, ProcessId> engine_of;
    {
        Dim e = 0;
        for (Dim r = 0; r < R; ++r)
            for (Dim c = 0; c < C; ++c)
                if (r == 0 || c == 0) {
                    engine_of[node(r, c)] = ProcessId{Role::Dma, 0, e % mcs, e / mcs};
                    ++e;
                }
        (void)per_mc;
    }
    // The inbound channels: A from the west (the DMA engine at column 0), B from the north (the DMA
    // engine at row 0); one DMA channel per input node, owning its A and B pools.
    std::map<Dim, std::size_t> a_in, b_in;
    for (Dim r = 0; r < R; ++r)
        for (Dim c = 0; c < C; ++c) {
            const Dim t = node(r, c);
            const std::string sfx = std::to_string(t);
            if (r == 0 || c == 0) {
                std::vector<std::uint32_t> slots;
                if (c == 0) slots = pool(A0, pa);
                if (r == 0) for (std::uint32_t s : pool(B0, pb)) slots.push_back(s);
                if (any_init && r == 0)   // the init enters here, with B
                    for (std::uint32_t s : pool(I0, init_pool(r))) slots.push_back(s);
                const std::size_t ch = channel("in" + sfx, engine_of.at(t), MeshChannel::To::L3, t, 0, 0, slots, 0);
                if (c == 0) a_in[t] = ch;
                if (r == 0) b_in[t] = ch;
            }
            // B's hop south carries the init too, in its own slot range.
            std::vector<std::uint32_t> b_slots = pool(B0, pb);
            for (std::uint32_t s : pool(I0, init_pool(r))) b_slots.push_back(s);
            if (c > 0) a_in[t] = channel("a" + std::to_string(node(r, c - 1)) + "to" + sfx, mover(Role::SendE, node(r, c - 1)),
                                         MeshChannel::To::L3, t, 0, 0, pool(A0, pa), 0);
            if (r > 0) b_in[t] = channel("b" + std::to_string(node(r - 1, c)) + "to" + sfx, mover(Role::SendS, node(r - 1, c)),
                                         MeshChannel::To::L3, t, 0, 0, b_slots, 0);
        }

    // The init's channel into each node: B's, which carries its slots too.
    std::map<Dim, std::size_t> i_in;
    if (any_init)
        for (Dim r = 0; r < R; ++r)
            for (Dim c = 0; c < C; ++c) i_in[node(r, c)] = b_in.at(node(r, c));
    // The init tiles a node sees, in the order they arrive, each with the node that opens a chain from it.
    const auto init_tiles = [&](Dim r, Dim c) {
        std::vector<std::pair<TileCoord, Dim>> v;   // the tile, its owner's mesh row (a bias row: every row's)
        if (row_init)
            for (Dim jj = 0; jj < b; ++jj) v.push_back({TileCoord{"b", c * b + jj, 0}, r});
        if (tile_init)
            for (Dim rr = r; rr < R; ++rr)
                for (Dim ii = 0; ii < a; ++ii)
                    for (Dim jj = 0; jj < b; ++jj) v.push_back({TileCoord{X, rr * a + ii, c * b + jj}, rr});
        return v;
    };

    for (Dim r = 0; r < R; ++r)
        for (Dim c = 0; c < C; ++c) {
            const Dim t = node(r, c);
            const std::string sfx = std::to_string(t);
            const std::uint32_t a_reads = 1 + (c + 1 < C ? 1 : 0), b_reads = 1 + (r + 1 < R ? 1 : 0);
            // The init: loaded where it enters, then pushed on (south or east) before A's and B's streams.
            if (any_init) {
                const auto tiles = init_tiles(r, c);
                const bool enters = r == 0;
                const bool onward = row_init && r + 1 < R;   // a bias row: every tile also goes south
                for (std::size_t n = 0; n < tiles.size(); ++n) {
                    const auto& [tile, owner] = tiles[n];
                    const bool own = owner == r;
                    // Its reads here: a feed per chain it opens (a bias row: a rows; a tile: one), a push onward.
                    const std::uint32_t reads = (own ? (row_init ? a : 1) : 0) + (row_init ? (onward ? 1 : 0) : (own ? 0 : 1));
                    if (enters) {
                        MeshAction x;
                        x.kind = MeshAction::Kind::Load;
                        x.tile = tile;
                        x.to = L3s(t, I0 + static_cast<std::uint32_t>(n));
                        x.reads = reads;
                        x.channel = i_in.at(t);
                        act(engine_of.at(t), x);
                    }
                }
                // Pushed on south: a bias row (all of it), a tile init (the tiles of the rows below here).
                if (row_init && r + 1 < R) {
                    const Dim south = node(r + 1, c);
                    for (std::size_t n = 0; n < tiles.size(); ++n) {
                        MeshAction x;
                        x.kind = MeshAction::Kind::Push;
                        x.tile = tiles[n].first;
                        x.from = L3s(t, I0 + static_cast<std::uint32_t>(n));
                        x.to = L3s(south, I0 + static_cast<std::uint32_t>(n));
                        x.reads = a + (r + 2 < R ? 1 : 0);
                        x.channel = i_in.at(south);
                        act(mover(Role::SendS, t), x);
                    }
                }
                if (tile_init && r + 1 < R) {
                    const Dim south = node(r + 1, c);
                    std::uint32_t sent = 0;
                    for (std::size_t n = 0; n < tiles.size(); ++n) {
                        if (tiles[n].second == r) continue;   // its own: fed here
                        MeshAction x;
                        x.kind = MeshAction::Kind::Push;
                        x.tile = tiles[n].first;
                        x.from = L3s(t, I0 + static_cast<std::uint32_t>(n));
                        x.to = L3s(south, I0 + sent);   // the south node sees exactly these, in this order
                        x.reads = 1;   // at the south node: its feed, or its push on
                        x.channel = i_in.at(south);
                        act(mover(Role::SendS, t), x);
                        ++sent;
                    }
                }
            }
            // Loads at the edge, k outer: this k's A tiles, then its B tiles.
            if (r == 0 || c == 0)
                for (Dim k = 0; k < Kt; ++k) {
                    if (c == 0)
                        for (Dim ii = 0; ii < a; ++ii) {
                            MeshAction x;
                            x.kind = MeshAction::Kind::Load;
                            x.tile = TileCoord{"A", r * a + ii, k};
                            x.to = L3s(t, A0 + (k * a + ii) % pa);
                            x.reads = a_reads;
                            x.channel = a_in.at(t);
                            act(engine_of.at(t), x);
                        }
                    if (r == 0)
                        for (Dim jj = 0; jj < b; ++jj) {
                            MeshAction x;
                            x.kind = MeshAction::Kind::Load;
                            x.tile = TileCoord{"B", k, c * b + jj};
                            x.to = L3s(t, B0 + (k * b + jj) % pb);
                            x.reads = b_reads;
                            x.channel = b_in.at(t);
                            act(engine_of.at(t), x);
                        }
                }
            // A east and B south, one hop, into the neighbour's pool.
            if (c + 1 < C) {
                const Dim east = node(r, c + 1);
                const std::uint32_t reads = 1 + (c + 2 < C ? 1 : 0);
                for (Dim k = 0; k < Kt; ++k)
                    for (Dim ii = 0; ii < a; ++ii) {
                        const std::uint32_t s = A0 + (k * a + ii) % pa;
                        MeshAction x;
                        x.kind = MeshAction::Kind::Push;
                        x.tile = TileCoord{"A", r * a + ii, k};
                        x.from = L3s(t, s);
                        x.to = L3s(east, s);
                        x.reads = reads;
                        x.channel = a_in.at(east);
                        act(mover(Role::SendE, t), x);
                    }
            }
            if (r + 1 < R) {
                const Dim south = node(r + 1, c);
                const std::uint32_t reads = 1 + (r + 2 < R ? 1 : 0);
                for (Dim k = 0; k < Kt; ++k)
                    for (Dim jj = 0; jj < b; ++jj) {
                        const std::uint32_t s = B0 + (k * b + jj) % pb;
                        MeshAction x;
                        x.kind = MeshAction::Kind::Push;
                        x.tile = TileCoord{"B", k, c * b + jj};
                        x.from = L3s(t, s);
                        x.to = L3s(south, s);
                        x.reads = reads;
                        x.channel = b_in.at(south);
                        act(mover(Role::SendS, t), x);
                    }
            }
            // Feeds into the compute tile: A to L2 0..a-1 (read by b calls), B to a..a+b-1 (by a calls).
            const std::size_t fa = channel("fa" + sfx, mover(Role::FeedA, t), MeshChannel::To::L2, t, 0, 0, pool(0, a), 0);
            const std::size_t fb = channel("fb" + sfx, mover(Role::FeedB, t), MeshChannel::To::L2, t, 0, 0, pool(a, b), 0);
            const std::size_t cc = channel("cc" + sfx, ProcessId{Role::Compute, t, 0, 0}, MeshChannel::To::L2, t, 0, 0,
                                           pool(a + b, a * b), 0);
            const std::size_t dc = channel("dc" + sfx, mover(Role::Drain, t), MeshChannel::To::L3, t, 0, 0, pool(C0, pc), 0);
            // The init into L2: bm.x feeds each chain's init into one of two slots, in the order the chains open.
            if (any_init) {
                const std::size_t fx = channel("fx" + sfx, mover(Role::FeedX, t), MeshChannel::To::L2, t, 0, 0, pool(L2I, 2), 0);
                const auto tiles = init_tiles(r, c);
                std::uint32_t n = 0;
                for (Dim ii = 0; ii < a; ++ii)
                    for (Dim jj = 0; jj < b; ++jj, ++n) {
                        // This chain's init: b[jj] of this column, or X[ii, jj] of this node's block.
                        std::size_t at = 0;
                        for (std::size_t q = 0; q < tiles.size(); ++q)
                            if (tiles[q].second == r && tiles[q].first.ti == (row_init ? c * b + jj : r * a + ii) &&
                                tiles[q].first.tj == (row_init ? 0 : c * b + jj)) {
                                at = q;
                                break;
                            }
                        MeshAction x;
                        x.kind = MeshAction::Kind::Feed;
                        x.tile = tiles[at].first;
                        x.from = L3s(t, I0 + static_cast<std::uint32_t>(at));
                        x.to = L2s(t, L2I + n % 2);
                        x.reads = 1;
                        x.channel = fx;
                        act(mover(Role::FeedX, t), x);
                    }
            }
            for (Dim k = 0; k < Kt; ++k) {
                for (Dim ii = 0; ii < a; ++ii) {
                    MeshAction x;
                    x.kind = MeshAction::Kind::Feed;
                    x.tile = TileCoord{"A", r * a + ii, k};
                    x.from = L3s(t, A0 + (k * a + ii) % pa);
                    x.to = L2s(t, ii);
                    x.reads = b;
                    x.channel = fa;
                    act(mover(Role::FeedA, t), x);
                }
                for (Dim jj = 0; jj < b; ++jj) {
                    MeshAction x;
                    x.kind = MeshAction::Kind::Feed;
                    x.tile = TileCoord{"B", k, c * b + jj};
                    x.from = L3s(t, B0 + (k * b + jj) % pb);
                    x.to = L2s(t, a + jj);
                    x.reads = a;
                    x.channel = fb;
                    act(mover(Role::FeedB, t), x);
                }
                for (Dim ii = 0; ii < a; ++ii)
                    for (Dim jj = 0; jj < b; ++jj) {
                        MeshAction x;
                        x.kind = MeshAction::Kind::Call;
                        x.op = "gemm";
                        x.args = {L2s(t, ii), L2s(t, a + jj)};
                        x.to = L2s(t, a + b + ii * b + jj);
                        if (k == 0) {
                            if (any_init) {   // the chain opens from its init, in the slot it was fed to
                                x.args.push_back(L2s(t, L2I + (ii * b + jj) % 2));
                                x.init = true;
                            }
                            x.tile = TileCoord{"C", r * a + ii, c * b + jj};
                            x.merges = Kt - 1;
                            x.reads = 1;
                            x.channel = cc;
                        } else {
                            x.accumulate = true;
                        }
                        act(ProcessId{Role::Compute, t, 0, 0}, x);
                    }
            }
            for (Dim q = 0; q < a * b; ++q) {
                MeshAction x;
                x.kind = MeshAction::Kind::Drain;
                x.tile = TileCoord{"C", r * a + q / b, c * b + q % b};
                x.from = L2s(t, a + b + q);
                x.to = L3s(t, C0 + q % pc);
                x.reads = 1;
                x.channel = dc;
                act(mover(Role::Drain, t), x);
            }
        }

    // C north: each node sends its own tiles, then those from below; row 0 out of its edge port.
    for (Dim c = 0; c < C; ++c)
        for (Dim r = 0; r < R; ++r) {
            const Dim t = node(r, c);
            std::size_t ch;
            if (r == 0) ch = channel("st" + std::to_string(t), mover(Role::SendN, t), MeshChannel::To::Dma, 0, engine_of.at(t).mc,
                                     engine_of.at(t).engine, {}, 2);
            else ch = channel("c" + std::to_string(t) + "to" + std::to_string(node(r - 1, c)), mover(Role::SendN, t),
                              MeshChannel::To::L3, node(r - 1, c), 0, 0, pool(T0, pt), 0);
            std::uint32_t sent = 0;
            const auto push = [&](const TileCoord& tile, const SlotRef& from) {
                MeshAction x;
                x.kind = MeshAction::Kind::Push;
                x.tile = tile;
                x.from = from;
                if (r > 0) {
                    x.to = L3s(node(r - 1, c), T0 + sent % pt);
                    x.reads = 1;
                }
                x.channel = ch;
                act(mover(Role::SendN, t), x);
                ++sent;
            };
            for (Dim q = 0; q < a * b; ++q) push(TileCoord{"C", r * a + q / b, c * b + q % b}, L3s(t, C0 + q % pc));
            std::uint32_t got = 0;                            // what arrived from below, in its order
            for (Dim below = r + 1; below < R; ++below)
                for (Dim q = 0; q < a * b; ++q) push(TileCoord{"C", below * a + q / b, c * b + q % b}, L3s(t, T0 + got++ % pt));
            if (r == 0)
                for (Dim below = 0; below < R; ++below)
                    for (Dim q = 0; q < a * b; ++q) {
                        MeshAction x;
                        x.kind = MeshAction::Kind::Store;
                        x.tile = TileCoord{"C", below * a + q / b, c * b + q % b};
                        x.channel = ch;
                        act(engine_of.at(t), x);
                    }
        }
    return p;
}

} // namespace sw::kpu::program::csp::gen
