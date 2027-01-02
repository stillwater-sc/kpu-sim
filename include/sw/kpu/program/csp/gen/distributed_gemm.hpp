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
// THE K TILE (#887): A is tiled tile x tile_k and B tile_k x tile, so each call reduces tile_k of K in the PEs, and
// a C tile's chain is K / tile_k calls, merged in L2 as above. tile_k = K: one call per C tile, the whole reduction
// in the output-stationary array. 0: tile_k = tile, square tiles. Given, A's and B's tiles must fit an L2 slot as the
// machine holds them (A by its rows, B by its columns, tile lanes of tile_k elements, one vector of the array's side an
// L2 row: cycle/compute/l2_program.hpp) and an L3 slot.
//
// THE SLOTS, per node. L3: A in 2a, B in 2b, C's drains in 2, C in transit from the south in 2 (rows
// above the last). L2: a for A, b for B, a*b for the accumulators. A tile in a pool goes to slot
// n % pool, for the n-th tile of its stream; the reads it serves are its consumers: a feed, plus the
// push onward when there is a node beyond.
//
// THE L2 BANK GROUPS (docs/plans/l2-bank-architecture.md §3.2, Design B, step 4): on a deck whose L2 is built in bank
// groups (compute_tile.l2.sram), each slot is in a group of the hardware's, and the program chooses its slots from
// them. A's slots are group 0's, B's group 1's, so a command's two operands are read through different banks' read
// ports and filled through different write ports. The accumulators, the init and the epilogue's vectors (the result
// path: the Combiner's writes, its reads of a partial or an init, the drain's reads) take the other groups' slots,
// alternating group by group, so consecutive chains' C tiles are in different groups. The layout below is the
// program's logical one; l2_phys maps it onto the deck's slots (the identity without groups).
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

#include <algorithm>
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
    Dim tile_k = 0;   // K's tile (above): 0 is tile
    std::string ab_type = "int8", c_type = "int32";
    std::string name = "gemm";
    std::string init = "none";   // none | bias | bias-row | accumulate (above)
    // The epilogue (#759; the flat linear's and requantized matmul's, ported natively in the one-format
    // migration's M5-2a), in the Combiner's order: a bias row, a requantization, an activation, a block format.
    // Each column vector it reads (b, qm, qs) streams in with B, as a bias row's init does, and is fed into L2 per
    // chain by bm.x.
    bool bias = false;             // add(b): b[N], a column's element added down its rows, in C's accumulator's system
    std::string requant = "none";  // none | scale: by m and shift | channels: by the int32 vectors qm[N] and qs[N]
    std::int64_t requant_m = 1;
    int requant_shift = 0;
    std::string acc_type{};        // with a requant: C accumulates in it (int32), and is c_type once scaled
    std::string act{};             // relu | gelu | silu | atan; an integer result takes relu only
    std::string format{};          // mxint8 | mxfp8: an fp32 result, converted after its activation
    // Where it runs: combiner, on the gemm's whole result; or bm.egress, on the BlockMover's drain into L3. A
    // requantized result is scaled on the Combiner, so its epilogue runs there.
    std::string at = "combiner";
    // A node's block of C tiles in sub-blocks (M5-2b; the flat schedule's orders and staging, natively): each
    // sub-block's accumulators are live in L2 together, its chains run k by k, and it drains before the next opens.
    // 0 x 0: the whole block when it fits the L2, else the largest sub-block that does. When sub-blocks reuse A's
    // and B's tiles, every tile of the node's panels is held in L3 and fed once per sub-block that reads it.
    Dim sub_rows = 0, sub_cols = 0;
    std::string order = "row";     // row: a row of sub-blocks after another | col: a column after another
    bool stage_a = false;          // A's panel of a sub-block row fed into L2 once, for every sub-block of the row
    // Rounds of a sub-block's L2 slots (M5-2d; the flat --l2-buffers): 1, 2 (double buffering), or more, as many as
    // the L2 holds. With two or more, the next k's A and B tiles (the next row's staged panel) are fed while this
    // k's calls read theirs, and the next sub-block's chains open while this one's drain: round k mod l2_buffers,
    // so a slot's credit is rarely what waits. Each round takes A's, B's and the accumulators' slots.
    int l2_buffers = 1;
    // Every input tile a node feeds is in its L3 at time 0 (#1057, docs/plans/csp-preload.md §3.5): a preload per
    // tile, in a slot of the node's own, read by its feeds only. No DMA load, no push east or south, no inbound
    // channel: every node can start at once. The result path (the drains, C north, the stores) is unchanged.
    bool preload = false;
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
    const Dim tk = g.tile_k ? g.tile_k : g.tile;
    const Dim Mt = tiles(g.m), Nt = tiles(g.n), Kt = g.k / tk + (g.k % tk != 0);
    if (g.tile_k) {   // A's and B's tiles as the machine holds them (run_distributed's operand layout)
        const auto& ct = d.cluster->compute_tile.l2;
        const std::uint64_t w = g.ab_type == "int8" ? 1 : 4;
        const std::string shape = std::to_string(g.tile) + " x " + std::to_string(tk);
        const std::string tiles_named = "A's " + shape + " and B's " + std::to_string(tk) + " x " + std::to_string(g.tile) + " tiles";
        // One vector an L2 row (step 1b): A's lanes in vectors of the array's rows, B's of its columns, tile-major,
        // (nv − 1)·D + lanes rows a slot, each vector one row.
        const auto& fab = d.cluster->compute_tile.fabric;
        for (const Dim dv : {fab.pe_rows, fab.pe_cols}) {
            const Dim nv = tk > dv ? (tk + dv - 1) / dv : 1;
            const Dim rows = nv == 1 ? g.tile : (nv - 1) * dv + g.tile;
            const std::uint64_t row = std::uint64_t(nv == 1 ? tk : dv) * w;
            if ((nv > 1 && g.tile > dv) || rows > ct.rows_per_slot || row > ct.row_bytes)
                return fail("--tile-k " + std::to_string(tk) + ": " + tiles_named + " do not fit an L2 slot of " +
                            std::to_string(ct.rows_per_slot) + " rows of " + std::to_string(ct.row_bytes) +
                            " bytes, a vector a row (" + std::to_string(g.tile) + " lanes of " + std::to_string(nv) +
                            " vectors of " + std::to_string(row) + " bytes: " + std::to_string(rows) + " rows)");
        }
        const std::uint64_t bytes = (std::uint64_t(g.tile) * tk * w + 63) / 64 * 64;
        if (bytes > d.cluster->l3_tile.slot_bytes)
            return fail("--tile-k " + std::to_string(tk) + ": " + tiles_named + " are " + std::to_string(bytes) +
                        " bytes each, larger than an L3 slot's " + std::to_string(d.cluster->l3_tile.slot_bytes));
    }
    if (Mt % R != 0 || Nt % C != 0)
        return fail("C's " + std::to_string(Mt) + "x" + std::to_string(Nt) + " tiles do not divide over the " + std::to_string(R) +
                    "x" + std::to_string(C) + " mesh");
    const Dim a = Mt / R, b = Nt / C;
    if (g.init != "none" && g.init != "bias" && g.init != "bias-row" && g.init != "accumulate")
        return fail("init '" + g.init + "': none, bias, bias-row or accumulate");
    const bool row_init = g.init == "bias-row", tile_init = g.init == "bias" || g.init == "accumulate";
    const bool any_init = row_init || tile_init;
    const std::string X = g.init == "accumulate" ? "C" : "D";   // a tile init's operand
    // The epilogue's checks, each refused by name before anything is built.
    if (g.requant != "none" && g.requant != "scale" && g.requant != "channels")
        return fail("requant '" + g.requant + "': none, scale or channels");
    const bool requant = g.requant != "none";
    if (requant != !g.acc_type.empty())
        return fail(requant ? "a requantized C needs its accumulator's number system (acc_type)"
                            : "C accumulates in " + g.acc_type + " only to be requantized into " + g.c_type + " (requant)");
    if (requant && g.acc_type == g.c_type) return fail("a requantization takes C from its accumulator's " + g.acc_type + " into another system");
    if (requant && g.init == "accumulate")
        return fail("init accumulate starts C from its stored " + g.c_type + " values, not its accumulator's " + g.acc_type);
    if (!g.act.empty() && g.act != "relu" && g.act != "gelu" && g.act != "silu" && g.act != "atan")
        return fail("act '" + g.act + "': relu, gelu, silu or atan");
    if (!g.act.empty() && g.act != "relu" && g.c_type != "fp32")
        return fail("an " + g.c_type + " result takes relu only; " + g.act + " needs real values");
    if (!g.format.empty() && g.format != "mxint8" && g.format != "mxfp8") return fail("format '" + g.format + "': mxint8 or mxfp8");
    if (!g.format.empty() && g.c_type != "fp32") return fail("a block format converts an fp32 result, and C is " + g.c_type);
    if (g.at != "combiner" && g.at != "bm.egress") return fail("at '" + g.at + "': combiner or bm.egress");
    if (requant && g.at != "combiner") return fail("a requantized C is scaled on the Combiner, so its epilogue runs there (at combiner)");
    if (g.bias && row_init) return fail("a bias row as the init and as the epilogue's add would both be b");
    if (g.bias && g.c_type != "fp32" && !requant)
        return fail("a bias adds to an fp32 result, or to an accumulator before its requantization; C is " + g.c_type);
    // The accumulator's number system: an init's, and a bias's.
    const std::string acc = g.acc_type.empty() ? g.c_type : g.acc_type;
    // The epilogue's stages, and the column vectors they read, in order; on the gemm or on the drain.
    std::vector<EpilogueStage> stages;
    std::vector<std::string> vecs;
    if (g.bias) {
        stages.push_back(EpilogueStage{"add", 1, 1, 0});
        vecs.push_back("b");
    }
    if (g.requant == "scale") stages.push_back(EpilogueStage{"scale", 0, g.requant_m, g.requant_shift});
    if (g.requant == "channels") {
        stages.push_back(EpilogueStage{"scale", 2, 1, 0});
        vecs.push_back("qm");
        vecs.push_back("qs");
    }
    if (!g.act.empty()) stages.push_back(EpilogueStage{g.act, 0, 1, 0});
    if (!g.format.empty()) stages.push_back(EpilogueStage{g.format, 0, 1, 0});
    const bool on_drain = g.at == "bm.egress";
    const auto nv = static_cast<std::uint32_t>(vecs.size());
    // The sub-blocks (above), and the L2 a sub-block takes: A's tiles (a staged panel: a sub-block row's, every
    // k), B's, the accumulators, then the init's two slots and two rounds of the epilogue's vectors (L2X).
    const Dim l3 = d.cluster->l3_tile.capacity_tiles, l2 = d.cluster->compute_tile.l2.slots;
    const std::uint32_t L2X = (any_init ? 2 : 0) + 2 * nv;
    if (g.order != "row" && g.order != "col") return fail("order '" + g.order + "': row or col");
    if (g.stage_a && g.order != "row")
        return fail("a staged A panel serves its row of sub-blocks, one after another: order row");
    if ((g.sub_rows == 0) != (g.sub_cols == 0)) return fail("sub_rows and sub_cols are given together (0 and 0: fit the L2)");
    if (g.sub_rows && (a % g.sub_rows != 0 || b % g.sub_cols != 0))
        return fail("a " + std::to_string(g.sub_rows) + "x" + std::to_string(g.sub_cols) + " sub-block does not divide a node's " +
                    std::to_string(a) + "x" + std::to_string(b) + " block of C tiles");
    // Any number of rounds the L2 holds (the slot check below refuses the rest); 64 keeps the slot arithmetic small.
    if (g.l2_buffers < 1 || g.l2_buffers > 64)
        return fail("l2_buffers " + std::to_string(g.l2_buffers) + ": 1 to 64 rounds");
    const auto bufs = static_cast<Dim>(g.l2_buffers);
    const auto l2_need = [&](Dim x, Dim y) -> Dim { return bufs * ((g.stage_a ? x * Kt : x) + y + x * y) + L2X; };
    // The deck's bank groups (above): each group's slots, in slot order. A takes group 0's, B group 1's, and the
    // result path every other group's, interleaved: the first slot of each, then the second of each, and so on.
    const auto& sram = d.cluster->compute_tile.l2.sram;
    std::vector<std::uint32_t> in_a, in_b, in_res;
    if (sram) {
        Dim groups = 0;
        for (const Dim s : sram->slot_groups) groups = std::max(groups, s + 1);
        if (groups < 3)
            return fail("the L2's slots are in " + std::to_string(groups) + " bank groups: A, B and the results take one "
                        "each at least (docs/plans/l2-bank-architecture.md §3.2)");
        std::vector<std::vector<std::uint32_t>> in(groups);
        for (std::size_t s = 0; s < sram->slot_groups.size(); ++s) in[sram->slot_groups[s]].push_back(static_cast<std::uint32_t>(s));
        in_a = in[0];
        in_b = in[1];
        for (std::size_t q = 0, more = 1; more; ++q) {
            more = 0;
            for (Dim gi = 2; gi < groups; ++gi)
                if (q < in[gi].size()) {
                    in_res.push_back(in[gi][q]);
                    more = 1;
                }
        }
    }
    // Whether a sub-block's slots fit the L2: in all, or each role in its groups.
    const auto l2_fits = [&](Dim x, Dim y) {
        if (!sram) return l2_need(x, y) <= l2;
        return bufs * (g.stage_a ? x * Kt : x) <= in_a.size() && bufs * y <= in_b.size() &&
               bufs * x * y + L2X <= in_res.size();
    };
    const auto l2_room = [&](Dim x, Dim y) {
        if (!sram) return std::to_string(l2_need(x, y)) + " L2 slots";
        return std::to_string(bufs * (g.stage_a ? x * Kt : x)) + " of A's group's L2 slots, " + std::to_string(bufs * y) +
               " of B's and " + std::to_string(bufs * x * y + L2X) + " of the result groups'";
    };
    const std::string l2_has = !sram ? std::to_string(l2)
                                     : std::to_string(in_a.size()) + ", " + std::to_string(in_b.size()) + " and " +
                                           std::to_string(in_res.size());
    Dim sa = g.sub_rows, sb = g.sub_cols;
    if (sa == 0)   // the largest that fits, the squarest of those, the taller of those
        for (Dim x = 1; x <= a; ++x)
            for (Dim y = 1; y <= b; ++y) {
                if (a % x != 0 || b % y != 0 || !l2_fits(x, y)) continue;
                const auto skew = [](Dim u, Dim v) { return u > v ? u - v : v - u; };
                if (x * y > sa * sb || (x * y == sa * sb && (skew(x, y) < skew(sa, sb) || (skew(x, y) == skew(sa, sb) && x > sa)))) {
                    sa = x;
                    sb = y;
                }
            }
    if (sa == 0 || !l2_fits(sa, sb))
        return fail("a compute tile needs " + l2_room(sa ? sa : 1, sb ? sb : 1) + " for " +
                    (sa ? "a " + std::to_string(sa) + "x" + std::to_string(sb) : std::string("even a 1x1")) +
                    " sub-block, and it has " + l2_has);
    const bool sub = sa < a || sb < b;
    // Each A tile's feeds at a node: one per sub-block column (one when staged); each B tile's: one per sub-block row.
    const auto nA = static_cast<std::uint32_t>(g.stage_a ? 1 : b / sb), nB = static_cast<std::uint32_t>(a / sa);
    // The sub-blocks' origins in order, and every chain (a C tile of the node's block) in the order it opens,
    // runs and drains: the feeds, the calls, the drains and C's pushes north all follow it.
    std::vector<std::pair<Dim, Dim>> blocks, chains;
    for (Dim u = 0; u < (g.order == "row" ? a / sa : b / sb); ++u)
        for (Dim v = 0; v < (g.order == "row" ? b / sb : a / sa); ++v)
            blocks.push_back(g.order == "row" ? std::pair<Dim, Dim>{u * sa, v * sb} : std::pair<Dim, Dim>{v * sa, u * sb});
    for (const auto& [i0, j0] : blocks)
        for (Dim il = 0; il < sa; ++il)
            for (Dim jl = 0; jl < sb; ++jl) chains.push_back({i0 + il, j0 + jl});
    // A chain's init slot, one of two. Consecutive chains that open from one init tile (a bias row's b[j], down a
    // column of chains) share its copy: fed once, and read once by each. Two live copies of a tile in one L2 are not
    // a program the tile-op trace can record (one-format migration, M6-1). init_reads is a run's reads, at its first chain; 0 after.
    std::vector<std::uint32_t> init_slot(chains.size(), 0), init_reads(chains.size(), 0);
    for (std::size_t n = 0, first = 0, runs = 0; n < chains.size(); ++n)
        if (n > 0 && row_init && chains[n].second == chains[n - 1].second) {
            init_slot[n] = init_slot[n - 1];
            ++init_reads[first];
        } else {
            first = n;
            init_slot[n] = static_cast<std::uint32_t>(runs++ % 2);
            init_reads[n] = 1;
        }
    // A bias row's b[jj] is fed into L2 once per run of chains it opens: its L3 copy's reads, with the push onward.
    std::vector<std::uint32_t> row_feeds(static_cast<std::size_t>(b), 0);
    if (row_init)
        for (std::size_t n = 0; n < chains.size(); ++n)
            if (init_reads[n]) ++row_feeds[static_cast<std::size_t>(chains[n].second)];
    // Pools, and the room the cluster gives them: two rounds of A and B when the block is one sub-block; every
    // tile of the node's panels when sub-blocks reuse them. The init pool (I0) holds every init tile a node sees:
    // a bias row's b tiles, or a tile init's tiles of this node's block and of every column east of it.
    // Preloaded, every tile has a slot of its own too: a freed preloaded slot is never refilled (#1057, Q2).
    const bool every_tile = sub || g.preload;
    const std::uint32_t pa = static_cast<std::uint32_t>(every_tile ? a * Kt : 2 * a),
                        pb = static_cast<std::uint32_t>(every_tile ? Kt * b : 2 * b);
    const std::uint32_t pc = 2, pt = 2;
    const std::uint32_t A0 = 0, B0 = pa, C0 = pa + pb, T0 = C0 + pc, I0 = T0 + (R > 1 ? pt : 0);
    const auto init_pool = [&](Dim r) -> std::uint32_t { return row_init ? b : tile_init ? a * b * (R - r) : 0; };
    // The epilogue's column vectors, after the init's: each vector's b tiles of this node's columns, every node.
    const auto V0 = [&](Dim r) -> std::uint32_t { return I0 + init_pool(r); };
    if (V0(0) + nv * b > l3)
        return fail("a node needs " + std::to_string(V0(0) + nv * b) + " L3 slots, and the tile has " + std::to_string(l3));
    // In L2: A's slots (LA: a round of LA1 each), B's, the accumulators (ACC), the two init slots (L2I), the
    // vectors' rounds (L2E). A round of each per L2 buffer.
    const auto LA1 = static_cast<std::uint32_t>(g.stage_a ? sa * Kt : sa), LA = static_cast<std::uint32_t>(bufs) * LA1;
    const auto NB = static_cast<std::uint32_t>(bufs * sb), NACC = static_cast<std::uint32_t>(bufs * sa * sb);
    const std::uint32_t ACC = LA + NB, L2I = ACC + NACC;
    // A's slot for row il at the node's step `st` (its sub-block's k steps, one sub-block after another), or for k
    // of a staged panel of sub-block row u; B's for column jl at step st; a sub-block's accumulator for (il, jl):
    // each in its round. The rounds alternate by the step, not by k, so a sub-block's first step never meets
    // the previous one's last in a slot (an odd K, or one step a chain).
    const auto a_slot = [&](Dim u, Dim st, Dim k, Dim il) {
        return static_cast<std::uint32_t>(g.stage_a ? (u % bufs) * LA1 + k * sa + il : (st % bufs) * sa + il);
    };
    const auto b_slot = [&](Dim st, Dim jl) { return LA + static_cast<std::uint32_t>((st % bufs) * sb + jl); };
    const auto acc_slot = [&](Dim bi, Dim il, Dim jl) {
        return ACC + static_cast<std::uint32_t>((bi % bufs) * sa * sb + il * sb + jl);
    };
    const std::uint32_t L2E = L2I + (any_init ? 2 : 0);
    // The logical layout onto the deck's slots (THE L2 BANK GROUPS, above): A's [0, LA) onto group 0's slots, B's
    // [LA, ACC) onto group 1's, and the accumulators, the init and the vectors [ACC, L2I + L2X) onto the result groups'.
    std::vector<std::uint32_t> l2_phys;
    for (std::uint32_t s = 0; s < L2I + L2X; ++s)
        l2_phys.push_back(!sram ? s : s < LA ? in_a[s] : s < ACC ? in_b[s - LA] : in_res[s - ACC]);
    const Dim mcs = d.memory.controllers.value_or(1), per_mc = d.dma.engines / mcs;
    const Dim inputs = R + C - 1;
    if (inputs > d.dma.engines)
        return fail(std::to_string(inputs) + " edge nodes take a stream in, one DMA engine each, and the device has " +
                    std::to_string(d.dma.engines));

    DistributedProgram p;
    p.name = g.name;
    p.rows = R;
    p.cols = C;
    p.operands = {MeshOperand{"A", false, g.m, g.k, g.tile, tk, g.ab_type, "in"},
                  MeshOperand{"B", false, g.k, g.n, tk, g.tile, g.ab_type, "in"},
                  MeshOperand{"C", false, g.m, g.n, g.tile, g.tile, g.c_type, g.init == "accumulate" ? "inout" : "out"}};
    p.operands.back().acc = g.acc_type;
    if (row_init) p.operands.push_back(MeshOperand{"b", true, g.n, 1, g.tile, 1, acc, "in"});
    if (g.init == "bias") p.operands.push_back(MeshOperand{"D", false, g.m, g.n, g.tile, g.tile, acc, "in"});
    for (const std::string& v : vecs)   // a bias in the accumulator's system; a scale's multipliers and shifts, int32
        p.operands.push_back(MeshOperand{v, true, g.n, 1, g.tile, 1, v == "b" ? acc : "int32", "in"});
    const auto node = [&](Dim r, Dim c) { return L->node(r, c); };
    const auto L3s = [](Dim t, std::uint32_t s) { return SlotRef{SlotRef::Pool::L3, t, s}; };
    const auto L2s = [&](Dim t, std::uint32_t s) { return SlotRef{SlotRef::Pool::L2, t, l2_phys.at(s)}; };
    const auto pool = [](std::uint32_t base, std::uint32_t n) {
        std::vector<std::uint32_t> v;
        for (std::uint32_t i = 0; i < n; ++i) v.push_back(base + i);
        return v;
    };
    const auto l2_pool = [&](std::uint32_t base, std::uint32_t n) {   // an L2 channel's slots, on the deck's
        std::vector<std::uint32_t> v;
        for (std::uint32_t i = 0; i < n; ++i) v.push_back(l2_phys.at(base + i));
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
            if (g.preload) continue;   // no tile arrives: each is in its slot from 0
            if (r == 0 || c == 0) {
                std::vector<std::uint32_t> slots;
                if (c == 0) slots = pool(A0, pa);
                if (r == 0) for (std::uint32_t s : pool(B0, pb)) slots.push_back(s);
                if (r == 0)   // the init and the epilogue's vectors enter here, with B
                    for (std::uint32_t s : pool(I0, init_pool(r) + nv * b)) slots.push_back(s);
                const std::size_t ch = channel("in" + sfx, engine_of.at(t), MeshChannel::To::L3, t, 0, 0, slots, 0);
                if (c == 0) a_in[t] = ch;
                if (r == 0) b_in[t] = ch;
            }
            // B's hop south carries the init and the epilogue's vectors too, each in its own slot range.
            std::vector<std::uint32_t> b_slots = pool(B0, pb);
            for (std::uint32_t s : pool(I0, init_pool(r) + nv * b)) b_slots.push_back(s);
            if (c > 0) a_in[t] = channel("a" + std::to_string(node(r, c - 1)) + "to" + sfx, mover(Role::SendE, node(r, c - 1)),
                                         MeshChannel::To::L3, t, 0, 0, pool(A0, pa), 0);
            if (r > 0) b_in[t] = channel("b" + std::to_string(node(r - 1, c)) + "to" + sfx, mover(Role::SendS, node(r - 1, c)),
                                         MeshChannel::To::L3, t, 0, 0, b_slots, 0);
        }

    // The init's channel into each node: B's, which carries its slots too.
    std::map<Dim, std::size_t> i_in;
    if (any_init && !g.preload)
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
            const std::uint32_t a_reads = nA + (c + 1 < C ? 1 : 0), b_reads = nB + (r + 1 < R ? 1 : 0);
            const auto preload = [&](const TileCoord& tile, std::uint32_t slot, std::uint32_t reads) {
                p.preloads.push_back(MeshPreload{tile, L3s(t, slot), reads, 0});
            };
            // Preloaded: the node's own tiles in its slots, read by its feeds only (a feed per run of chains a bias
            // row's tile opens, one per tile init, a chain per epilogue vector), and nothing loaded or pushed.
            if (g.preload) {
                if (any_init) {
                    const auto tiles = init_tiles(r, c);
                    for (std::size_t n = 0; n < tiles.size(); ++n)
                        if (tiles[n].second == r) preload(tiles[n].first, I0 + static_cast<std::uint32_t>(n), row_init ? row_feeds[n] : 1);
                }
                for (std::uint32_t v = 0; v < nv; ++v)
                    for (Dim jj = 0; jj < b; ++jj)
                        preload(TileCoord{vecs[v], c * b + jj, 0}, V0(r) + v * static_cast<std::uint32_t>(b) + static_cast<std::uint32_t>(jj),
                                static_cast<std::uint32_t>(a));
                for (Dim k = 0; k < Kt; ++k) {
                    for (Dim ii = 0; ii < a; ++ii) preload(TileCoord{"A", r * a + ii, k}, A0 + static_cast<std::uint32_t>(k * a + ii), nA);
                    for (Dim jj = 0; jj < b; ++jj) preload(TileCoord{"B", k, c * b + jj}, B0 + static_cast<std::uint32_t>(k * b + jj), nB);
                }
            }
            // The init: loaded where it enters, then pushed on (south or east) before A's and B's streams.
            if (any_init && !g.preload) {
                const auto tiles = init_tiles(r, c);
                const bool enters = r == 0;
                const bool onward = row_init && r + 1 < R;   // a bias row: every tile also goes south
                for (std::size_t n = 0; n < tiles.size(); ++n) {
                    const auto& [tile, owner] = tiles[n];
                    const bool own = owner == r;
                    // Its reads here: a feed per run of chains it opens (a bias row: row_feeds; a tile: one), a push onward.
                    const std::uint32_t reads =
                        (own ? (row_init ? row_feeds[n] : 1) : 0) + (row_init ? (onward ? 1 : 0) : (own ? 0 : 1));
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
                        x.reads = row_feeds[n] + (r + 2 < R ? 1 : 0);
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
            // The epilogue's vectors: loaded at row 0, each tile read by this column's a chains here and pushed on
            // south; every node holds its own copy to the end of its chains.
            for (std::uint32_t v = 0; v < nv && !g.preload; ++v)
                for (Dim jj = 0; jj < b; ++jj) {
                    const TileCoord tile{vecs[v], c * b + jj, 0};
                    const std::uint32_t at = v * static_cast<std::uint32_t>(b) + static_cast<std::uint32_t>(jj);
                    if (r == 0) {
                        MeshAction x;
                        x.kind = MeshAction::Kind::Load;
                        x.tile = tile;
                        x.to = L3s(t, V0(r) + at);
                        x.reads = a + (r + 1 < R ? 1 : 0);
                        x.channel = b_in.at(t);
                        act(engine_of.at(t), x);
                    }
                    if (r + 1 < R) {
                        const Dim south = node(r + 1, c);
                        MeshAction x;
                        x.kind = MeshAction::Kind::Push;
                        x.tile = tile;
                        x.from = L3s(t, V0(r) + at);
                        x.to = L3s(south, V0(r + 1) + at);
                        x.reads = a + (r + 2 < R ? 1 : 0);
                        x.channel = b_in.at(south);
                        act(mover(Role::SendS, t), x);
                    }
                }
            // Loads at the edge, k outer: this k's A tiles, then its B tiles.
            if ((r == 0 || c == 0) && !g.preload)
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
            if (c + 1 < C && !g.preload) {
                const Dim east = node(r, c + 1);
                const std::uint32_t reads = nA + (c + 2 < C ? 1 : 0);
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
            if (r + 1 < R && !g.preload) {
                const Dim south = node(r + 1, c);
                const std::uint32_t reads = nB + (r + 2 < R ? 1 : 0);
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
            // Feeds into the compute tile: A to its LA slots, B after them (each read by a sub-block's calls).
            const std::size_t fa = channel("fa" + sfx, mover(Role::FeedA, t), MeshChannel::To::L2, t, 0, 0, l2_pool(0, LA), 0);
            const std::size_t fb = channel("fb" + sfx, mover(Role::FeedB, t), MeshChannel::To::L2, t, 0, 0,
                                           l2_pool(LA, NB), 0);
            const std::size_t cc = channel("cc" + sfx, ProcessId{Role::Compute, t, 0, 0}, MeshChannel::To::L2, t, 0, 0,
                                           l2_pool(ACC, NACC), 0);
            const std::size_t dc = channel("dc" + sfx, mover(Role::Drain, t), MeshChannel::To::L3, t, 0, 0, pool(C0, pc), 0);
            // The epilogue's vectors of chain n (its column's tiles), into the second round's slots when n is odd.
            const auto feed_vecs = [&](std::size_t fx, Dim n) {
                for (std::uint32_t v = 0; v < nv; ++v) {
                    const Dim jj = chains[n].second;
                    MeshAction x;
                    x.kind = MeshAction::Kind::Feed;
                    x.tile = TileCoord{vecs[v], c * b + jj, 0};
                    x.from = L3s(t, V0(r) + v * static_cast<std::uint32_t>(b) + static_cast<std::uint32_t>(jj));
                    x.to = L2s(t, L2E + static_cast<std::uint32_t>(n % 2) * nv + v);
                    x.reads = 1;
                    x.channel = fx;
                    act(mover(Role::FeedX, t), x);
                }
            };
            const auto vec_slots = [&](Dim n) {
                std::vector<SlotRef> v;
                for (std::uint32_t e = 0; e < nv; ++e) v.push_back(L2s(t, L2E + static_cast<std::uint32_t>(n % 2) * nv + e));
                return v;
            };
            const std::size_t fx = L2X ? channel("fx" + sfx, mover(Role::FeedX, t), MeshChannel::To::L2, t, 0, 0, l2_pool(L2I, L2X), 0)
                                       : kNoChannel;
            // The init into L2: bm.x feeds each chain's init into one of two slots, in the order the chains open,
            // and with it the chain's epilogue vectors when the gemm reads them. A drain's are fed after every
            // init, since the drains run after every chain has opened.
            if (any_init || (nv && !on_drain)) {
                const auto tiles = init_tiles(r, c);
                for (Dim n = 0; n < chains.size(); ++n) {
                        const auto [ii, jj] = chains[n];
                        if (!any_init || init_reads[n] == 0) {   // no init, or the run's copy is in L2 already
                            if (!on_drain) feed_vecs(fx, n);
                            continue;
                        }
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
                        x.to = L2s(t, L2I + init_slot[n]);
                        x.reads = init_reads[n];
                        x.channel = fx;
                        act(mover(Role::FeedX, t), x);
                        if (!on_drain) feed_vecs(fx, n);
                    }
            }
            if (nv && on_drain)
                for (Dim n = 0; n < chains.size(); ++n) feed_vecs(fx, n);
            const auto feed_a = [&](Dim ii, Dim k, std::uint32_t to, std::uint32_t reads) {
                MeshAction x;
                x.kind = MeshAction::Kind::Feed;
                x.tile = TileCoord{"A", r * a + ii, k};
                x.from = L3s(t, A0 + static_cast<std::uint32_t>((k * a + ii) % pa));
                x.to = L2s(t, to);
                x.reads = reads;
                x.channel = fa;
                act(mover(Role::FeedA, t), x);
            };
            for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
                const auto [i0, j0] = blocks[bi];
                // A staged panel: the sub-block row's A tiles for every k, read by every call of the row.
                if (g.stage_a && j0 == 0)
                    for (Dim k = 0; k < Kt; ++k)
                        for (Dim il = 0; il < sa; ++il)
                            feed_a(i0 + il, k, a_slot(i0 / sa, 0, k, il), static_cast<std::uint32_t>(b));
                for (Dim k = 0; k < Kt; ++k) {
                    const Dim st = static_cast<Dim>(bi) * Kt + k;   // the node's step
                    if (!g.stage_a)
                        for (Dim il = 0; il < sa; ++il)
                            feed_a(i0 + il, k, a_slot(i0 / sa, st, k, il), static_cast<std::uint32_t>(sb));
                    for (Dim jl = 0; jl < sb; ++jl) {
                        MeshAction x;
                        x.kind = MeshAction::Kind::Feed;
                        x.tile = TileCoord{"B", k, c * b + j0 + jl};
                        x.from = L3s(t, B0 + static_cast<std::uint32_t>((k * b + j0 + jl) % pb));
                        x.to = L2s(t, b_slot(st, jl));
                        x.reads = static_cast<std::uint32_t>(sa);
                        x.channel = fb;
                        act(mover(Role::FeedB, t), x);
                    }
                    for (Dim il = 0; il < sa; ++il)
                        for (Dim jl = 0; jl < sb; ++jl) {
                            const Dim n = static_cast<Dim>(bi) * sa * sb + il * sb + jl;   // the chain's place in the order
                            MeshAction x;
                            x.kind = MeshAction::Kind::Call;
                            x.op = "gemm";
                            x.args = {L2s(t, a_slot(i0 / sa, st, k, il)), L2s(t, b_slot(st, jl))};
                            x.to = L2s(t, acc_slot(static_cast<Dim>(bi), il, jl));
                            if (k == 0) {
                                if (any_init) {   // the chain opens from its init, in the slot it was fed to
                                    x.args.push_back(L2s(t, L2I + init_slot[n]));
                                    x.init = true;
                                }
                                if (!on_drain && !stages.empty()) {   // the Combiner's epilogue, its vectors last
                                    for (const SlotRef& e : vec_slots(n)) x.args.push_back(e);
                                    x.epilogue = stages;
                                }
                                x.tile = TileCoord{"C", r * a + i0 + il, c * b + j0 + jl};
                                x.merges = Kt - 1;
                                x.reads = 1;
                                x.channel = cc;
                            } else {
                                x.accumulate = true;
                            }
                            act(ProcessId{Role::Compute, t, 0, 0}, x);
                        }
                }
            }
            for (Dim q = 0; q < chains.size(); ++q) {
                const auto [ii, jj] = chains[q];
                MeshAction x;
                x.kind = MeshAction::Kind::Drain;
                x.tile = TileCoord{"C", r * a + ii, c * b + jj};
                x.from = L2s(t, acc_slot(q / (sa * sb), ii % sa, jj % sb));
                x.to = L3s(t, C0 + static_cast<std::uint32_t>(q % pc));
                x.reads = 1;
                x.channel = dc;
                if (on_drain && !stages.empty()) {   // the BlockMover's epilogue on its write to L3
                    x.args = vec_slots(q);
                    x.epilogue = stages;
                }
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
            // Every node drains its chains in the one order, so what arrives from below comes in it too.
            for (Dim q = 0; q < chains.size(); ++q)
                push(TileCoord{"C", r * a + chains[q].first, c * b + chains[q].second}, L3s(t, C0 + static_cast<std::uint32_t>(q % pc)));
            std::uint32_t got = 0;                            // what arrived from below, in its order
            for (Dim below = r + 1; below < R; ++below)
                for (Dim q = 0; q < chains.size(); ++q)
                    push(TileCoord{"C", below * a + chains[q].first, c * b + chains[q].second}, L3s(t, T0 + got++ % pt));
            if (r == 0)
                for (Dim below = 0; below < R; ++below)
                    for (Dim q = 0; q < chains.size(); ++q) {
                        MeshAction x;
                        x.kind = MeshAction::Kind::Store;
                        x.tile = TileCoord{"C", below * a + chains[q].first, c * b + chains[q].second};
                        x.channel = ch;
                        act(engine_of.at(t), x);
                    }
        }
    return p;
}

} // namespace sw::kpu::program::csp::gen
