#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed.hpp
// The CSP program BOUND TO A MESH: a distributed program for the DMM mesh (#605;
// docs/plans/distributed-csp-programs.md §3.2).
//
// The flat format (csp 1.x, retired in the one-format migration's M6) addressed one flat L3 and one fat fabric: one process of each kind,
// one global order. Level 2 addresses the machine as it is: a mesh of nodes, each an L3 tile with
// its own compute tile (platform/mesh_layout.hpp). Every process has a place and a role, and runs
// its own list of actions. There is no global order: processes meet only through the slots they
// fill and the credits those slots return.
//
// ---------------------------------------------------------------------------
// PROCESSES
// ---------------------------------------------------------------------------
//   dma[m, e]     DMA engine e of memory controller m: Loads from DRAM, Stores to DRAM
//   bm.N[t] ...   node t's send movers, bm.N bm.E bm.S bm.W: Pushes to a neighbour, or out of the
//                 edge port to a DMA engine
//   bm.a[t] bm.b[t] bm.x[t]   node t's feed movers: Feeds, L3 -> its compute tile's L2
//   bm.c[t]       node t's drain mover: Drains, its compute tile's L2 -> L3
//   cf[t]         node t's compute tile: Calls, on L2 slots (and the identity `pass`, on L1 lanes)
//   str[t]        node t's Streamer, when a program states its reads (#962): Streams, L2 -> an L1 lane
//   cmb[t]        node t's Combiner, when a program states its writes (#962): Collects, an L1 receiver -> L2
//
// A call with L2 operands keeps its IMPLICIT Streamer and Combiner (the user's decision 4, #962): its operands are its
// Streamer's reads and its result its Combiner's write, as before. A program names `str` and `cmb` only where it means
// to state those moves (docs/plans/streamer-combiner-instructions.md).
//
// ---------------------------------------------------------------------------
// CHANNELS: one sender, one receiving slot pool
// ---------------------------------------------------------------------------
// A channel is one packet flow. Exactly one process sends on it, and it owns its slots: the slots
// of the receiving pool (l3[t] or l2[t]) that it lists. A slot belongs to one channel, so its
// credit always goes back to the same sender. A channel into a DMA engine (a Store's path out of
// an edge port) has no slots, only `credits`: the engine's store buffer.
//
// ---------------------------------------------------------------------------
// ACTIONS, and the residencies they open
// ---------------------------------------------------------------------------
//   load T to l3[t]:s reads n via ch            DMA: DRAM's tile T into slot s
//   push T from l3[t]:s to l3[u]:s2 reads n via ch    send mover: one hop, into a neighbour's slot
//   push T from l3[t]:s to dma[m, e] via ch     send mover: out of the edge port, to a Store
//   feed T from l3[t]:s to l2[t]:s2 reads n via ch    feed mover
//   drain T from l2[t]:s to l3[t]:s2 reads n via ch   drain mover
//   store T via ch                              DMA: the pushed tile T to DRAM
//   call op(l2[t]:a, l2[t]:b) to T at l2[t]:s [merges k] reads n via ch   compute: opens a result
//   call op(l2[t]:a, l2[t]:b) acc l2[t]:s       compute: merges into a live result
//   call op(X[i,j] at l2[t]:a, ...) ...         compute: an operand may name the tile its slot must hold, a read by
//                                               name, as a feed's is (D4 then lets other processes read the slot)
//   feed T from l3[t]:a to l2[t]:b permute P[k] from l3[t]:p as T2 reads n via ch
//                                               feed: T's rows in pivot P[k]'s order, written as T2 (step 4)
//   call op(...) to T at l2[t]:s reads n, T2 at l2[t]:s2 reads n2 via ch
//                                               compute: two results through one channel (getrf: the
//                                               factors and the pivot; docs/plans/lu-at-lca.md, step 3)
//
// A DECLARATION, after the channels and before the processes (#1057, docs/plans/csp-preload.md):
//   preload T to l3[t]:s reads n                the harness: input tile T in slot s at time 0, as if loaded before
//                                               the run (MeshPreload); no channel, no process, no credit
//
// THE L1 STATIONS (#962): a node's compute tile has an A lane per array row, l1[t].a:m, a B lane per column,
// l1[t].b:m, each holding one vector (cycle/compute/l1_lanes.hpp), and a receiving stream buffer on each edge the
// array drives: l1[t].north (an output-stationary gemm's results), l1[t].east (an A lane's vector, passed through),
// l1[t].south (a B lane's). A station has one writer, so its credit is its own and it names no channel: a lane is
// written only by str[t], a receiver only by cf[t].
//   stream T row r from l2[t]:s to l1[t].a:m reads n      Streamer: T's row r (or `col c`), one L2 row, into a lane
//   call pass(l1[t].a:m, ...) to T at l1[t].east reads n  compute: the identity; lane i's vector is T's row i
//   call gemm(l2[t]:a, l2[t]:b) to T at l1[t].north reads n   compute: the result into the north receiver
//   collect T from l1[t].north to l2[t]:s reads n via ch [then stages]   Combiner: the receiver's tile into L2
// A lane's residency serves one read (its pass) or none (reads 0: held to the end, for the harness's backdoor read,
// #284): a lane streams its vector once. A stream is one read of its L2 residency.
//
// Every write that fills a slot OPENS A RESIDENCY: it waits for its channel's credit for that
// slot, spends it, and states how many reads the residency serves (`reads n`). A read is a push,
// feed, drain or call that takes the slot as its source. When the n-th read is done the slot is
// freed and its credit returns to the channel's sender. `reads 0` holds the tile to the end of the
// program. So a residency's release is its last read, as a flat-machine program records consumers per residency:
// the program states its reuse (reuse-is-deliberate), and no Release action is needed.
// An accumulating call (`acc`) writes into a residency its own channel opened, and neither spends
// a credit nor counts as a read. A result that accumulates says how many merges it expects
// (`merges k`, 0 when absent): no read of it may run until all k have landed, as the Combiner
// signals a tile ready only after its last merge. Without it a drain could read a partial.
//
// WHAT IS CHECKED HERE: structure (validate_structure): every name resolves, every action runs in
// a process of its role, on its own node, through its own channel, into one of that channel's
// slots, and every tile is an operand's. The machine's rules -- eight movers, one hop, credits,
// placement, liveness, values (D1-D6) -- are the distributed checker's (#607) and L-B's (#606).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/tile_program.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace sw::kpu::program::csp {

// The roles a process plays. The movers' order is the naming map's bm[k] (platform/mesh_layout.hpp).
// Streamer and Combiner (#962) are not movers: they move between L2 and L1, inside the compute tile.
enum class Role : std::uint8_t { SendN, SendE, SendS, SendW, FeedA, FeedB, FeedX, Drain, Dma, Compute, Streamer, Combiner };

inline const char* role_name(Role r) {
    switch (r) {
        case Role::SendN:   return "bm.N";
        case Role::SendE:   return "bm.E";
        case Role::SendS:   return "bm.S";
        case Role::SendW:   return "bm.W";
        case Role::FeedA:   return "bm.a";
        case Role::FeedB:   return "bm.b";
        case Role::FeedX:   return "bm.x";
        case Role::Drain:   return "bm.c";
        case Role::Dma:     return "dma";
        case Role::Compute: return "cf";
        case Role::Streamer: return "str";
        case Role::Combiner: return "cmb";
    }
    return "?";
}

inline std::optional<Role> role_from(const std::string& s) {
    for (Role r : {Role::SendN, Role::SendE, Role::SendS, Role::SendW, Role::FeedA, Role::FeedB, Role::FeedX,
                   Role::Drain, Role::Dma, Role::Compute, Role::Streamer, Role::Combiner})
        if (s == role_name(r)) return r;
    return std::nullopt;
}

inline bool is_send(Role r) { return r == Role::SendN || r == Role::SendE || r == Role::SendS || r == Role::SendW; }
inline bool is_feed(Role r) { return r == Role::FeedA || r == Role::FeedB || r == Role::FeedX; }

// Where a process is: a node of the mesh, or a memory controller's DMA engine.
struct ProcessId {
    Role role = Role::Dma;
    Dim node = 0;                       // a mover's or compute tile's node
    Dim mc = 0, engine = 0;             // a DMA engine's controller and index

    std::string to_string() const {
        if (role == Role::Dma) return "dma[" + std::to_string(mc) + ", " + std::to_string(engine) + "]";
        return std::string(role_name(role)) + "[" + std::to_string(node) + "]";
    }
    bool operator==(const ProcessId& o) const {
        return role == o.role && (role == Role::Dma ? mc == o.mc && engine == o.engine : node == o.node);
    }
    bool operator<(const ProcessId& o) const { return to_string() < o.to_string(); }
};

// One slot of a node's L3 tile or of its compute tile's L2, or one of its compute tile's L1 stations (#962): an A or
// B lane (`slot` its index) or a receiving stream buffer on an edge of the array (`slot` 0).
struct SlotRef {
    enum class Pool : std::uint8_t { L3, L2, L1 } pool = Pool::L3;
    Dim node = 0;
    std::uint32_t slot = 0;
    // Last, so that {pool, node, slot} still names an L3 or L2 slot.
    enum class Station : std::uint8_t { None, A, B, North, East, South } station = Station::None;   // L1 only

    bool is_lane() const { return pool == Pool::L1 && (station == Station::A || station == Station::B); }
    bool is_receiver() const {
        return pool == Pool::L1 && (station == Station::North || station == Station::East || station == Station::South);
    }
    static const char* station_name(Station s) {
        switch (s) {
            case Station::None:  return "";
            case Station::A:     return "a";
            case Station::B:     return "b";
            case Station::North: return "north";
            case Station::East:  return "east";
            case Station::South: return "south";
        }
        return "?";
    }
    static const char* pool_name(Pool p) {
        switch (p) {
            case Pool::L3: return "l3";
            case Pool::L2: return "l2";
            case Pool::L1: return "l1";
        }
        return "?";
    }
    std::string to_string() const {
        const std::string at = std::string(pool_name(pool)) + "[" + std::to_string(node) + "]";
        if (pool != Pool::L1) return at + ":" + std::to_string(slot);
        if (is_lane()) return at + "." + station_name(station) + ":" + std::to_string(slot);
        return at + "." + station_name(station);
    }
    bool operator==(const SlotRef& o) const {
        return pool == o.pool && station == o.station && node == o.node && slot == o.slot;
    }
    bool operator<(const SlotRef& o) const {
        return pool != o.pool ? pool < o.pool : node != o.node ? node < o.node : station != o.station ? station < o.station
                                                                                                       : slot < o.slot;
    }
};

// One packet flow: one sending process, one receiving pool.
struct MeshChannel {
    std::string name;
    ProcessId from;
    enum class To : std::uint8_t { L3, L2, Dma } to = To::L3;
    Dim node = 0;                       // To::L3 / To::L2: the receiving node
    Dim mc = 0, engine = 0;             // To::Dma: the receiving engine
    std::vector<std::uint32_t> slots;   // To::L3 / To::L2: the slots it owns, one credit each
    std::uint32_t credits = 0;          // To::Dma: the store buffer's credits

    std::uint32_t credit_count() const { return to == To::Dma ? credits : static_cast<std::uint32_t>(slots.size()); }
    std::string destination() const {
        if (to == To::Dma) return "dma[" + std::to_string(mc) + ", " + std::to_string(engine) + "]";
        return std::string(to == To::L3 ? "l3" : "l2") + "[" + std::to_string(node) + "]";
    }
};

inline constexpr std::size_t kNoChannel = std::numeric_limits<std::size_t>::max();

// An epilogue stage (#759; the flat form's `via add(b) @ combiner, relu @ combiner`): the vector work applied to
// a result where its action writes it. `op` is add (a bias row, broadcast down the rows), relu, gelu, silu or
// atan, mxint8 or mxfp8 (a block format), or scale: requantization by `m` and `shift`, or per channel by two
// int32 vector operands. Its operands are the action's last operands (MeshAction::args), in its stages' order.
struct EpilogueStage {
    std::string op;
    std::uint32_t operands = 0;         // how many of the action's operands it reads: add 1, scale per channel 2
    std::int64_t m = 1;                 // scale: the multiplier
    int shift = 0;                      // scale: the right shift
};

struct MeshAction {
    enum class Kind : std::uint8_t { Load, Push, Feed, Drain, Store, Call, Stream, Collect } kind = Kind::Load;
    TileCoord tile;                     // what moves; a Call: the result's tile (empty when it accumulates)
    std::optional<SlotRef> from;        // Push, Feed, Drain: the source slot
    std::optional<SlotRef> to;          // the slot it fills; a Call: its result slot; empty: a Push to a DMA engine, a Store
    std::size_t channel = kNoChannel;   // the channel it sends on, or a Store's receives from
    std::uint32_t reads = 0;            // a residency it opens: the reads it serves (0: held to the end)
    std::string op;                     // a Call: its tile function (gemm, ...)
    std::vector<SlotRef> args;          // a Call: its operand slots
    // A Call: the tile each operand names, beside args (empty, or one per operand; nullopt: by its slot alone).
    std::vector<std::optional<TileCoord>> arg_tiles;
    const TileCoord* arg_tile(std::size_t i) const {
        return i < arg_tiles.size() && arg_tiles[i] ? &*arg_tiles[i] : nullptr;
    }
    bool accumulate = false;            // a Call: merge into the live result at `to`
    // A gemm that opens its result from an INIT (#759; the flat form's `acc C init D`): its last operand, written
    // `call gemm(a, b) init d`, is where its accumulators start, a tile shaped as the result (a bias tile, or C's
    // own loaded value to accumulate onto) or a vector as wide as it (a bias row, broadcast down its rows), in
    // the result's number system. Each product is then fused onto it, as the flat machine's AccInit and gemm.
    bool init = false;
    // Its epilogue (#759), in order: on a gemm, applied by the Combiner once the result is whole (its last merge
    // landed); on a drain, by the BlockMover as it writes the tile to L3. Written `... then add(b[0] at l2[0]:4), relu`.
    std::vector<EpilogueStage> epilogue{};
    std::uint32_t epilogue_operands() const {
        std::uint32_t n = 0;
        for (const EpilogueStage& s : epilogue) n += s.operands;
        return n;
    }
    std::uint32_t merges = 0;           // a Call that opens a result: the accumulating calls it waits for
    // A Call's second result (getrf's pivot: docs/plans/lu-at-lca.md, step 3): its tile, its slot and the reads
    // it serves, through the same channel as the first. Absent: one result.
    std::optional<TileCoord> tile2;
    std::optional<SlotRef> to2;
    std::uint32_t reads2 = 0;
    // A permuted feed (docs/plans/lu-at-lca.md, step 4; laswp on the BlockMover's write into L2): it reads pivot
    // tile `permute` from its own node's L3 slot `permute_from`, writes `tile`'s rows in the pivot's order, and
    // names the result `as`, since its values are new. Absent: a plain feed.
    std::optional<TileCoord> permute;
    std::optional<SlotRef> permute_from;
    std::optional<TileCoord> as;
    // The tile it leaves at `to`: a permuted feed's `as`, otherwise its own.
    const TileCoord& written() const { return as ? *as : tile; }
    // P4's run-time indices (#616), which stay at the DMA: a Load that gathers fills its tile's row k
    // from row index[r + k] of operand `rows`, where r is the tile's first row; a Store that scatters
    // writes its tile's row k to that row of `rows`. The mesh sees only the tile, a static pattern.
    std::string rows;                   // the operand gathered from or scattered to; empty: neither
    std::string index;                  // the index vector, one int32 per row of the tile's operand
    // A Stream (#962): the vector of `tile` it moves, one L2 row into one lane: the tile's row `index`, or (`column`)
    // its column `index`, as the residency's BlockMover laid it out (bm.a, bm.x and results by rows, bm.b by columns).
    struct Vector {
        bool column = false;
        std::uint32_t index = 0;
    };
    std::optional<Vector> vector{};
    int line = 0;                       // where it was written, for messages; 0 when generated

    // Does it open a residency (wait for a credit and spend it)?
    bool opens() const { return to.has_value() && !(kind == Kind::Call && accumulate); }
};

// A process body as written (csp 2, docs/plans/parametric-domain-flow-program.md §3.8, A1): its statements, each
// an action or a loop `for v in lo..hi { ... }` over a numeric range, whose actions' integers are expressions of
// the loop variables and constants. The reader expands it into the process's actions, the sequence every level
// executes; the printer writes it back. Empty: the process is written flat, one action a statement.
struct BodyStmt {
    bool loop = false;
    std::string var, lo, hi;            // a loop: its variable and bounds (expressions, as written); hi excluded
    std::string text;                   // an action: its text, without the ';'
    int line = 0;
    std::vector<BodyStmt> body;         // a loop's statements
};

struct MeshProcess {
    ProcessId id;
    std::vector<std::size_t> actions;   // indices into DistributedProgram::actions, in its own order
    std::vector<BodyStmt> body{};       // its compact body, when written with loops (above); else empty
    std::string expanded{};             // what the body expanded to as read (its actions, flat, and the names it may
                                        // use): the printer writes the body only while these are unchanged
};

// An operand, as a flat-machine program declares it: its shape, its tiling and its number system.
struct MeshOperand {
    std::string name;
    bool is_vector = false;
    Dim rows = 0, cols = 0, tile_rows = 0, tile_cols = 0;
    std::string type = "fp32";
    std::string io;                     // in | out | inout | temp: an intermediate (#614) that lives only
                                        // in the nodes, never loaded from DRAM or stored to it
    // The number system it is computed in, when not `type` (#759; the flat form's `out acc int32`): a gemm's
    // result accumulates in `acc` until an epilogue's `scale` requantizes it into `type`. Empty: `type`.
    std::string acc{};

    // A ceiling without the addition, which could wrap for a size near the 32-bit maximum.
    static Dim ceil_div(Dim n, Dim d) { return d ? n / d + (n % d != 0) : 0; }
    Dim tile_grid_rows() const { return ceil_div(rows, tile_rows); }
    Dim tile_grid_cols() const { return is_vector ? 1 : ceil_div(cols, tile_cols); }
};

// A tile in an L3 slot before the run starts, as if its Load had finished at time 0 (#1057,
// docs/plans/csp-preload.md). Harness-only and unphysical: no DRAM read, no channel, no process, no
// credit. Every level seeds it at reset, before the program's first action:
//   preload A[0,0] to l3[1]:0 reads 1;
// Its residency serves `reads` reads (0: held to the end) like a Load's. Its last read frees the slot
// and credits no producer, so nothing may write the slot again: validate_structure refuses a slot
// that a channel owns (P3), and every L3 write goes through a channel that owns its slot, so no
// action can write a preloaded slot (P4).
struct MeshPreload {
    TileCoord tile;                     // an `in` or `inout` operand's tile
    SlotRef to;                         // an L3 slot
    std::uint32_t reads = 1;            // 0: held to the end
    int line = 0;                       // the source line, 0 when built in code
};

struct DistributedProgram {
    std::string name;
    Dim rows = 0, cols = 0;             // the mesh it is written for
    std::vector<MeshOperand> operands;
    std::vector<MeshChannel> channels;
    std::vector<MeshPreload> preloads;  // the tiles in L3 at time 0 (#1057), each seeded by every level
    std::vector<MeshProcess> processes;
    std::vector<MeshAction> actions;

    Dim node_count() const { return rows * cols; }
    std::size_t channel_index(const std::string& n) const {
        for (std::size_t i = 0; i < channels.size(); ++i)
            if (channels[i].name == n) return i;
        return kNoChannel;
    }
    const MeshOperand* operand(const std::string& n) const {
        for (const MeshOperand& o : operands)
            if (o.name == n) return &o;
        return nullptr;
    }
};

// ---------------------------------------------------------------------------
// Structure (not the machine's rules: those are #607's)
// ---------------------------------------------------------------------------
// Empty when every name resolves and every action fits its process, channel and slots; otherwise
// the first problem, naming the action (and its line, when it was written).
inline std::string validate_structure(const DistributedProgram& p) {
    const auto node_ok = [&](Dim t) { return t < p.node_count(); };
    if (p.rows == 0 || p.cols == 0) return "the mesh has no nodes";
    std::set<std::string> names;
    for (const MeshOperand& o : p.operands) {
        if (!names.insert(o.name).second) return "operand " + o.name + " is declared twice";
        if (o.rows == 0 || o.tile_rows == 0 || (!o.is_vector && (o.cols == 0 || o.tile_cols == 0)))
            return "operand " + o.name + " has an empty shape or tile";
        if (o.io != "in" && o.io != "out" && o.io != "inout" && o.io != "temp")
            return "operand " + o.name + " is '" + o.io + "', not in, out, inout or temp";
    }
    std::set<std::string> chans;
    std::map<SlotRef, std::string> owner;
    for (const MeshChannel& c : p.channels) {
        const std::string w = "channel " + c.name;
        if (!chans.insert(c.name).second) return w + " is declared twice";
        if (c.from.role != Role::Dma && !node_ok(c.from.node)) return w + ": its sender " + c.from.to_string() + " is off the mesh";
        if (c.to == MeshChannel::To::Dma) {
            if (c.credits == 0) return w + ": a channel into a DMA engine needs credits, its store buffer";
            if (!c.slots.empty()) return w + ": a channel into a DMA engine has no slots";
            continue;
        }
        if (!node_ok(c.node)) return w + ": " + c.destination() + " is off the mesh";
        if (c.slots.empty()) return w + " owns no slots, so it can never send";
        for (std::uint32_t s : c.slots) {
            const SlotRef r{c.to == MeshChannel::To::L3 ? SlotRef::Pool::L3 : SlotRef::Pool::L2, c.node, s};
            const auto [it, fresh] = owner.emplace(r, c.name);
            if (!fresh) return w + ": slot " + r.to_string() + " belongs to channel " + it->second + " already";
        }
    }
    // The preloads (#1057): P1 an input's tile, P2 an L3 slot on the mesh, P3 a slot no channel owns and
    // no other preload names. P4, no action writes a preloaded slot, follows from P3: every L3 write
    // goes through a channel that owns its slot (below).
    std::set<SlotRef> preloaded;
    for (const MeshPreload& pl : p.preloads) {
        const std::string w = "preload " + pl.tile.to_string() + (pl.line ? ", line " + std::to_string(pl.line) : std::string()) + ": ";
        const MeshOperand* o = p.operand(pl.tile.operand);
        if (!o) return w + pl.tile.operand + " is not a declared operand";
        if (o->io != "in" && o->io != "inout")
            return w + o->name + " is " + o->io + ", and only an input (in or inout) has values before the run";
        if (pl.tile.ti >= o->tile_grid_rows() || pl.tile.tj >= o->tile_grid_cols())
            return w + "the tile is outside " + o->name + "'s tiles";
        if (pl.to.pool != SlotRef::Pool::L3)
            return w + "a preload fills an L3 slot, not " + pl.to.to_string() + ": L2 and L1 are filled by the BlockMover and the Streamer";
        // An L3 slot names no L1 station: one that did would compare unequal to the channels' slot of the same number,
        // and slip past the owner and twice checks below (CodeRabbit, local review of #1057 step 1).
        if (pl.to.station != SlotRef::Station::None) return w + "an L3 slot names no L1 station";
        if (!node_ok(pl.to.node)) return w + pl.to.to_string() + " is off the mesh";
        if (const auto it = owner.find(pl.to); it != owner.end())
            return w + "slot " + pl.to.to_string() + " belongs to channel " + it->second +
                   ", whose sender holds its credit from the start: a preloaded slot belongs to no channel";
        if (!preloaded.insert(pl.to).second) return w + "slot " + pl.to.to_string() + " is preloaded twice";
    }
    // Every action has exactly one place, in one process: an index listed twice would run twice, and
    // one listed nowhere would never run, while each counts once in the program's action list.
    std::vector<std::size_t> placed(p.actions.size(), 0);
    for (const MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) {
            if (ai >= p.actions.size()) return "process " + pr.id.to_string() + " lists action " + std::to_string(ai) + ", which does not exist";
            if (++placed[ai] > 1) return "action " + std::to_string(ai) + " is listed twice; an action has one place, in one process";
        }
    for (std::size_t i = 0; i < placed.size(); ++i)
        if (!placed[i]) return "action " + std::to_string(i) + " is in no process, so it never runs";
    std::set<std::string> procs;
    for (const MeshProcess& pr : p.processes) {
        const std::string pw = "process " + pr.id.to_string();
        if (!procs.insert(pr.id.to_string()).second) return pw + " is declared twice";
        if (pr.id.role != Role::Dma && !node_ok(pr.id.node)) return pw + " is off the mesh";
        for (std::size_t ai : pr.actions) {
            const MeshAction& a = p.actions.at(ai);
            const std::string w = pw + (a.line ? ", line " + std::to_string(a.line) : std::string()) + ": ";
            const Role r = pr.id.role;
            // The role runs the action.
            const bool fits = (a.kind == MeshAction::Kind::Load && r == Role::Dma) ||
                              (a.kind == MeshAction::Kind::Store && r == Role::Dma) ||
                              (a.kind == MeshAction::Kind::Push && is_send(r)) ||
                              (a.kind == MeshAction::Kind::Feed && is_feed(r)) ||
                              (a.kind == MeshAction::Kind::Drain && r == Role::Drain) ||
                              (a.kind == MeshAction::Kind::Call && r == Role::Compute) ||
                              (a.kind == MeshAction::Kind::Stream && r == Role::Streamer) ||
                              (a.kind == MeshAction::Kind::Collect && r == Role::Combiner);
            static const char* kKind[] = {"load", "push", "feed", "drain", "store", "call", "stream", "collect"};
            const char* k = kKind[static_cast<int>(a.kind)];
            if (!fits) return w + "a " + k + " does not run in " + role_name(r);
            const bool shape = (a.kind == MeshAction::Kind::Load && !a.from && a.to) ||
                               (a.kind == MeshAction::Kind::Push && a.from) ||
                               ((a.kind == MeshAction::Kind::Feed || a.kind == MeshAction::Kind::Drain) && a.from && a.to) ||
                               (a.kind == MeshAction::Kind::Store && !a.from && !a.to) ||
                               (a.kind == MeshAction::Kind::Call && a.to && !a.from && !a.args.empty()) ||
                               (a.kind == MeshAction::Kind::Stream && a.from && a.to && a.vector) ||
                               (a.kind == MeshAction::Kind::Collect && a.from && a.to);
            if (!shape) return w + "a " + k + " is missing its source, its destination or its operands";
            if (a.vector && a.kind != MeshAction::Kind::Stream) return w + "only a stream names a tile's row or column";
            // A call into an L1 receiver (#962) is the array's part alone: the Combiner's part, its stages, is the
            // collect's that takes the result from the receiver.
            const bool into_l1 = a.to && a.to->pool == SlotRef::Pool::L1;
            if (a.kind == MeshAction::Kind::Call && into_l1 && !a.epilogue.empty())
                return w + "a call into " + a.to->to_string() + " has no epilogue: the Combiner's stages are the collect's " +
                       "that takes its result (collect ... then ...)";
            // A vector op merges in its result's number system; an `acc` result holds accumulator words until its
            // gemm's epilogue scales them, which no vector op's arithmetic is defined on (#759).
            if (a.kind == MeshAction::Kind::Call && a.op != "gemm" && a.op != "gemm_sub") {
                const MeshOperand* y = a.accumulate || !p.operand(a.tile.operand) ? nullptr : p.operand(a.tile.operand);
                if (y && !y->acc.empty())
                    return w + "a " + a.op + " into " + a.tile.to_string() + ", which accumulates in " + y->acc +
                           ": only a gemm accumulates in an `acc` number system, until its epilogue's scale";
            }
            // A gemm into an `acc` result requantizes it in its own epilogue (#759): then every read of the tile, by any
            // action, sees words of its declared number system, never the accumulator's.
            if ((a.kind == MeshAction::Kind::Call && (a.op == "gemm" || a.op == "gemm_sub") && !a.accumulate && !into_l1) ||
                a.kind == MeshAction::Kind::Collect) {   // a collect writes the result into L2, so it scales it (#962)
                const MeshOperand* y = p.operand(a.tile.operand);
                const bool scales = std::any_of(a.epilogue.begin(), a.epilogue.end(),
                                                [](const EpilogueStage& st) { return st.op == "scale"; });
                const bool acc_ok = !y || y->acc.empty() || scales;
                const bool order_first = std::any_of(a.epilogue.begin(), a.epilogue.end(),
                                                     [](const EpilogueStage& st) { return st.op != "add" && st.op != "scale"; });
                if (!acc_ok && !order_first)   // (an activation before any scale is named by the stage check below)
                    return w + "a " + (a.kind == MeshAction::Kind::Collect ? std::string("collect") : a.op) + " into " +
                           a.tile.to_string() + ", which accumulates in " + y->acc +
                           ": its epilogue must scale it into " + y->type + " (then scale(m, shift))";
            }
            const std::size_t ep = a.epilogue_operands();
            if (a.init && !(a.kind == MeshAction::Kind::Call && a.op == "gemm" && !a.accumulate && a.args.size() == 3 + ep))
                return w + "only a gemm that opens its result starts from an init (call gemm(a, b) init d)";
            if (!a.epilogue.empty()) {   // on the Combiner's write of a gemm's whole result, a collect's, or a drain (#759)
                const bool call = a.kind == MeshAction::Kind::Call && a.op == "gemm" && !a.accumulate;
                const bool collect = a.kind == MeshAction::Kind::Collect;
                if (!call && !collect && a.kind != MeshAction::Kind::Drain)
                    return w + "an epilogue goes on a gemm that opens its result, on a collect, or on a drain";
                if (ep > a.args.size() || (a.kind != MeshAction::Kind::Call && a.args.size() != ep))
                    return w + "an epilogue's operands are the action's last";
                for (const EpilogueStage& st : a.epilogue) {
                    const bool known = st.op == "add" || st.op == "scale" || st.op == "relu" || st.op == "gelu" ||
                                       st.op == "silu" || st.op == "atan" || st.op == "mxint8" || st.op == "mxfp8";
                    const std::uint32_t want = st.op == "add" ? 1 : st.op == "scale" ? st.operands : 0;
                    if (!known || st.operands != want || (st.op == "scale" && st.operands != 0 && st.operands != 2))
                        return w + "an epilogue stage '" + st.op + "' with " + std::to_string(st.operands) + " operand(s)";
                }
                for (std::size_t i = a.args.size() - ep; i < a.args.size(); ++i)
                    if (a.args[i].pool != SlotRef::Pool::L2 || a.args[i].node != pr.id.node)
                        return w + "an epilogue reads its operands from its own node's L2, not " + a.args[i].to_string();
                // The Combiner's order, the flat form's: a bias, a scale, an activation, a format, each once at most.
                // A stage then sees words of one number system: the accumulator's before the scale, the tile's after.
                int last = -1;
                for (const EpilogueStage& st : a.epilogue) {
                    const int rank = st.op == "add" ? 0 : st.op == "scale" ? 1 : st.op == "mxint8" || st.op == "mxfp8" ? 3 : 2;
                    if (rank <= last)
                        return w + "an epilogue's stages go in the Combiner's order, each once: add, scale, an activation, "
                                   "a format ('" + st.op + "' is out of place)";
                    last = rank;
                }
                // A bias adds in the result's real values (fp32) or to its accumulator (an `acc` result, before its
                // scale); a plain integer result has neither.
                const MeshOperand* y = p.operand(a.tile.operand);
                // An `acc` result holds its accumulator's words until a scale requantizes them: an activation or a
                // format before that (or without one) would read them as the tile's.
                bool scaled = false;
                for (const EpilogueStage& st : a.epilogue) {
                    if (st.op == "scale") scaled = true;
                    // (only on the gemm or its collect: a drain of its result sees the words its own scale already made)
                    if ((call || collect) && y && !y->acc.empty() && !scaled && st.op != "add" && st.op != "scale")
                        return w + "an epilogue's " + st.op + " on " + a.tile.to_string() + ", which accumulates in " + y->acc +
                               ": a scale must requantize it into " + y->type + " first";
                }
                for (const EpilogueStage& st : a.epilogue)
                    if (st.op == "add" && y && y->type != "fp32" && y->acc.empty())
                        return w + "an epilogue's add on " + a.tile.to_string() + ", " + y->type +
                               ": a bias adds to an fp32 result, or to an accumulator (declare it `acc`) before its scale";
            }
            if ((a.to2 || a.tile2) && !(a.kind == MeshAction::Kind::Call && !a.accumulate))
                return w + "only a call that writes a fresh result opens a second result";
            if (a.permute || a.permute_from || a.as) {   // a permuted feed: a pivot from its own L3, renamed
                if (a.kind != MeshAction::Kind::Feed || !a.permute || !a.permute_from || !a.as)
                    return w + "only a feed permutes, naming its pivot, the pivot's slot and the tile it writes";
                if (a.permute_from->pool != SlotRef::Pool::L3 || a.permute_from->node != pr.id.node)
                    return w + "a permuted feed reads its pivot from its own node's L3, not " + a.permute_from->to_string();
                if (*a.permute_from == *a.from) return w + "a permuted feed reads its tile and its pivot from one slot";
                for (const TileCoord* t : {&*a.permute, &*a.as}) {
                    const MeshOperand* o = p.operand(t->operand);
                    if (!o) return w + "tile " + t->to_string() + " is not a declared operand's";
                    if (t->ti >= o->tile_grid_rows() || t->tj >= o->tile_grid_cols())
                        return w + "tile " + t->to_string() + " is outside " + o->name + "'s tiles";
                }
            }
            // The tile is an operand's.
            if (!(a.kind == MeshAction::Kind::Call && a.accumulate)) {
                const MeshOperand* o = p.operand(a.tile.operand);
                if (!o) return w + "tile " + a.tile.to_string() + " is not a declared operand's";
                if (a.tile.ti >= o->tile_grid_rows() || a.tile.tj >= o->tile_grid_cols())
                    return w + "tile " + a.tile.to_string() + " is outside " + o->name + "'s tiles";
                if (!a.rows.empty()) {
                    const char* how = a.kind == MeshAction::Kind::Load ? "gather" : "scatter";
                    if (a.kind != MeshAction::Kind::Load && a.kind != MeshAction::Kind::Store)
                        return w + "only a load gathers and only a store scatters";
                    const MeshOperand* src = p.operand(a.rows);
                    const MeshOperand* ix = p.operand(a.index);
                    if (!src) return w + "a " + how + " of " + a.rows + ", which is not a declared operand";
                    if (!ix) return w + "a " + how + " by " + a.index + ", which is not a declared operand";
                    if (!ix->is_vector || ix->type != "int32" || ix->io != "in")
                        return w + "a " + how + "'s index " + ix->name + " is an int32 vector, in";
                    if (ix->rows != o->rows)
                        return w + "a " + how + "'s index has a row of " + a.rows + " for each of " + o->name + "'s " + std::to_string(o->rows) +
                               " rows, and " + ix->name + " has " + std::to_string(ix->rows);
                    if (src->is_vector || o->is_vector || src->cols != o->cols || src->tile_cols != o->tile_cols || src->type != o->type)
                        return w + "a " + how + " moves whole rows: " + src->name + " and " + o->name + " share their columns, column tiling and number system";
                    if (src->io == "temp") return w + "a " + how + " of " + src->name + ": it is temp, so it never leaves the nodes";
                } else if (o->io == "temp" && (a.kind == MeshAction::Kind::Load || a.kind == MeshAction::Kind::Store)) {
                    return w + "a " + k + " of " + a.tile.to_string() + ": " + o->name + " is temp, so it never leaves the nodes";
                }
            }
            // Sources and operands are on the process's own node, in the pool its role reads.
            const auto own = [&](const SlotRef& s, SlotRef::Pool pool) {
                return s.pool == pool && s.node == pr.id.node;
            };
            if (a.kind == MeshAction::Kind::Collect) {   // from a receiver of its own compute tile (#962)
                if (!a.from->is_receiver() || a.from->node != pr.id.node)
                    return w + "a collect reads one of its own compute tile's receivers (l1[" + std::to_string(pr.id.node) +
                           "].north, .east or .south), not " + a.from->to_string();
            } else if (a.from) {
                const SlotRef::Pool src = a.kind == MeshAction::Kind::Drain || a.kind == MeshAction::Kind::Stream
                                              ? SlotRef::Pool::L2 : SlotRef::Pool::L3;
                if (!own(*a.from, src))
                    return w + "a " + k + " reads " + a.from->to_string() + ", not its own node's " +
                           (src == SlotRef::Pool::L3 ? "L3" : "L2");
            }
            if (a.kind == MeshAction::Kind::Call && a.op == "pass") {   // the identity: lanes of one side (#962)
                std::set<SlotRef> seen;
                for (const SlotRef& s : a.args) {
                    if (!s.is_lane() || s.node != pr.id.node)
                        return w + "a pass reads its own compute tile's L1 lanes (l1[" + std::to_string(pr.id.node) +
                               "].a:m or .b:m), not " + s.to_string();
                    if (s.station != a.args.front().station)
                        return w + "a pass reads the lanes of one side, A or B, and " + a.args.front().to_string() + " and " +
                               s.to_string() + " are on two";
                    if (!seen.insert(s).second) return w + "a pass reads lane " + s.to_string() + " twice";
                }
            } else {
                for (const SlotRef& s : a.args) {
                    if (s.pool == SlotRef::Pool::L1)
                        return w + "only a pass reads L1 lanes (" + s.to_string() + "): a call's other operands are its own " +
                               "compute tile's L2 slots, read by its implicit Streamer";
                    if (!own(s, SlotRef::Pool::L2)) return w + "a call reads " + s.to_string() + ", not its own compute tile's L2";
                }
            }
            if (!a.arg_tiles.empty() && a.arg_tiles.size() != a.args.size())
                return w + "a call names a tile for each operand or for none of its list";
            for (std::size_t i = 0; i < a.args.size(); ++i)
                if (const TileCoord* t = a.arg_tile(i)) {
                    const MeshOperand* o = p.operand(t->operand);
                    if (!o) return w + "tile " + t->to_string() + " is not a declared operand's";
                    if (t->ti >= o->tile_grid_rows() || t->tj >= o->tile_grid_cols())
                        return w + "tile " + t->to_string() + " is outside " + o->name + "'s tiles";
                }
            // The accumulating call: into its own node's L2; no channel.
            if (a.merges && !(a.kind == MeshAction::Kind::Call && !a.accumulate))
                return w + "only a call that opens a result expects merges";
            if (a.kind == MeshAction::Kind::Call && a.accumulate) {
                if (a.op == "pass")   // the identity writes its lanes' vectors whole, into a receiver (#962)
                    return w + "a pass writes a fresh tile into the receiver on the edge its lanes leave by; it does not accumulate";
                if (!a.to || !own(*a.to, SlotRef::Pool::L2)) return w + "a call accumulates into its own compute tile's L2";
                if (a.channel != kNoChannel) return w + "an accumulating call spends no credit, so it names no channel";
                continue;
            }
            // An L1 station (#962): a lane, filled by a stream, or a receiver, filled by a call. Its one writer holds
            // its credit, so it names no channel.
            if (a.kind == MeshAction::Kind::Stream && !(a.to->is_lane() && a.to->node == pr.id.node))
                return w + "a stream fills one of its own compute tile's L1 lanes (l1[" + std::to_string(pr.id.node) +
                       "].a:m or .b:m), not " + a.to->to_string();
            if (a.kind == MeshAction::Kind::Call && a.op == "pass" && !into_l1)
                return w + "a pass writes its lanes' vectors into the receiver on the edge they leave by, not " + a.to->to_string();
            if (into_l1) {
                if (a.kind != MeshAction::Kind::Stream && a.kind != MeshAction::Kind::Call)
                    return w + "a " + k + " fills " + a.to->to_string() + ": only a stream fills an L1 lane and only a call " +
                           "a receiver";
                if (a.channel != kNoChannel)
                    return w + "it fills " + a.to->to_string() + ", an L1 station whose one writer holds its credit: it names " +
                           "no channel";
                if (a.reads > 1)
                    return w + "it fills " + a.to->to_string() + " for " + std::to_string(a.reads) + " reads: an L1 station " +
                           "streams its contents once, so its residency serves one read or none (reads 0, held to the end)";
                const MeshOperand* o = p.operand(a.tile.operand);   // (the tile itself was checked above)
                const Dim tr = std::min(o->tile_rows, o->rows - a.tile.ti * o->tile_rows);
                const Dim tc = o->is_vector ? 1 : std::min(o->tile_cols, o->cols - a.tile.tj * o->tile_cols);
                if (a.kind == MeshAction::Kind::Stream) {
                    const Dim n = a.vector->column ? tc : tr;
                    if (a.vector->index >= n)
                        return w + "a stream of " + a.tile.to_string() + "'s " + (a.vector->column ? "column " : "row ") +
                               std::to_string(a.vector->index) + ": the tile has " + std::to_string(n) +
                               (a.vector->column ? " column(s)" : " row(s)");
                    continue;
                }
                if (!a.to->is_receiver() || a.to->node != pr.id.node)
                    return w + "a call writes one of its own compute tile's receivers (l1[" + std::to_string(pr.id.node) +
                           "].north, .east or .south), not " + a.to->to_string();
                if (a.merges || a.to2 || a.init)
                    return w + "a call into " + a.to->to_string() + " writes one result, whole: no merges, no second result, " +
                           "no init";
                if (a.op == "pass") {
                    const SlotRef::Station edge = a.args.front().station == SlotRef::Station::A ? SlotRef::Station::East
                                                                                               : SlotRef::Station::South;
                    if (a.to->station != edge)
                        return w + "a pass of " + std::string(SlotRef::station_name(a.args.front().station)) +
                               " lanes leaves the array by its " + SlotRef::station_name(edge) + " edge, into l1[" +
                               std::to_string(pr.id.node) + "]." + SlotRef::station_name(edge) + ", not " + a.to->to_string();
                    if (tr != a.args.size())
                        return w + "a pass of " + std::to_string(a.args.size()) + " lane(s) writes a tile of as many rows, and " +
                               a.tile.to_string() + " has " + std::to_string(tr);
                } else if (a.op != "gemm" || a.to->station != SlotRef::Station::North) {
                    return w + "a " + a.op + " into " + a.to->to_string() + ": only a gemm writes a receiver, the north one " +
                           "(an output-stationary array's results), and only a pass the east or south one";
                }
                continue;
            }
            // Everything else names a channel this process sends on (a Store: one into its engine).
            if (a.channel >= p.channels.size()) return w + "its channel is not declared";
            const MeshChannel& c = p.channels[a.channel];
            if (a.kind == MeshAction::Kind::Store) {
                if (c.to != MeshChannel::To::Dma || c.mc != pr.id.mc || c.engine != pr.id.engine)
                    return w + "a store receives from a channel into its own engine, and " + c.name + " goes to " + c.destination();
                continue;
            }
            if (!(c.from == pr.id)) return w + "channel " + c.name + " is " + c.from.to_string() + "'s, not this process's";
            if (!a.to) {                                              // a push out to a DMA engine
                if (c.to != MeshChannel::To::Dma) return w + "channel " + c.name + " goes to " + c.destination() + ", not a DMA engine";
                continue;
            }
            // The kind fills its own pool: a load, push or drain an L3 slot; a feed or call an L2 slot.
            const SlotRef::Pool fills = a.kind == MeshAction::Kind::Feed || a.kind == MeshAction::Kind::Call ||
                                                a.kind == MeshAction::Kind::Collect
                                            ? SlotRef::Pool::L2 : SlotRef::Pool::L3;
            if (a.to->pool != fills)
                return w + "a " + std::string(k) + " fills an " + (fills == SlotRef::Pool::L3 ? "L3" : "L2") +
                       " slot, not " + a.to->to_string();
            const MeshChannel::To want = a.to->pool == SlotRef::Pool::L3 ? MeshChannel::To::L3 : MeshChannel::To::L2;
            if (c.to != want || c.node != a.to->node)
                return w + "it fills " + a.to->to_string() + " through channel " + c.name + ", which goes to " + c.destination();
            if (std::find(c.slots.begin(), c.slots.end(), a.to->slot) == c.slots.end())
                return w + "slot " + a.to->to_string() + " is not one of channel " + c.name + "'s";
            if ((a.kind == MeshAction::Kind::Feed || a.kind == MeshAction::Kind::Call || a.kind == MeshAction::Kind::Collect) &&
                a.to->node != pr.id.node)
                return w + "a " + std::string(k) + " fills its own compute tile's L2, not " + a.to->to_string();
            if (a.to2 || a.tile2) {   // a second result: a call's, an operand's tile, in its own L2, through the same channel
                if (!a.to2 || !a.tile2) return w + "a call's second result names its tile and its slot";
                const MeshOperand* o2 = p.operand(a.tile2->operand);
                if (!o2) return w + "tile " + a.tile2->to_string() + " is not a declared operand's";
                if (a.tile2->ti >= o2->tile_grid_rows() || a.tile2->tj >= o2->tile_grid_cols())
                    return w + "tile " + a.tile2->to_string() + " is outside " + o2->name + "'s tiles";
                if (!own(*a.to2, SlotRef::Pool::L2)) return w + "a call's second result fills its own compute tile's L2";
                if (std::find(c.slots.begin(), c.slots.end(), a.to2->slot) == c.slots.end())
                    return w + "slot " + a.to2->to_string() + " is not one of channel " + c.name + "'s";
                if (*a.to2 == *a.to) return w + "a call's two results fill one slot";
            }
            if (a.kind == MeshAction::Kind::Drain && a.to->node != pr.id.node)
                return w + "a drain fills its own node's L3, not " + a.to->to_string();
        }
    }
    return {};
}

} // namespace sw::kpu::program::csp
