#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_resource.hpp
// L-T2 on csp 2 (#283; docs/plans/lt2-resource-transactional.md): the resources a deployment names, each L-T1 leg
// decomposed into the transactions those resources perform (step 1, §3.1, §3.2), and DistributedResource, which
// times them on their resources and applies the values in that order (step 2, §3.3, §3.4; below).
//
// THE VOCABULARY is ADR 0002 §3.3's, closed: every resource reads and writes, except the compute tile, which only
// pushes. A transaction is made only through make_hop(), which refuses any other pairing, so no transaction can read
// the fabric.
//
// THE RESOURCES (§3.1), from a dmm_mesh's cluster and memory. Each has `ports`: how many transactions it serves at
// once.
//   memory[mc]          the DRAM behind controller mc        ports = memory.dram.channels
//   dma[mc, e]          a DMA engine                         ports = 1
//   l3[n].bank[b]       an L3 bank; a slot's bank is slot mod banks, as at L-CA (mesh_slots.hpp)
//                                                            ports = l3_tile.bank_ports
//   bm.<role>[n]        one named BlockMover                 ports = 1
//   noc[n->m]           the link from node n to its neighbour m   ports = 1
//   l2[n].bank[b]       an L2 bank, slot mod banks           ports = 1
//   str[n]              node n's Streamers                   ports = compute_tile.streamers.count
//   cf[n]               node n's compute tile                ports = 1
//   l1[n].a:m, .b:m     one L1 lane, an input stream buffer (#962), once a program states one
//                                                            ports = 1, a write only: the Streamer's
//   l1[n].north, .east, .south   one receiving stream buffer, an output one, once a program states one
//                                                            ports = 1, a read only: the Combiner's
//   cmb[n]              node n's Combiner, once a program states a collect     ports = 1
// AN L1 STREAM BUFFER IS ONE-WAY (the user's rule, 2026-12-22): each is tied to one one-directional link of the
// array's, so it is not double-ported. A lane takes the Streamer's writes and feeds the array; a receiver takes the
// array's results and gives them to the Combiner. The array's side of each (its reads of a lane, its writes into a
// receiver) is inside the compute tile's push, so the only transaction a lane serves is a write and the only one a
// receiver serves is a read; allowed() refuses any other, and one station's transactions never take another's port.
// The DRAM is modelled as its controller's channels, not its banks and pages: those, and the periphery ring a DMA
// flow crosses, are L-CA's, which calibrates L-T2.
//
// THE DECOMPOSITION (§3.2). A leg moves its tile in 64-byte blocks (the mesh's beat and the DRAM burst; the user's
// decision, 2026-12-13). Its PATH is the resources a block crosses, in order, one transaction each; every leg keeps
// every hop. What a verb means on each resource:
//   a memory, an L3 or L2 bank   read: a block leaves it;  write: a block lands in it
//   a mover (BlockMover, Streamer, NoC link)   write: it carries a block on;  read: it takes in a side operand
//   a DMA engine                 read: it takes a block from the mesh into its store buffer;  write: it sends one on
//   the compute tile             push, in (an operand) or out (a result), and its compute
//
//   load     memory read -> dma write -> l3 bank write
//   feed, drain, push to a slot
//            source bank read -> bm write [-> noc link write, to another node] -> destination bank write
//   push to a DMA engine   l3 bank read -> bm write -> dma read
//   store    dma write -> memory write
//   call     each operand it streams (as L-T1's): l2 bank read -> str write -> cf push
//            its compute: cf push, one transaction
//            its result, after its last merge (L-T1's drain-out): cf push -> str write -> l2 bank write
//   the L1 stations (#962), where a program states them:
//   stream   one vector: l2 bank read (one L2 row) -> str write -> lane write
//   pass     its compute: cf push, one transaction (the array reads its lanes and writes its receiver, in the push)
//   call into the north receiver: its streams and compute as any call's, and no drain-out
//   collect  receiver read -> cmb write -> l2 bank write; its stages' operands each an l2 bank read -> cmb read
// So a drain is a push out of the compute tile followed by writes, never a read of it (ADR 0002 §3.3).
// A leg's side operands are their own legs, each `side`: a drain's or push's epilogue operands and a permuted feed's
// pivot are a bank read -> the BlockMover's read; a call's operands it does not stream (an epilogue's, applied by the
// Combiner on the result path, and a laswp's pivot) are an L2 bank read -> the Streamer's read.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/tile_program.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp {

// A transaction's block: the mesh's beat (kMeshBeatBytes) and the DRAM burst.
inline constexpr std::uint32_t kLt2BlockBytes = 64;

enum class Verb : std::uint8_t { Read, Write, Push };
// The L1 stations and the Combiner (#962) are appended, so the existing kinds keep their order: an L1 lane (an input
// stream buffer), the Combiner, and an L1 receiver (an output one).
enum class ResourceKind : std::uint8_t {
    Memory, DmaEngine, L3Bank, BlockMover, NocLink, L2Bank, Streamer, Fabric, L1Lane, Combiner, L1Receiver
};

inline const char* name(Verb v) {
    switch (v) {
        case Verb::Read:  return "read";
        case Verb::Write: return "write";
        case Verb::Push:  return "push";
    }
    return "?";
}

// ADR 0002 §3.3: the compute tile pushes and does nothing else; every other resource reads and writes, but an L1
// stream buffer, which is one-way (above): a lane is only written (by the Streamer), a receiver only read (by the
// Combiner).
constexpr bool allowed(ResourceKind k, Verb v) {
    switch (k) {
        case ResourceKind::Fabric:     return v == Verb::Push;
        case ResourceKind::L1Lane:     return v == Verb::Write;
        case ResourceKind::L1Receiver: return v == Verb::Read;
        default:                       return v != Verb::Push;
    }
}

// An L1 station's index in its ResourceId: a lane's side and index (a B lane's at kL1LaneB and above), a receiver's
// edge. A lane's index must stay below kL1LaneB, or an A lane and a B lane would share a resource (add_lane refuses it).
inline constexpr std::uint32_t kL1LaneB = 1u << 31;

struct ResourceId {
    ResourceKind kind = ResourceKind::Memory;
    Dim node = 0;              // a node; a memory's or DMA engine's controller; a link's source
    std::uint32_t index = 0;   // a bank; a DMA engine; a BlockMover's role; a link's destination node; an L1 station

    std::string to_string() const {
        const std::string n = std::to_string(node), i = std::to_string(index);
        switch (kind) {
            case ResourceKind::Memory:     return "memory[" + n + "]";
            case ResourceKind::DmaEngine:  return "dma[" + n + ", " + i + "]";
            case ResourceKind::L3Bank:     return "l3[" + n + "].bank[" + i + "]";
            case ResourceKind::BlockMover: return std::string(role_name(static_cast<Role>(index))) + "[" + n + "]";
            case ResourceKind::NocLink:    return "noc[" + n + "->" + i + "]";
            case ResourceKind::L2Bank:     return "l2[" + n + "].bank[" + i + "]";
            case ResourceKind::Streamer:   return "str[" + n + "]";
            case ResourceKind::Fabric:     return "cf[" + n + "]";
            case ResourceKind::L1Lane:
                return "l1[" + n + "]." + (index >= kL1LaneB ? "b:" + std::to_string(index - kL1LaneB) : "a:" + i);
            case ResourceKind::Combiner:   return "cmb[" + n + "]";
            case ResourceKind::L1Receiver:
                return "l1[" + n + "]." + (index == 0 ? "north" : index == 1 ? "east" : index == 2 ? "south" : "?");
        }
        return "?";
    }
    bool operator==(const ResourceId& o) const { return kind == o.kind && node == o.node && index == o.index; }
    bool operator<(const ResourceId& o) const {
        return std::tie(kind, node, index) < std::tie(o.kind, o.node, o.index);
    }
};

// One step of a leg's path: a resource and what it does to each block.
struct Hop {
    ResourceId resource;
    Verb verb = Verb::Read;
    // An L2 bank's hop: the L2 rows the leg's tile takes, as L-CA lays it out (one vector a row, #909), which the
    // bank serves a row an L2 clock whatever the row's payload. 0: the hop is timed by its bytes.
    std::uint64_t rows = 0;
};

// The only way to make a hop: a pairing outside §3.3's vocabulary is a bug in the decomposition, refused here.
inline Hop make_hop(const ResourceId& r, Verb v) {
    if (!allowed(r.kind, v))
        throw std::logic_error("L-T2: " + r.to_string() + " cannot " + name(v) +
                               (r.kind == ResourceKind::Fabric     ? ": the compute tile only pushes (ADR 0002 §3.3)"
                                : r.kind == ResourceKind::L1Lane     ? ": an L1 lane is one-way, written by the Streamer only"
                                : r.kind == ResourceKind::L1Receiver ? ": an L1 receiver is one-way, read by the Combiner only"
                                                                     : ": only the compute tile pushes (ADR 0002 §3.3)"));
    return Hop{r, v};
}

using Lt2Leg = DistributedTransactional::Leg;

// One leg, decomposed: its tile's bytes cross `path` in `blocks` blocks, each block once per hop.
struct LegPath {
    std::size_t action = 0;
    Lt2Leg leg = Lt2Leg::Load;
    TileCoord tile;
    bool side = false;           // a side operand's read (an epilogue's operand, a pivot), not the leg's tile
    std::uint64_t bytes = 0;     // 0: a compute
    std::uint32_t blocks = 1;
    std::vector<Hop> path;
};

// One transaction: one block across one resource.
struct ResourceTxn {
    std::size_t action = 0;
    Lt2Leg leg = Lt2Leg::Load;
    ResourceId resource;
    Verb verb = Verb::Read;
    TileCoord tile;
    std::uint32_t hop = 0;       // its place on the leg's path
    std::uint32_t block = 0, blocks = 1;
    std::uint32_t bytes = 0;     // the block's bytes: kLt2BlockBytes, or the tile's remainder; 0 for a compute
    bool side = false;           // a side operand's read (LegPath::side)
};

// The transactions of one leg, block by block, each block hop by hop.
inline std::vector<ResourceTxn> expand(const LegPath& l) {
    std::vector<ResourceTxn> out;
    out.reserve(std::size_t(l.blocks) * l.path.size());
    for (std::uint32_t b = 0; b < l.blocks; ++b) {
        const std::uint64_t done = std::uint64_t(b) * kLt2BlockBytes;
        const auto bytes = static_cast<std::uint32_t>(l.bytes == 0 ? 0 : std::min<std::uint64_t>(kLt2BlockBytes, l.bytes - done));
        for (std::uint32_t h = 0; h < l.path.size(); ++h)
            out.push_back(ResourceTxn{l.action, l.leg, l.path[h].resource, l.path[h].verb, l.tile, h, b, l.blocks, bytes, l.side});
    }
    return out;
}

// The clocks a rate is converted with, in GHz: L-CA's defaults (DmmMachine's options), since the spec declares
// neither. L-T2 counts KPU cycles, as L-T1 does.
struct Lt2Clocks {
    double kpu_ghz = 1.0;   // the L3 tile, its movers and the fabric
    double l2_ghz = 0.25;   // the compute tile's L2 banks
};

// The resources of one dmm_mesh device (§3.1): how many transactions each serves at once, and its rate per port.
class Resources {
public:
    Resources(const platform::DeviceSpecification& d, Dim nodes, Lt2Clocks clk = {}) {
        if (d.topology != "dmm_mesh")
            throw std::invalid_argument("L-T2: a csp 2 program runs on a dmm_mesh; this device is '" + d.topology + "'");
        if (!d.memory.dram)
            throw std::invalid_argument("L-T2: the deployment declares no memory.dram, so its channels are unknown");
        const platform::DeviceSpecification::Cluster c = d.cluster.value_or(platform::DeviceSpecification::Cluster{});
        l3_banks_ = c.l3_tile.banks;
        l2_banks_ = c.compute_tile.l2.banks;
        if (l3_banks_ == 0 || l2_banks_ == 0 || c.l3_tile.bank_ports == 0 || c.compute_tile.streamers.count == 0 ||
            d.memory.dram->channels == 0)
            throw std::invalid_argument("L-T2: the deployment declares a resource with no banks, ports or channels");
        if (!(clk.kpu_ghz > 0.0) || !(clk.l2_ghz > 0.0)) throw std::invalid_argument("L-T2: a clock must be positive");
        const platform::DeviceSpecification::MeshNoc noc = d.mesh_noc.value_or(platform::DeviceSpecification::MeshNoc{});
        // Bytes a port moves in a KPU cycle: a DRAM channel's data rate across its width; an L3 bank a beat a cycle
        // (mesh_slots.hpp); an L2 bank a row a cycle of its own clock; the movers at their declared rates.
        const double dram = double(d.memory.dram->data_rate_mtps) * double(d.memory.dram->channel_width_bits) / 8.0 /
                            (1000.0 * clk.kpu_ghz);
        rate_[ResourceKind::Memory] = dram;
        rate_[ResourceKind::DmaEngine] = d.dma.bytes_per_cycle;
        rate_[ResourceKind::L3Bank] = kLt2BlockBytes;
        rate_[ResourceKind::BlockMover] = c.l3_tile.block_movers.bytes_per_cycle;
        rate_[ResourceKind::NocLink] = noc.link_bytes_per_cycle;
        rate_[ResourceKind::L2Bank] = double(c.compute_tile.l2.row_bytes) * clk.l2_ghz / clk.kpu_ghz;
        l2_row_bytes_ = c.compute_tile.l2.row_bytes;
        depth_rows_ = c.compute_tile.fabric.pe_rows;
        depth_cols_ = c.compute_tile.fabric.pe_cols;
        rate_[ResourceKind::Streamer] = c.compute_tile.streamers.bytes_per_cycle;
        // The L1 stations and the Combiner move a vector at the rate the Streamer carries it (the result path's rate,
        // which L-T1's drain-out and collect charge). Uncalibrated, as every L-T2 rate.
        rate_[ResourceKind::L1Lane] = c.compute_tile.streamers.bytes_per_cycle;
        rate_[ResourceKind::L1Receiver] = c.compute_tile.streamers.bytes_per_cycle;
        rate_[ResourceKind::Combiner] = c.compute_tile.streamers.bytes_per_cycle;
        for (const auto& [k, r] : rate_)
            if (!(r > 0.0) || !std::isfinite(r))
                throw std::invalid_argument("L-T2: the deployment gives " + ResourceId{k, 0, 0}.to_string() +
                                            " no positive rate");
        const Dim mcs = d.memory.controllers.value_or(1);
        const Dim engines = d.dma.engines / std::max<Dim>(1, mcs);
        for (Dim mc = 0; mc < mcs; ++mc) {
            add({ResourceKind::Memory, mc, 0}, d.memory.dram->channels);
            for (Dim e = 0; e < std::max<Dim>(1, engines); ++e) add({ResourceKind::DmaEngine, mc, static_cast<std::uint32_t>(e)}, 1);
        }
        for (Dim n = 0; n < nodes; ++n) {
            for (std::uint32_t b = 0; b < l3_banks_; ++b) add({ResourceKind::L3Bank, n, b}, c.l3_tile.bank_ports);
            for (std::uint32_t b = 0; b < l2_banks_; ++b) add({ResourceKind::L2Bank, n, b}, 1);
            for (Role r : {Role::SendN, Role::SendE, Role::SendS, Role::SendW, Role::FeedA, Role::FeedB, Role::FeedX, Role::Drain})
                add({ResourceKind::BlockMover, n, static_cast<std::uint32_t>(r)}, 1);
            add({ResourceKind::Streamer, n, 0}, c.compute_tile.streamers.count);
            add({ResourceKind::Fabric, n, 0}, 1);
        }
    }

    // A link between neighbours exists once a program hops over it.
    void add_link(Dim from, Dim to) { add({ResourceKind::NocLink, from, static_cast<std::uint32_t>(to)}, 1); }
    // A node's L1 stations and its Combiner, once a program states one (#962): a program without them has no row for
    // them, as a link no hop crosses has none. Each station has one port, and one direction (allowed()).
    ResourceId add_lane(const SlotRef& s) {
        if (!s.is_lane()) throw std::logic_error("L-T2: " + s.to_string() + " is not an L1 lane");
        if (s.slot >= kL1LaneB)   // its index would collide with the B lanes' (CodeRabbit on #975)
            throw std::logic_error("L-T2: " + s.to_string() + "'s index is past the lanes L-T2 can name (" +
                                   std::to_string(kL1LaneB) + ")");
        const ResourceId r{ResourceKind::L1Lane, s.node,
                           (s.station == SlotRef::Station::B ? kL1LaneB : 0u) + static_cast<std::uint32_t>(s.slot)};
        add(r, 1);
        return r;
    }
    ResourceId add_receiver(const SlotRef& s) {
        if (!s.is_receiver()) throw std::logic_error("L-T2: " + s.to_string() + " is not an L1 receiver");
        const std::uint32_t edge = s.station == SlotRef::Station::North ? 0u : s.station == SlotRef::Station::East ? 1u : 2u;
        const ResourceId r{ResourceKind::L1Receiver, s.node, edge};
        add(r, 1);
        return r;
    }
    ResourceId add_combiner(Dim n) { add({ResourceKind::Combiner, n, 0}, 1); return {ResourceKind::Combiner, n, 0}; }

    std::uint32_t ports(const ResourceId& r) const {
        const auto it = ports_.find(r);
        if (it == ports_.end()) throw std::logic_error("L-T2: the deployment has no " + r.to_string());
        return it->second;
    }
    bool has(const ResourceId& r) const { return ports_.count(r) != 0; }
    // Bytes a port moves in a KPU cycle. The compute tile has no rate: its compute is timed as L-T1 times it.
    double rate(ResourceKind k) const {
        const auto it = rate_.find(k);
        if (it == rate_.end()) throw std::logic_error("L-T2: " + ResourceId{k, 0, 0}.to_string() + " has no rate");
        return it->second;
    }
    const std::map<ResourceId, std::uint32_t>& all() const { return ports_; }

    std::uint64_t l2_row_bytes() const { return l2_row_bytes_; }
    // The L2 rows an r x c tile of `width`-byte elements takes, as L-CA lays it out (l2_program.hpp,
    // DistributedLayout): by rows, r lanes of c elements, or by columns (a gemm's B), c lanes of r, one lane a row.
    // A lane the array reads (`array_read`) and longer than its side (R by rows, C by columns) is cut into vectors of
    // that depth, one vector a row, the lanes' vectors tile-major. Any other lane stays whole in one row when its
    // bytes fit one (CodeRabbit on #940); one that does not (L-CA refuses that program) is cut by the row's elements.
    std::uint64_t l2_rows(Dim r, Dim c, std::uint64_t width, bool by_columns, bool array_read) const {
        const std::uint64_t lanes = by_columns ? c : r, n = by_columns ? r : c;
        if (!array_read) {
            if (width == 0 || n * width <= l2_row_bytes_) return lanes;
            const std::uint64_t per_row = std::max<std::uint64_t>(1, l2_row_bytes_ / width);
            return lanes * ((n - 1) / per_row + 1);
        }
        const std::uint64_t d = by_columns ? depth_cols_ : depth_rows_;
        const std::uint64_t vectors = d && n > d ? (n - 1) / d + 1 : 1;
        return vectors == 1 ? lanes : (vectors - 1) * d + lanes;
    }

    ResourceId bank(const SlotRef& s) const {
        return s.pool == SlotRef::Pool::L3 ? ResourceId{ResourceKind::L3Bank, s.node, s.slot % l3_banks_}
                                           : ResourceId{ResourceKind::L2Bank, s.node, s.slot % l2_banks_};
    }

private:
    std::map<ResourceId, std::uint32_t> ports_;
    std::map<ResourceKind, double> rate_;
    std::uint32_t l3_banks_ = 1, l2_banks_ = 1;
    std::uint64_t l2_row_bytes_ = 64, depth_rows_ = 16, depth_cols_ = 16;

    void add(const ResourceId& r, std::uint32_t ports) { ports_[r] = ports; }
};

// Every leg of `p`, in the order `executed` (L-B's run of it), decomposed into its path. Walks the actions as L-T1
// does, for what an action alone does not say: which tile a slot holds when a call streams it, and which call is a
// result's last merge (its drain-out). Adds to `res` the NoC links the program's hops use.
inline std::vector<LegPath> decompose(const DistributedProgram& p, const TileProgram& shapes,
                                      const std::vector<std::size_t>& executed, Resources& res) {
    std::map<std::size_t, ProcessId> owner;
    for (const MeshProcess& pr : p.processes)
        for (const std::size_t k : pr.actions) owner[k] = pr.id;
    std::map<SlotRef, TileCoord> held;              // what each slot holds, at this point in the order
    for (const MeshPreload& pl : p.preloads) held[pl.to] = pl.tile;   // from time 0, with no leg (#1057)
    std::map<SlotRef, std::uint32_t> merges_left;   // a result's accumulating calls still to come

    // Each element at its operand's width, padded to whole beats, as L-T1 and L-CA size it (#786, #415).
    const auto bytes_of = [&](const TileCoord& t) -> std::uint64_t { return tile_bytes(shapes.operand(t.operand), t); };
    // How L-CA lays out each feed's residency in L2 (run_distributed.hpp's classification), which its feed's write
    // and every read of the slot share: the feeds the array reads (a gemm's or a gemm_sub's A and B, whose lanes it
    // cuts into vectors of its side), and the feeds laid out by columns (a B; a gemm's bias-row init, its one column
    // one row; a transpose's operand). CodeRabbit on #940.
    std::set<std::size_t> array_fed, by_columns;
    {
        std::map<SlotRef, std::size_t> filled;   // an L2 slot, and the feed that last filled it
        const auto feed_of = [&](const SlotRef& s) -> std::optional<std::size_t> {
            const auto f = filled.find(s);
            return f == filled.end() ? std::nullopt : std::optional<std::size_t>(f->second);
        };
        for (const std::size_t i : executed) {
            const MeshAction& a = p.actions.at(i);
            if (a.kind == MeshAction::Kind::Feed && a.to && a.to->pool == SlotRef::Pool::L2) filled[*a.to] = i;
            if (a.kind != MeshAction::Kind::Call) continue;
            if (a.op == "gemm" || a.op == "gemm_sub") {
                const std::size_t first = a.op == "gemm_sub" ? 1 : 0;   // a gemm_sub's args: c, then A and B
                for (std::size_t k = 0; k < 2 && first + k < a.args.size(); ++k)
                    if (const auto f = feed_of(a.args[first + k])) {
                        array_fed.insert(*f);
                        if (k == 1) by_columns.insert(*f);
                    }
            }
            if (a.op == "gemm" && a.init && a.args.size() > 2)
                if (const auto f = feed_of(a.args[2]); f && p.operand(p.actions.at(*f).tile.operand)->is_vector)
                    by_columns.insert(*f);
            if (a.op == "transpose")
                for (const SlotRef& arg : a.args)
                    if (const auto f = feed_of(arg)) by_columns.insert(*f);
            if (!a.accumulate) {   // a result replaces what its slots held, after its operands are classified
                if (a.to) filled.erase(*a.to);
                if (a.to2) filled.erase(*a.to2);
            }
        }
    }
    std::map<SlotRef, std::size_t> fed_by;   // an L2 slot, and the feed that filled it, at this point in the order
    // A bank's hop. An L2 bank's carries the rows the tile takes there (Hop::rows); an L3 bank's is timed by bytes.
    // A bank's hop, laid out as the feed that filled the slot (or, for a feed's write, the feed itself) lays it.
    const auto bank_hop = [&](const SlotRef& s, Verb v, const TileCoord& t, std::optional<std::size_t> feed = std::nullopt) {
        Hop h = make_hop(res.bank(s), v);
        if (!feed)
            if (const auto f = fed_by.find(s); f != fed_by.end()) feed = f->second;
        const bool columns = feed && by_columns.count(*feed) != 0, array = feed && array_fed.count(*feed) != 0;
        if (s.pool == SlotRef::Pool::L2) {
            const TensorOperand& o = shapes.operand(t.operand);
            h.rows = res.l2_rows(o.row_end(t.ti) - o.row_begin(t.ti), o.col_end(t.tj) - o.col_begin(t.tj),
                                 element_width(o.type), columns, array);
        }
        return h;
    };
    const auto tile_at = [&](const SlotRef& s, std::size_t i) -> const TileCoord& {
        const auto it = held.find(s);
        if (it == held.end())
            throw std::logic_error("L-T2: action " + std::to_string(i) + " reads " + s.to_string() + ", which holds no tile");
        return it->second;
    };
    std::vector<LegPath> out;
    const auto leg = [&](std::size_t i, Lt2Leg l, const TileCoord& t, std::uint64_t bytes, std::vector<Hop> path,
                         bool side = false) {
        LegPath lp;
        lp.action = i;
        lp.leg = l;
        lp.tile = t;
        lp.side = side;
        lp.bytes = bytes;
        lp.blocks = bytes == 0 ? 1 : static_cast<std::uint32_t>((bytes + kLt2BlockBytes - 1) / kLt2BlockBytes);
        lp.path = std::move(path);
        for (const Hop& h : lp.path) (void)res.ports(h.resource);   // every resource is the deployment's
        out.push_back(std::move(lp));
    };

    for (const std::size_t i : executed) {
        const MeshAction& a = p.actions.at(i);
        const auto o = owner.find(i);
        if (o == owner.end()) throw std::logic_error("L-T2: action " + std::to_string(i) + " has no process");
        const ProcessId& pid = o->second;
        const ResourceId dma{ResourceKind::DmaEngine, pid.mc, static_cast<std::uint32_t>(pid.engine)};
        const ResourceId memory{ResourceKind::Memory, pid.mc, 0};
        const ResourceId mover{ResourceKind::BlockMover, pid.node, static_cast<std::uint32_t>(pid.role)};
        switch (a.kind) {
            case MeshAction::Kind::Stream: {   // #962: one vector, one L2 row, into an L1 lane
                const TileCoord& src = tile_at(*a.from, i);
                // The L2 rows its vector takes, laid out as a lane of the tile is: one row when its bytes fit one, and
                // more for a wide one (an fp32 row longer than a row's bytes; CodeRabbit, local review of 4b).
                const TensorOperand& so = shapes.operand(src.operand);
                const Dim elems = a.vector->column ? so.row_end(src.ti) - so.row_begin(src.ti)
                                                   : so.col_end(src.tj) - so.col_begin(src.tj);
                Hop row = make_hop(res.bank(*a.from), Verb::Read);
                row.rows = res.l2_rows(1, elems, element_width(so.type), false, false);
                leg(i, Lt2Leg::Lane, src, vector_bytes(shapes.operand(src.operand), src, a.vector->column),
                    {row, make_hop({ResourceKind::Streamer, pid.node, 0}, Verb::Write), make_hop(res.add_lane(*a.to), Verb::Write)});
                held[*a.to] = src;
                break;
            }
            case MeshAction::Kind::Collect: {   // #962: a receiver's result through the Combiner into L2
                const ResourceId cmb = res.add_combiner(pid.node);
                const TileCoord& y = tile_at(*a.from, i);
                leg(i, Lt2Leg::Collect, y, bytes_of(y),
                    {make_hop(res.add_receiver(*a.from), Verb::Read), make_hop(cmb, Verb::Write), bank_hop(*a.to, Verb::Write, y, i)});
                for (const SlotRef& s : a.args) {   // its stages' operands, read into the Combiner
                    const TileCoord& t = tile_at(s, i);
                    leg(i, Lt2Leg::Collect, t, bytes_of(t), {bank_hop(s, Verb::Read, t), make_hop(cmb, Verb::Read)}, true);
                }
                held[*a.to] = y;
                fed_by.erase(*a.to);   // a result: laid out by rows, a lane a row
                break;
            }
            case MeshAction::Kind::Load:
                leg(i, Lt2Leg::Load, a.tile, bytes_of(a.tile),
                    {make_hop(memory, Verb::Read), make_hop(dma, Verb::Write), bank_hop(*a.to, Verb::Write, a.tile)});
                held[*a.to] = a.tile;
                break;
            case MeshAction::Kind::Store:
                leg(i, Lt2Leg::Store, a.tile, bytes_of(a.tile), {make_hop(dma, Verb::Write), make_hop(memory, Verb::Write)});
                break;
            case MeshAction::Kind::Feed:
            case MeshAction::Kind::Drain:
            case MeshAction::Kind::Push: {
                const SlotRef& from = *a.from;
                const TileCoord& src = tile_at(from, i);
                std::vector<Hop> path{bank_hop(from, Verb::Read, src), make_hop(mover, Verb::Write)};
                Lt2Leg l = a.kind == MeshAction::Kind::Feed ? Lt2Leg::Feed
                         : a.kind == MeshAction::Kind::Drain ? Lt2Leg::Drain : Lt2Leg::Push;
                if (!a.to) {   // into a DMA engine's store buffer
                    const MeshChannel& ch = p.channels.at(a.channel);
                    path.push_back(make_hop({ResourceKind::DmaEngine, ch.mc, static_cast<std::uint32_t>(ch.engine)}, Verb::Read));
                } else {
                    if (a.to->node != from.node) {
                        res.add_link(from.node, a.to->node);
                        path.push_back(make_hop({ResourceKind::NocLink, from.node, static_cast<std::uint32_t>(a.to->node)}, Verb::Write));
                        if (a.kind == MeshAction::Kind::Push && a.to->pool == SlotRef::Pool::L3) l = Lt2Leg::Hop;
                    }
                    path.push_back(bank_hop(*a.to, Verb::Write, a.written(), i));
                }
                leg(i, l, a.tile, bytes_of(a.tile), std::move(path));
                // Its side operands: an epilogue's, a permuted feed's pivot. Each read into the mover.
                std::vector<SlotRef> sides(a.args.begin(), a.args.end());
                if (a.permute_from) sides.push_back(*a.permute_from);
                for (const SlotRef& s : sides) {
                    const TileCoord& t = tile_at(s, i);
                    leg(i, l, t, bytes_of(t), {bank_hop(s, Verb::Read, t), make_hop(mover, Verb::Read)}, true);
                }
                if (a.to) {
                    held[*a.to] = a.written();
                    if (a.kind == MeshAction::Kind::Feed && a.to->pool == SlotRef::Pool::L2) fed_by[*a.to] = i;
                    else fed_by.erase(*a.to);
                }
                break;
            }
            case MeshAction::Kind::Call: {
                const Dim n = pid.node;
                const ResourceId str{ResourceKind::Streamer, n, 0}, cf{ResourceKind::Fabric, n, 0};
                if (a.op == "pass") {   // #962: its lanes cross the array; the fabric's one push, for L-T1's duration
                    for (const SlotRef& s : a.args) (void)res.add_lane(s);   // the array reads them, in its push
                    (void)res.add_receiver(*a.to);                            // and writes this one
                    leg(i, Lt2Leg::Compute, a.tile, 0, {make_hop(cf, Verb::Push)});
                    held[*a.to] = a.tile;
                    break;
                }
                // The operands it streams, as L-T1's: a gemm's own two (and its init), a laswp's all but its pivot.
                const std::size_t own = a.op == "gemm" ? 2 + (a.init ? 1 : 0) : a.args.size();
                const std::size_t first = a.op == "laswp" ? 1 : 0;
                for (std::size_t k = first; k < own && k < a.args.size(); ++k) {
                    const TileCoord& t = tile_at(a.args[k], i);
                    leg(i, Lt2Leg::Stream, t, bytes_of(t),
                        {bank_hop(a.args[k], Verb::Read, t),
                         make_hop(str, Verb::Write), make_hop(cf, Verb::Push)});
                }
                // The operands it does not stream (an epilogue's, which the Combiner applies on the result path; a
                // laswp's pivot): each read from its L2 bank into the node's Streamer.
                for (std::size_t k = 0; k < a.args.size(); ++k) {
                    if (k >= first && k < own) continue;
                    const TileCoord& t = tile_at(a.args[k], i);
                    leg(i, Lt2Leg::Compute, t, bytes_of(t), {bank_hop(a.args[k], Verb::Read, t), make_hop(str, Verb::Read)},
                        true);
                }
                const TileCoord y = a.accumulate ? tile_at(*a.to, i) : a.tile;
                leg(i, Lt2Leg::Compute, y, 0, {make_hop(cf, Verb::Push)});
                std::uint32_t left = 0;
                if (a.accumulate) {
                    std::uint32_t& m = merges_left[*a.to];
                    if (m > 0) --m;
                    left = m;
                } else {
                    held[*a.to] = a.tile;
                    fed_by.erase(*a.to);   // a result: laid out by rows, a lane a row
                    merges_left[*a.to] = left = a.merges;
                    if (a.to2) {
                        held[*a.to2] = *a.tile2;
                        fed_by.erase(*a.to2);
                    }
                }
                if (a.to->pool == SlotRef::Pool::L1) (void)res.add_receiver(*a.to);   // the north receiver: no drain-out (#962)
                else if (left == 0)   // its result leaves the array into L2: pushed out, then written
                    leg(i, Lt2Leg::DrainOut, y, bytes_of(y),
                        {make_hop(cf, Verb::Push), make_hop(str, Verb::Write), bank_hop(*a.to, Verb::Write, y)});
                break;
            }
        }
    }
    return out;
}


// ---------------------------------------------------------------------------
// L-T2 (#283, step 2; the plan's §3.3, §3.4): L-T1's schedule, each leg timed on its resources.
// ---------------------------------------------------------------------------
// Every rule L-T1 applies stays: an action waits for its data, its slot's credit, its process (in order, one leg at
// a time) or Streamer lane, DRAM's order, and a store buffer's credit. What changes is how long a leg takes: L-T1
// charges its tile move's cost on one lane; L-T2 runs the leg's transactions (decompose(), above) on the resources
// they name, from the cycle L-T1's rules let the leg start:
//   - block b at hop h starts once block b has left hop h-1 and once block b-1 has started at hop h (a leg's blocks
//     go in order), on the port of its resource that frees first, and holds that port bytes / rate cycles (an L2
//     bank: its share of the tile's L2 rows, a row's bytes each, Hop::rows; an int8 lane fills a quarter of a row);
//   - the compute tile's pushes of a stream and of a drain-out take no time of their own: the Streamer's rate
//     governs them. Its compute holds the tile for L-T1's duration (its chain model: the fabric is not decomposed);
//   - a leg's side operands are read first, from the same start, and its tile's blocks start once they are in (a
//     mover permutes or applies an epilogue only with its operands); a call's side operands, the Combiner's, are
//     read beside its compute. The leg finishes when its last transaction does.
// A list schedule: legs take their resources in L-B's order, and a later leg does not fill an earlier gap. Times
// are kept fractional, so a 64-byte block on a 256-byte-a-cycle Streamer costs a quarter cycle, and a leg's start
// and finish are rounded out to whole cycles.
//
// The values are L-T1's machinery unchanged (apply_timed on these spans), so they are checked against L-B's bit for
// bit, and a failure names L-T2. UNCALIBRATED: L-CA's transactions calibrate it (the plan's step 6).
class DistributedResource : public DistributedTransactional {
public:
    // One transaction, as it ran, and how long it waited for a port held by another leg's transaction (contention;
    // its own leg's blocks queueing behind each other is the pipeline, not contention).
    struct Timed {
        ResourceTxn txn;
        double start = 0.0, finish = 0.0;
        double contended = 0.0;
        std::size_t path = 0;   // the decomposed leg it belongs to (an index of the run's legs): its block's hops, in order
    };
    // Per resource: its transactions' time on a port; the time they waited for a port once their block was there; and
    // of that, the time they waited behind another leg's transaction (contention, not a leg's own blocks queueing).
    struct Use {
        double busy = 0.0, waited = 0.0, contended = 0.0;
        std::size_t transactions = 0;
    };

    explicit DistributedResource(const platform::DeviceSpecification& d, Lt2Clocks clk = {})
        : DistributedTransactional(view(d)), spec_(d), clk_(clk) {
        level_ = "L-T2";
    }

    Summary run(const DistributedProgram& p, const TileProgram& inputs, const std::vector<std::size_t>& executed) {
        if (!p.preloads.empty())   // #1057 step 2, as L-T1's run says; before decompose, which would read an empty slot
            throw NotTimed(level_ + ": a preload (" + p.preloads.front().tile.to_string() + " in " + p.preloads.front().to.to_string() +
                           ") is not timed yet (#1057 step 2)");
        res_.emplace(spec_, p.node_count(), clk_);
        legs_ = decompose(p, inputs, executed, *res_);
        main_.clear();
        side_.clear();
        for (std::size_t k = 0; k < legs_.size(); ++k) {
            const LegPath& l = legs_[k];
            if (l.side) side_[{l.action, l.leg}].push_back(k);
            else main_[{l.action, l.leg, l.tile.to_string()}].push_back(k);
        }
        free_at_.clear();
        use_.clear();
        timed_.clear();
        return DistributedTransactional::run(p, inputs, executed);
    }

    const std::vector<Timed>& transactions() const { return timed_; }
    const std::map<ResourceId, Use>& use() const { return use_; }
    const Resources& resources() const { return *res_; }

protected:
    Placed place(std::size_t action, Leg leg, const TileCoord& tile, Cycle earliest, Cycle duration) override {
        const auto it = main_.find({action, leg, tile.to_string()});
        if (it == main_.end() || it->second.empty())
            throw std::logic_error("L-T2: action " + std::to_string(action) + "'s " + DistributedTransactional::name(leg) +
                                   " leg of " + tile.to_string() + " was not decomposed");
        const LegPath& l = legs_[it->second.front()];
        it->second.pop_front();
        const double t0 = double(earliest);
        double first = std::numeric_limits<double>::infinity(), last = t0;
        const auto run_path = [&](const LegPath& lp, double from) {
            const auto [s, f] = leg == Leg::Compute && !lp.side ? compute(lp, from, double(duration)) : blocks(lp, from);
            first = std::min(first, s);
            last = std::max(last, f);
            return f;
        };
        // Its side operands first: a mover writes a permuted tile, or one with an epilogue, only once it holds the
        // pivot or the operands (CodeRabbit, local review of step 2). A call's are the Combiner's, for its result on
        // the way out, so its compute need not wait for them.
        double sides = t0;
        if (const auto sd = side_.find({action, leg}); sd != side_.end()) {
            for (const std::size_t k : sd->second) sides = std::max(sides, run_path(legs_[k], t0));
            side_.erase(sd);
        }
        run_path(l, leg == Leg::Compute ? t0 : sides);
        if (!std::isfinite(first)) first = t0;
        const auto start = static_cast<Cycle>(std::floor(first));
        return Placed{start, std::max(start, static_cast<Cycle>(std::ceil(last - 1e-9)))};
    }

private:
    platform::DeviceSpecification spec_;
    Lt2Clocks clk_;
    std::optional<Resources> res_;
    std::vector<LegPath> legs_;
    std::map<std::tuple<std::size_t, Leg, std::string>, std::deque<std::size_t>> main_;
    std::map<std::pair<std::size_t, Leg>, std::vector<std::size_t>> side_;
    struct Port {
        double free = 0.0;
        std::size_t leg = std::numeric_limits<std::size_t>::max();   // the leg that last held it
    };
    std::map<ResourceId, std::vector<Port>> free_at_;   // per resource, when each port frees, and for which leg
    std::map<ResourceId, Use> use_;
    std::vector<Timed> timed_;

    std::size_t index(const LegPath& l) const { return static_cast<std::size_t>(&l - legs_.data()); }

    static characterize::DeviceDescriptor view(const platform::DeviceSpecification& d) {
        platform::DeploymentSpec one;
        one.devices = {d};
        return one.device_view(0);
    }

    // Take the port of `r` that frees first, from `ready`, for `dur`, for leg `leg`: when the transaction starts. Adds
    // to `contended` the wait behind another leg's transaction.
    double take(const ResourceId& r, double ready, double dur, std::size_t leg, double& contended) {
        std::vector<Port>& ports = free_at_[r];
        if (ports.empty()) ports.assign(res_->ports(r), Port{});
        const auto p = std::min_element(ports.begin(), ports.end(), [](const Port& a, const Port& b) { return a.free < b.free; });
        const double start = std::max(ready, p->free);
        Use& u = use_[r];
        u.busy += dur;
        u.waited += start - ready;
        if (p->leg != leg) {
            u.contended += start - ready;
            contended += start - ready;
        }
        ++u.transactions;
        p->free = start + dur;
        p->leg = leg;
        return start;
    }

    // A compute: the tile's one push, for L-T1's duration.
    std::pair<double, double> compute(const LegPath& l, double t0, double dur) {
        const ResourceTxn tx = expand(l).front();
        double waited = 0.0;
        const double s = take(tx.resource, t0, dur, index(l), waited);
        timed_.push_back(Timed{tx, s, s + dur, waited, index(l)});
        return {s, s + dur};
    }

    // A movement: its blocks through its path, pipelined.
    std::pair<double, double> blocks(const LegPath& l, double t0) {
        std::vector<double> left(l.blocks, t0);   // when each block left the previous hop
        double first = std::numeric_limits<double>::infinity(), last = t0;
        for (std::uint32_t h = 0; h < l.path.size(); ++h) {
            const Hop& hop = l.path[h];
            const bool free_push = hop.resource.kind == ResourceKind::Fabric;   // the Streamer's rate governs it
            double prev_start = t0;
            for (std::uint32_t b = 0; b < l.blocks; ++b) {
                ResourceTxn tx{l.action, l.leg, hop.resource, hop.verb, l.tile, h, b, l.blocks, 0, l.side};
                const std::uint64_t done = std::uint64_t(b) * kLt2BlockBytes;
                tx.bytes = static_cast<std::uint32_t>(std::min<std::uint64_t>(kLt2BlockBytes, l.bytes - done));
                const double ready = std::max(left[b], prev_start);
                double s = ready, dur = 0.0, waited = 0.0;
                if (!free_push) {
                    // An L2 bank serves the tile's rows, a row an L2 clock: block b its share of them, by its bytes
                    // (fractional: a row can hold more than one block, and no block with bytes is served in no time;
                    // CodeRabbit on #940).
                    const double carried = hop.rows == 0 ? double(tx.bytes)
                        : double(hop.rows) * double(res_->l2_row_bytes()) * double(tx.bytes) / double(l.bytes);
                    dur = carried / res_->rate(hop.resource.kind);
                    s = take(hop.resource, ready, dur, index(l), waited);
                }
                prev_start = s;
                left[b] = s + dur;
                first = std::min(first, s);
                last = std::max(last, s + dur);
                timed_.push_back(Timed{tx, s, s + dur, waited, index(l)});
            }
        }
        return {first, last};
    }
};

}  // namespace sw::kpu::program::csp
