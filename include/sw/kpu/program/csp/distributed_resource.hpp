#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_resource.hpp
// L-T2 on csp 2, step 1 (#283; docs/plans/lt2-resource-transactional.md §3.1, §3.2): the resources a deployment
// names, and each L-T1 leg decomposed into the transactions those resources perform. Untimed: the schedule and the
// values are step 2.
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

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace sw::kpu::program::csp {

// A transaction's block: the mesh's beat (kMeshBeatBytes) and the DRAM burst.
inline constexpr std::uint32_t kLt2BlockBytes = 64;

enum class Verb : std::uint8_t { Read, Write, Push };
enum class ResourceKind : std::uint8_t { Memory, DmaEngine, L3Bank, BlockMover, NocLink, L2Bank, Streamer, Fabric };

inline const char* name(Verb v) {
    switch (v) {
        case Verb::Read:  return "read";
        case Verb::Write: return "write";
        case Verb::Push:  return "push";
    }
    return "?";
}

// ADR 0002 §3.3: the compute tile pushes and does nothing else; every other resource reads and writes.
constexpr bool allowed(ResourceKind k, Verb v) { return k == ResourceKind::Fabric ? v == Verb::Push : v != Verb::Push; }

struct ResourceId {
    ResourceKind kind = ResourceKind::Memory;
    Dim node = 0;              // a node; a memory's or DMA engine's controller; a link's source
    std::uint32_t index = 0;   // a bank; a DMA engine; a BlockMover's role; a link's destination node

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
};

// The only way to make a hop: a pairing outside §3.3's vocabulary is a bug in the decomposition, refused here.
inline Hop make_hop(const ResourceId& r, Verb v) {
    if (!allowed(r.kind, v))
        throw std::logic_error("L-T2: " + r.to_string() + " cannot " + name(v) +
                               (r.kind == ResourceKind::Fabric ? ": the compute tile only pushes (ADR 0002 §3.3)"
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
};

// The transactions of one leg, block by block, each block hop by hop.
inline std::vector<ResourceTxn> expand(const LegPath& l) {
    std::vector<ResourceTxn> out;
    out.reserve(std::size_t(l.blocks) * l.path.size());
    for (std::uint32_t b = 0; b < l.blocks; ++b) {
        const std::uint64_t done = std::uint64_t(b) * kLt2BlockBytes;
        const auto bytes = static_cast<std::uint32_t>(l.bytes == 0 ? 0 : std::min<std::uint64_t>(kLt2BlockBytes, l.bytes - done));
        for (std::uint32_t h = 0; h < l.path.size(); ++h)
            out.push_back(ResourceTxn{l.action, l.leg, l.path[h].resource, l.path[h].verb, l.tile, h, b, l.blocks, bytes});
    }
    return out;
}

// The resources of one dmm_mesh device (§3.1), and how many transactions each serves at once.
class Resources {
public:
    Resources(const platform::DeviceSpecification& d, Dim nodes) : element_bytes_(d.element_bytes) {
        if (d.topology != "dmm_mesh")
            throw std::invalid_argument("L-T2: a csp 2 program runs on a dmm_mesh; this device is '" + d.topology + "'");
        if (!d.memory.dram)
            throw std::invalid_argument("L-T2: the deployment declares no memory.dram, so its channels are unknown");
        const platform::DeviceSpecification::Cluster c = d.cluster.value_or(platform::DeviceSpecification::Cluster{});
        l3_banks_ = c.l3_tile.banks;
        l2_banks_ = c.compute_tile.l2.banks;
        if (l3_banks_ == 0 || l2_banks_ == 0 || c.l3_tile.bank_ports == 0 || c.compute_tile.streamers.count == 0 ||
            d.memory.dram->channels == 0 || element_bytes_ == 0)
            throw std::invalid_argument("L-T2: the deployment declares a resource with no banks, ports or channels");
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

    std::uint32_t ports(const ResourceId& r) const {
        const auto it = ports_.find(r);
        if (it == ports_.end()) throw std::logic_error("L-T2: the deployment has no " + r.to_string());
        return it->second;
    }
    bool has(const ResourceId& r) const { return ports_.count(r) != 0; }
    const std::map<ResourceId, std::uint32_t>& all() const { return ports_; }

    ResourceId bank(const SlotRef& s) const {
        return s.pool == SlotRef::Pool::L3 ? ResourceId{ResourceKind::L3Bank, s.node, s.slot % l3_banks_}
                                           : ResourceId{ResourceKind::L2Bank, s.node, s.slot % l2_banks_};
    }
    Dim element_bytes() const { return element_bytes_; }

private:
    std::map<ResourceId, std::uint32_t> ports_;
    std::uint32_t l3_banks_ = 1, l2_banks_ = 1;
    Dim element_bytes_ = 4;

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
    std::map<SlotRef, std::uint32_t> merges_left;   // a result's accumulating calls still to come

    const auto bytes_of = [&](const TileCoord& t) -> std::uint64_t {
        const TensorOperand& o = shapes.operand(t.operand);
        return std::uint64_t(o.row_end(t.ti) - o.row_begin(t.ti)) * std::uint64_t(o.col_end(t.tj) - o.col_begin(t.tj)) *
               res.element_bytes();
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
            case MeshAction::Kind::Load:
                leg(i, Lt2Leg::Load, a.tile, bytes_of(a.tile),
                    {make_hop(memory, Verb::Read), make_hop(dma, Verb::Write), make_hop(res.bank(*a.to), Verb::Write)});
                held[*a.to] = a.tile;
                break;
            case MeshAction::Kind::Store:
                leg(i, Lt2Leg::Store, a.tile, bytes_of(a.tile), {make_hop(dma, Verb::Write), make_hop(memory, Verb::Write)});
                break;
            case MeshAction::Kind::Feed:
            case MeshAction::Kind::Drain:
            case MeshAction::Kind::Push: {
                const SlotRef& from = *a.from;
                (void)tile_at(from, i);
                std::vector<Hop> path{make_hop(res.bank(from), Verb::Read), make_hop(mover, Verb::Write)};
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
                    path.push_back(make_hop(res.bank(*a.to), Verb::Write));
                }
                leg(i, l, a.tile, bytes_of(a.tile), std::move(path));
                // Its side operands: an epilogue's, a permuted feed's pivot. Each read into the mover.
                std::vector<SlotRef> sides(a.args.begin(), a.args.end());
                if (a.permute_from) sides.push_back(*a.permute_from);
                for (const SlotRef& s : sides) {
                    const TileCoord& t = tile_at(s, i);
                    leg(i, l, t, bytes_of(t), {make_hop(res.bank(s), Verb::Read), make_hop(mover, Verb::Read)}, true);
                }
                if (a.to) held[*a.to] = a.written();
                break;
            }
            case MeshAction::Kind::Call: {
                const Dim n = pid.node;
                const ResourceId str{ResourceKind::Streamer, n, 0}, cf{ResourceKind::Fabric, n, 0};
                // The operands it streams, as L-T1's: a gemm's own two (and its init), a laswp's all but its pivot.
                const std::size_t own = a.op == "gemm" ? 2 + (a.init ? 1 : 0) : a.args.size();
                const std::size_t first = a.op == "laswp" ? 1 : 0;
                for (std::size_t k = first; k < own && k < a.args.size(); ++k) {
                    const TileCoord& t = tile_at(a.args[k], i);
                    leg(i, Lt2Leg::Stream, t, bytes_of(t),
                        {make_hop(res.bank(a.args[k]), Verb::Read), make_hop(str, Verb::Write), make_hop(cf, Verb::Push)});
                }
                // The operands it does not stream (an epilogue's, which the Combiner applies on the result path; a
                // laswp's pivot): each read from its L2 bank into the node's Streamer.
                for (std::size_t k = 0; k < a.args.size(); ++k) {
                    if (k >= first && k < own) continue;
                    const TileCoord& t = tile_at(a.args[k], i);
                    leg(i, Lt2Leg::Compute, t, bytes_of(t), {make_hop(res.bank(a.args[k]), Verb::Read), make_hop(str, Verb::Read)},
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
                    merges_left[*a.to] = left = a.merges;
                    if (a.to2) held[*a.to2] = *a.tile2;
                }
                if (left == 0)   // its result leaves the array into L2: pushed out, then written
                    leg(i, Lt2Leg::DrainOut, y, bytes_of(y),
                        {make_hop(cf, Verb::Push), make_hop(str, Verb::Write), make_hop(res.bank(*a.to), Verb::Write)});
                break;
            }
        }
    }
    return out;
}

}  // namespace sw::kpu::program::csp
