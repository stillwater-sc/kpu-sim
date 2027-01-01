// ============================================================================
// src/program/tile_flow_record.cpp
// The tile-flow record and its .tflow bundle (#286 step 2). See the header for what v0 can
// say at L-T1 and what it says it cannot.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#include <sw/kpu/program/record/tile_flow_record.hpp>
#include <sw/kpu/program/record/columnar.hpp>
#include <sw/kpu/program/record/tile_flow_lod.hpp>

#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/hop.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace sw::kpu::program::record {

namespace {
using json = nlohmann::ordered_json;

// The largest cycle an f64 time column holds exactly (every integer up to 2^53 is exact).
using columnar::kMaxExactCycle;

// How far past the makespan an L-T2 transaction may end: its leg's finish is its last transaction's, rounded up to a
// whole cycle after taking 1e-9 off (DistributedResource::place), so a sum of fractional block times a hair over a
// whole cycle still ends inside the run.
constexpr double kTxnSlack = 1e-6;

std::string pooled_name(const std::string& dev, const char* kind) {
    return dev + "/" + kind + "[*]";
}

} // namespace

std::string Tile::key() const { return tile_key(TileCoord{operand, ti, tj}); }

std::string l1_station_name(std::uint8_t station, std::uint32_t lane) {
    switch (station) {
        case 1: return "a:" + std::to_string(lane);
        case 2: return "b:" + std::to_string(lane);
        case 3: return "north";
        case 4: return "east";
        case 5: return "south";
        default: throw RecordError("record: L1 station " + std::to_string(station) + " is none of a, b, north, east, south");
    }
}

std::uint32_t TileFlowRecord::station(const std::string& name) const {
    for (std::size_t i = 0; i < stations.size(); ++i)
        if (stations[i].name == name) return static_cast<std::uint32_t>(i);
    throw RecordError("record: no station named \"" + name + "\"");
}

// ============================================================================
// Building
// ============================================================================
// A trace run's record (versions 1-3) was built here from the trace's L-T1 executor's timeline. The
// executor retired in kpu-run-csp-programs step 4e; read_tflow still reads those versions.

// A flat CSP program's record (versions 4-6) was built here from the flat L-T1's outcome; it retired with the flat
// format (the one-format migration, M6-3). read_tflow still reads them (it reads versions 3-7).

// ============================================================================
// A csp 2 program's run at L-T1 (version 7)
// ============================================================================
TileFlowRecord build_csp2_record(const csp::DistributedProgram& p, const csp::DistributedTransactional& lt,
                                 const TileProgram& operands, const platform::DeploymentSpec& spec, Dim device) {
    using Leg = csp::DistributedTransactional::Leg;
    if (device >= spec.device_count())
        throw RecordError("record: device " + std::to_string(device) + " of " + std::to_string(spec.device_count()));
    const platform::DeviceSpecification& d = spec.device(device);
    const auto dev = spec.device_view(device);
    TileFlowRecord rec;
    rec.op_space = "csp2-actions";
    rec.level = "L-T1";
    rec.device = d.name;
    rec.device_label = dev.label();
    rec.deployment_digest = platform::deployment_digest(spec);
    for (const auto& r : lt.records()) rec.makespan = std::max(rec.makespan, r.finish);
    for (const auto& c : lt.chains()) rec.makespan = std::max(rec.makespan, c.out1);
    if (rec.makespan > kMaxExactCycle)
        throw RecordError("record: makespan " + std::to_string(rec.makespan) +
                          " exceeds 2^53 cycles, which the f64 time columns cannot hold exactly");

    // ---- stations: DRAM and the DMA buffers, then each node's L3, L2, L1 and compute tile. Each L3 and L2 holds
    // the slots the program's channels own there, and an L3 its preloads' too. A node's L1 is modelled when the program states its stations (#962),
    // its capacity the stations it names there; otherwise it is the implicit Streamer's, not modelled.
    const Dim nodes = std::max<Dim>(1, p.node_count());
    std::vector<std::uint64_t> l3_cap(nodes, 0), l2_cap(nodes, 0);
    for (const csp::MeshChannel& c : p.channels) {
        if (c.to == csp::MeshChannel::To::Dma || c.node >= nodes) continue;
        for (const std::uint32_t s : c.slots) {
            auto& cap = c.to == csp::MeshChannel::To::L3 ? l3_cap[c.node] : l2_cap[c.node];
            cap = std::max<std::uint64_t>(cap, std::uint64_t{s} + 1);
        }
    }
    // A preload's slot (#1057) belongs to no channel, and holds a residency all the same (CodeRabbit on #1060).
    for (const csp::MeshPreload& pl : p.preloads)
        if (pl.to.pool == csp::SlotRef::Pool::L3 && pl.to.node < nodes)
            l3_cap[pl.to.node] = std::max<std::uint64_t>(l3_cap[pl.to.node], std::uint64_t{pl.to.slot} + 1);
    // The L1 stations a program names per node (#962): each lane and receiver its actions write or read.
    std::vector<std::uint64_t> l1_cap(nodes, 0);
    {
        std::vector<std::set<std::pair<int, std::uint32_t>>> named(nodes);
        for (const csp::MeshAction& a : p.actions) {
            std::vector<csp::SlotRef> refs(a.args.begin(), a.args.end());
            for (const auto* r : {&a.from, &a.to})
                if (*r) refs.push_back(**r);
            for (const csp::SlotRef& s : refs)
                if (s.pool == csp::SlotRef::Pool::L1 && s.node < nodes)
                    named[s.node].insert({static_cast<int>(s.station), s.is_lane() ? s.slot : 0});
        }
        for (Dim n = 0; n < nodes; ++n) l1_cap[n] = named[n].size();
    }
    rec.stations.push_back({d.name + "/dram", "dram", 0, false, true});
    rec.stations.push_back({pooled_name(d.name, "dmabuf"), "dmabuf", 0, true, false});
    const std::uint32_t DRAM = 0, DMABUF = 1, BASE = 2;
    const auto l3 = [&](Dim n) { return BASE + 4 * static_cast<std::uint32_t>(n); };
    const auto l2 = [&](Dim n) { return l3(n) + 1; };
    const auto l1 = [&](Dim n) { return l3(n) + 2; };
    const auto cf = [&](Dim n) { return l3(n) + 3; };
    for (Dim n = 0; n < nodes; ++n) {
        const std::string at = "[" + std::to_string(n) + "]";
        rec.stations.push_back({d.name + "/l3" + at, "l3", l3_cap[n], false, true});
        rec.stations.push_back({d.name + "/l2" + at, "l2", l2_cap[n], false, true});
        rec.stations.push_back({d.name + "/l1" + at, "l1", l1_cap[n], false, l1_cap[n] > 0});
        rec.stations.push_back({d.name + "/cf" + at, "cf", 1, false, true});
    }
    // L1 is unmodelled where the Streamer is implicit (a call's operand streams); the stations a program names are
    // modelled per node (above), so the kind stays listed only when no node states one.
    if (std::all_of(l1_cap.begin(), l1_cap.end(), [](std::uint64_t c) { return c == 0; })) rec.unmodelled = {"l1", "dmabuf"};
    else rec.unmodelled = {"dmabuf"};
    rec.phases = true;
    // Every residency carries its address, its bank the slot's in the deck's interleave (slot % banks), as L-T2's
    // transactions and L-CA's slots place it. Banks are untimed at L-T1 (#417), so only the address says the bank;
    // one bank for every slot made the record contradict its own L-T2 transactions (the movement ladder, #937).
    // Read as L-T2's Resources reads it. A dmm_mesh deck must declare its cluster (the reader refuses one that does
    // not), so the default is never taken (local review).
    rec.l3_banks = std::max<std::uint32_t>(
        1, static_cast<std::uint32_t>(d.cluster.value_or(platform::DeviceSpecification::Cluster{}).l3_tile.banks));
    for (const std::uint64_t c : l2_cap) rec.l2_slots = std::max<std::uint32_t>(rec.l2_slots, static_cast<std::uint32_t>(c));
    rec.element_bytes = d.element_bytes;
    for (const std::string& name : operands.operand_order()) {
        const TensorOperand& o = operands.operand(name);
        rec.operands.push_back({o.name, o.rows, o.cols, o.tile_rows, o.tile_cols,
                                static_cast<Dim>(csp::element_width(o.type))});
    }

    // ---- tiles, and the node each action runs on (its process's)
    std::map<std::string, std::uint32_t> tile_of;
    auto tile_id = [&](const TileCoord& c) {
        const std::string k = tile_key(c);
        const auto it = tile_of.find(k);
        if (it != tile_of.end()) return it->second;
        const auto id = static_cast<std::uint32_t>(rec.tiles.size());
        rec.tiles.push_back({c.operand, c.ti, c.tj});
        tile_of.emplace(k, id);
        return id;
    };
    std::vector<Dim> node_of(p.actions.size(), 0);
    for (const csp::MeshProcess& pr : p.processes)
        for (const std::size_t a : pr.actions) node_of.at(a) = pr.id.role == csp::Role::Dma ? 0 : pr.id.node;

    // ---- ops: one per action, the tiles its legs move or compute (a leg's tile is written where it lands)
    rec.ops.resize(p.actions.size());
    for (std::size_t i = 0; i < p.actions.size(); ++i) rec.ops[i].kind = static_cast<std::uint8_t>(p.actions[i].kind);
    auto touch = [&](std::size_t op, const TileCoord& c, bool writes) {
        Op& o = rec.ops.at(op);
        const std::uint32_t id = tile_id(c);
        for (std::size_t k = 0; k < o.tiles.size(); ++k)
            if (o.tiles[k] == id) {
                if (writes) o.written[k] = 1;
                return;
            }
        o.tiles.push_back(id);
        o.written.push_back(writes ? 1 : 0);
    };

    // ---- transits and computes: each leg, on its own lane of its mover pool
    std::map<std::string, std::uint32_t> lane_of;   // "<pool>|<process>#<lane>" -> its lane in the pool
    std::map<std::uint8_t, Dim> lanes;
    for (const auto& r : lt.records()) {
        const csp::MeshAction& a = p.actions.at(r.action);
        const Dim n = node_of.at(r.action);
        if (r.leg == Leg::Compute) {
            rec.computes.push_back({static_cast<std::uint32_t>(r.action), cf(n), r.start, r.finish});
            touch(r.action, r.tile, true);
            if (a.tile2) touch(r.action, *a.tile2, true);   // a second result (getrf's pivot): written too
            continue;
        }
        Hop h = Hop::DmaDramToL3;
        std::uint32_t src = DRAM, dst = l3(n);
        switch (r.leg) {
            case Leg::Load:     h = Hop::DmaDramToL3;             src = DRAM;  dst = l3(a.to->node); break;
            case Leg::Feed:     h = Hop::BlockMoverL3ToL2;        src = l3(n); dst = l2(n); break;
            case Leg::Stream:   h = Hop::StreamerL2ToL1;          src = l2(n); dst = l1(n); break;
            case Leg::DrainOut: h = Hop::StreamerL1ToL2;          src = l1(n); dst = l2(n); break;
            case Leg::Drain:    h = Hop::BlockMoverL2ToL3;        src = l2(n); dst = l3(n); break;
            case Leg::Push:     h = Hop::BlockMoverL3ToDmaBuffer; src = l3(a.from->node); dst = DMABUF; break;
            case Leg::Store:    h = Hop::DmaBufferToDram;         src = DMABUF; dst = DRAM; break;
            case Leg::Hop:      h = Hop::BlockMoverL3ToL3;        src = l3(a.from->node); dst = l3(a.to->node); break;
            // The Streamer's and the Combiner's own actions (#962): a stream into a lane is the Streamer's L2 -> L1,
            // a collect the Combiner's L1 -> L2, on its own mover pool.
            case Leg::Lane:     h = Hop::StreamerL2ToL1;          src = l2(n); dst = l1(n); break;
            case Leg::Collect:  h = Hop::CombinerL1ToL2;          src = l1(n); dst = l2(n); break;
            case Leg::Compute:  break;
        }
        const auto mover = static_cast<std::uint8_t>(mover_of(h));
        const std::string key = std::to_string(mover) + "|" + r.process + "#" + std::to_string(r.lane);
        auto it = lane_of.find(key);
        if (it == lane_of.end()) it = lane_of.emplace(key, static_cast<std::uint32_t>(lanes[mover]++)).first;
        // A permuted feed lands its tile under its new name (`as`): the transit carries what lands, as the L2 hold
        // names it, and the source is read.
        const bool renamed = a.as && (r.leg == Leg::Feed || r.leg == Leg::Push || r.leg == Leg::Drain);
        const TileCoord landed = renamed ? a.written() : r.tile;
        rec.transits.push_back({tile_id(landed), static_cast<std::uint32_t>(r.action), static_cast<std::uint8_t>(h), mover,
                                it->second, r.start, r.finish, src, dst});
        // A leg into L3 or L2 writes its tile there (TF9: a residency is filled); one out of it reads it.
        if (renamed) touch(r.action, r.tile, false);
        touch(r.action, landed, dst != DMABUF && dst != DRAM && h != Hop::StreamerL2ToL1);
    }
    for (const auto& [mover, n] : lanes) rec.movers.push_back({to_string(static_cast<Mover>(mover)), n});
    // Every tile an action reads beyond its legs' own: a call's operands (a laswp's pivot, an epilogue's operands),
    // a drain's or a move's epilogue operands, and a permuted feed's pivot. A program may leave an operand's tile
    // unnamed (`l2[0]:5`); then it is the tile its slot held when the action ran, from the interpreter's holds
    // (CodeRabbit on #787).
    // A call reads its operands at its compute leg (its streams may start while an epilogue operand's slot still
    // holds the previous occupant); any other action, at its leg (CodeRabbit on #787).
    std::vector<bool> named(p.actions.size(), false);
    for (const auto& r : lt.records()) {
        if (named.at(r.action)) continue;
        const csp::MeshAction& a = p.actions.at(r.action);
        if (a.kind == csp::MeshAction::Kind::Call && r.leg != Leg::Compute) continue;
        named[r.action] = true;
        const auto held_at = [&](const csp::SlotRef& s, Cycle) { return lt.tile_read(s, r.start, r.finish); };
        for (std::size_t k = 0; k < a.args.size(); ++k) {
            if (const TileCoord* t = a.arg_tile(k)) touch(r.action, *t, false);
            else if (const auto t2 = held_at(a.args[k], r.start)) touch(r.action, *t2, false);
        }
        if (a.permute) touch(r.action, *a.permute, false);
    }

    // ---- residencies: each L3 slot's holds, its node the module; each L2 slot's, its node the compute tile
    for (const auto& hd : lt.holds()) {
        const Dim n = hd.slot.node;
        if (hd.slot.pool == csp::SlotRef::Pool::L1) {   // an L1 station's hold (#962)
            rec.l1_residency.push_back({tile_id(hd.tile), static_cast<std::uint32_t>(n), static_cast<std::uint8_t>(hd.slot.station),
                                        hd.slot.is_lane() ? hd.slot.slot : 0u, hd.t0, hd.t1, hd.held ? 0u : 1u});
            continue;
        }
        if (hd.slot.pool == csp::SlotRef::Pool::L3) {
            rec.residency.push_back({tile_id(hd.tile), l3(n), hd.t0, hd.t1, static_cast<std::uint8_t>((hd.held ? Residency::Held : 0) | (hd.seeded ? Residency::Seeded : 0)),
                                     static_cast<std::uint32_t>(n), hd.slot.slot, hd.slot.slot % rec.l3_banks});
        } else {
            // A result's slot is drained, never fed; an operand's copy is fed once; a staged copy, by every call; a copy
            // held to the end (`reads 0`) by any number of calls, none included (CodeRabbit on #787).
            const std::uint8_t copy = hd.result ? L2Residency::kResult : hd.held ? L2Residency::kHeld
                                    : hd.reads == 1 ? L2Residency::kOperandCopy : 0;
            rec.l2_residency.push_back({tile_id(hd.tile), static_cast<std::uint32_t>(n), hd.slot.slot, hd.t0, hd.t1,
                                        hd.result ? 0 : hd.reads, 0, 0, copy});
        }
    }
    // ---- the fabric: each node's chains
    for (const auto& ch : lt.chains()) {
        if (!ch.closed) throw RecordError("record: the chain of " + ch.tile.to_string() + " never closed");
        rec.chains.push_back({tile_id(ch.tile), cf(ch.node), ch.rows, ch.cols, ch.calls, ch.in0, ch.front, ch.in1, ch.last,
                              ch.out1, 1, 0, 0});
    }
    std::sort(rec.transits.begin(), rec.transits.end(), [](const Transit& a, const Transit& b) {
        return a.t0 != b.t0 ? a.t0 < b.t0 : a.op != b.op ? a.op < b.op : a.hop < b.hop;
    });
    std::sort(rec.computes.begin(), rec.computes.end(), [](const Compute& a, const Compute& b) {
        return a.t0 != b.t0 ? a.t0 < b.t0 : a.op < b.op;
    });
    return rec;
}

// ============================================================================
// The same run at L-T2 (#286's first slice)
// ============================================================================
namespace {
const char* resource_kind(csp::ResourceKind k) {
    switch (k) {
        case csp::ResourceKind::Memory:     return "memory";
        case csp::ResourceKind::DmaEngine:  return "dma";
        case csp::ResourceKind::L3Bank:     return "l3bank";
        case csp::ResourceKind::BlockMover: return "mover";
        case csp::ResourceKind::NocLink:    return "noc";
        case csp::ResourceKind::L2Bank:     return "l2bank";
        case csp::ResourceKind::Streamer:   return "streamer";
        case csp::ResourceKind::Fabric:     return "fabric";
        case csp::ResourceKind::L1Lane:     return "l1lane";
        case csp::ResourceKind::Combiner:   return "combiner";
        case csp::ResourceKind::L1Receiver: return "l1receiver";
    }
    return "?";
}
}  // namespace

TileFlowRecord build_csp2_lt2_record(const csp::DistributedProgram& p, const csp::DistributedResource& lt,
                                     const TileProgram& operands, const platform::DeploymentSpec& spec, Dim device) {
    TileFlowRecord rec = build_csp2_record(p, lt, operands, spec, device);
    rec.level = "L-T2";
    // Every resource L-T2 timed the run on, in ResourceId's order: each memory, DMA engine, L3 and L2 bank, BlockMover,
    // Streamer and compute tile of the deployment, used or not (an idle one is a row with nothing on it), and each NoC
    // link the program's hops cross. L-T2 has a link only once a program hops over it (Resources::add_link), so a
    // link no hop crosses is not listed (CodeRabbit's local review of #286).
    std::map<csp::ResourceId, std::uint32_t> index_of;
    for (const auto& [r, ports] : lt.resources().all()) {
        index_of.emplace(r, static_cast<std::uint32_t>(rec.resources.size()));
        rec.resources.push_back({rec.device + "/" + r.to_string(), resource_kind(r.kind), static_cast<std::uint32_t>(r.node),
                                 r.index, ports});
    }
    std::map<std::string, std::uint32_t> tile_of;
    for (std::size_t i = 0; i < rec.tiles.size(); ++i) tile_of.emplace(rec.tiles[i].key(), static_cast<std::uint32_t>(i));
    const auto tile_id = [&](const TileCoord& c) {
        const auto [it, added] = tile_of.emplace(tile_key(c), static_cast<std::uint32_t>(rec.tiles.size()));
        if (added) rec.tiles.push_back({c.operand, c.ti, c.tj});
        return it->second;
    };
    rec.transactions.reserve(lt.transactions().size());
    for (const auto& t : lt.transactions()) {
        const auto r = index_of.find(t.txn.resource);
        if (r == index_of.end())
            throw RecordError("record: an L-T2 transaction names " + t.txn.resource.to_string() + ", which the deployment lacks");
        if (t.txn.action >= rec.ops.size())
            throw RecordError("record: an L-T2 transaction names action " + std::to_string(t.txn.action) + " of " +
                              std::to_string(rec.ops.size()));
        rec.transactions.push_back({r->second, static_cast<std::uint8_t>(t.txn.verb), static_cast<std::uint32_t>(t.txn.action),
                                    static_cast<std::uint8_t>(t.txn.leg), tile_id(t.txn.tile), static_cast<std::uint32_t>(t.path),
                                    static_cast<std::uint8_t>(t.txn.hop), t.txn.block, t.txn.blocks, t.txn.bytes,
                                    static_cast<std::uint8_t>(t.txn.side ? 1 : 0), t.start, t.finish, t.contended});
    }
    return rec;
}

// ============================================================================
// Occupancy
// ============================================================================
std::uint64_t l3_occupancy_at(const TileFlowRecord& rec, Cycle t) {
    std::uint64_t n = rec.foreign_slots;
    for (const Residency& r : rec.residency)
        if (rec.stations[r.station].kind == "l3" && r.t0 <= t && t < r.t1) ++n;
    return n;
}

std::uint64_t peak_l3_occupancy(const TileFlowRecord& rec) {
    // Half-open intervals: a slot is held from t0 up to, not including, t1. Ends sort before
    // starts at the same cycle, which is the executor's own order -- completions return their
    // credits before the next ops fire.
    std::vector<std::pair<Cycle, int>> ev;
    for (const Residency& r : rec.residency)
        if (rec.stations[r.station].kind == "l3" && r.t1 > r.t0) {
            ev.emplace_back(r.t0, +1);
            ev.emplace_back(r.t1, -1);
        }
    std::sort(ev.begin(), ev.end());
    std::int64_t cur = 0, best = 0;
    for (const auto& [t, d] : ev) {
        cur += d;
        best = std::max(best, cur);
    }
    return static_cast<std::uint64_t>(best) + rec.foreign_slots;
}

// ============================================================================
// The bundle
// ============================================================================
using namespace columnar;

void write_tflow(const TileFlowRecord& rec, const std::string& dir) {
    if (!little_endian()) throw RecordError("record: the .tflow writer assumes a little-endian host");
    // EVERY time, not just the makespan: a record built by hand, or edited, can carry an
    // endpoint past 2^53, and the f64 columns would round it silently.
    auto exact = [](Cycle c, const char* what) {
        if (c > kMaxExactCycle)
            throw RecordError(std::string("record: ") + what + " " + std::to_string(c) +
                              " exceeds 2^53 cycles, which an f64 time column cannot hold exactly");
    };
    exact(rec.makespan, "makespan");
    for (const Residency& r : rec.residency) { exact(r.t0, "residency t0"); exact(r.t1, "residency t1"); }
    for (const Transit& x : rec.transits) { exact(x.t0, "transit t0"); exact(x.t1, "transit t1"); }
    for (const Compute& c : rec.computes) { exact(c.t0, "compute t0"); exact(c.t1, "compute t1"); }
    for (const L2Residency& r : rec.l2_residency) { exact(r.t0, "l2 residency t0"); exact(r.t1, "l2 residency t1"); }
    for (const L1Residency& r : rec.l1_residency) { exact(r.t0, "l1 residency t0"); exact(r.t1, "l1 residency t1"); }
    // Every phase, not just out1: a hand-built chain need not have its phases in order.
    for (const Chain& c : rec.chains) {
        exact(c.in0, "chain in0"); exact(c.front, "chain front"); exact(c.in1, "chain in1");
        exact(c.last, "chain last"); exact(c.out1, "chain out1");
    }
    // L-T2's transactions: fractional times, finite, in order, inside the run (a reader refuses anything else).
    for (const Transaction& x : rec.transactions) {
        if (!std::isfinite(x.t0) || !std::isfinite(x.t1) || !std::isfinite(x.contended) || x.t0 < 0.0 || x.t1 < x.t0 ||
            x.contended < 0.0 || x.t1 > static_cast<double>(rec.makespan) + kTxnSlack)
            throw RecordError("record: a transaction's interval [" + std::to_string(x.t0) + ", " + std::to_string(x.t1) +
                              ") is not inside the run's [0, " + std::to_string(rec.makespan) + "]");
        if (x.resource >= rec.resources.size()) throw RecordError("record: a transaction names no resource of the record");
    }
    if ((!rec.transactions.empty() || !rec.resources.empty()) && rec.op_space != "csp2-actions")
        throw RecordError("record: only a csp 2 program's record (version 7) carries L-T2's transactions");
    if (rec.level == "L-T2" && rec.resources.empty())
        throw RecordError("record: an L-T2 record needs its resources and their transactions");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) throw RecordError("record: cannot create " + dir + ": " + ec.message());

    json m = json::object();
    m["format"] = "kpu-tflow";
    // 2: op_tiles gained `written` (#286 step 3). A version-1 bundle cannot answer "was this
    // slot filled", so it is refused with a message, not read as "nothing writes".
    // 3: every hop is a push (docs/plans/noc-port-arbitration.md step 3). The writeback leg
    // "DMA reads L3" became a BlockMover ejecting into a DMA buffer, then the DMA writing DRAM,
    // with a dmabuf station between them. A version-2 bundle's hop 5 means the old leg, so it
    // is refused rather than read as an ejection.
    // 4: a CSP program's record -- the columns are version 3's, an op is one of the program's
    // ACTIONS (kpu-run-csp-programs step 4b), and `ops` says so.
    // 5: its residencies carry their L3 address (l3-placement-at-lb step 5b).
    // 6: the l2_residency and chain tables, and l2_slots (l2-reuse-and-fabric-pipeline-view step 4).
    // 7: a csp 2 program's record (the one-format migration's M3b): version 6's tables, an op is one of the
    // csp 2 program's ACTIONS ("ops": "csp2-actions"), and the stations are per node -- l3[n], l2[n], l1[n],
    // cf[n] -- so a residency's L3 module and an L2 hold's compute tile are its node.
    const bool csp2 = rec.op_space == "csp2-actions";
    const bool addressed = (rec.op_space == "csp-actions" || csp2) && rec.l3_banks > 0;
    const bool phases = addressed && rec.phases;
    m["version"] = csp2 ? 7 : phases ? 6 : addressed ? 5 : rec.op_space == "csp-actions" ? 4 : 3;
    if (rec.op_space == "csp-actions" || csp2) m["ops"] = rec.op_space;
    m["level"] = rec.level;
    m["device"] = rec.device;
    m["device_label"] = rec.device_label;
    m["deployment_digest"] = rec.deployment_digest;
    m["makespan"] = rec.makespan;
    m["foreign_slots"] = rec.foreign_slots;
    if (addressed) m["l3_banks"] = rec.l3_banks;
    if (phases) m["l2_slots"] = rec.l2_slots;
    m["unmodelled"] = rec.unmodelled;
    json st = json::array();
    for (const Station& s : rec.stations)
        st.push_back(json{{"name", s.name}, {"kind", s.kind}, {"capacity", s.capacity},
                          {"pooled", s.pooled}, {"modelled", s.modelled}});
    m["stations"] = st;
    json mv = json::array();
    for (const MoverPool& p : rec.movers) mv.push_back(json{{"name", p.name}, {"lanes", p.lanes}});
    m["movers"] = mv;
    m["element_bytes"] = rec.element_bytes;
    json opd = json::array();
    for (const OperandShape& o : rec.operands) {
        json j{{"name", o.name}, {"rows", o.rows}, {"cols", o.cols}, {"tile_rows", o.tile_rows}, {"tile_cols", o.tile_cols}};
        if (o.element_bytes) j["element_bytes"] = o.element_bytes;
        opd.push_back(j);
    }
    m["operands"] = opd;
    json tl = json::array();
    for (const Tile& t : rec.tiles) tl.push_back(json::array({t.operand, t.ti, t.tj}));
    m["tiles"] = tl;

    json tables = json::object();
    {
        Table t{"residency", "residency.bin", rec.residency.size(), {}};
        std::vector<std::uint32_t> tile, station;
        std::vector<Cycle> t0, t1;
        std::vector<std::uint8_t> flags;
        for (const Residency& r : rec.residency) {
            tile.push_back(r.tile); station.push_back(r.station);
            t0.push_back(r.t0); t1.push_back(r.t1); flags.push_back(r.flags);
        }
        t.put("tile", "u32", tile); t.put("station", "u32", station);
        t.put("t0", "f64", times(t0)); t.put("t1", "f64", times(t1)); t.put("flags", "u8", flags);
        if (addressed) {
            std::vector<std::uint32_t> l3_tile, slot, bank;
            for (const Residency& r : rec.residency) {
                l3_tile.push_back(r.l3_tile); slot.push_back(r.slot); bank.push_back(r.bank);
            }
            t.put("l3_tile", "u32", l3_tile); t.put("slot", "u32", slot); t.put("bank", "u32", bank);
        }
        tables["residency"] = write_table(t, dir);
    }
    {
        Table t{"transit", "transit.bin", rec.transits.size(), {}};
        std::vector<std::uint32_t> tile, op, lane, src, dst;
        std::vector<std::uint8_t> hop, mover;
        std::vector<Cycle> t0, t1;
        for (const Transit& x : rec.transits) {
            tile.push_back(x.tile); op.push_back(x.op); hop.push_back(x.hop); mover.push_back(x.mover);
            lane.push_back(x.lane); t0.push_back(x.t0); t1.push_back(x.t1); src.push_back(x.src); dst.push_back(x.dst);
        }
        t.put("tile", "u32", tile); t.put("op", "u32", op); t.put("hop", "u8", hop);
        t.put("mover", "u8", mover); t.put("lane", "u32", lane); t.put("t0", "f64", times(t0));
        t.put("t1", "f64", times(t1)); t.put("src", "u32", src); t.put("dst", "u32", dst);
        tables["transit"] = write_table(t, dir);
    }
    {
        Table t{"compute", "compute.bin", rec.computes.size(), {}};
        std::vector<std::uint32_t> op, station;
        std::vector<Cycle> t0, t1;
        for (const Compute& c : rec.computes) {
            op.push_back(c.op); station.push_back(c.station); t0.push_back(c.t0); t1.push_back(c.t1);
        }
        t.put("op", "u32", op); t.put("station", "u32", station);
        t.put("t0", "f64", times(t0)); t.put("t1", "f64", times(t1));
        tables["compute"] = write_table(t, dir);
    }
    {
        Table t{"op_tiles", "op_tiles.bin", rec.ops.size(), {}};
        std::vector<std::uint8_t> kind, written;
        std::vector<std::uint32_t> offset{0}, tile;
        for (const Op& o : rec.ops) {
            kind.push_back(o.kind);
            tile.insert(tile.end(), o.tiles.begin(), o.tiles.end());
            written.insert(written.end(), o.written.begin(), o.written.end());
            offset.push_back(static_cast<std::uint32_t>(tile.size()));
        }
        t.put("kind", "u8", kind); t.put("offset", "u32", offset); t.put("tile", "u32", tile);
        t.put("written", "u8", written);
        tables["op_tiles"] = write_table(t, dir);
    }
    if (phases) {
        Table t{"l2_residency", "l2_residency.bin", rec.l2_residency.size(), {}};
        std::vector<std::uint32_t> tile, cf, slot, feeds, merges;
        std::vector<std::uint8_t> partial, copy;
        std::vector<Cycle> t0, t1;
        for (const L2Residency& r : rec.l2_residency) {
            tile.push_back(r.tile); cf.push_back(r.cf); slot.push_back(r.slot);
            t0.push_back(r.t0); t1.push_back(r.t1); feeds.push_back(r.feeds);
            partial.push_back(r.partial); merges.push_back(r.merges); copy.push_back(r.copy);
        }
        t.put("tile", "u32", tile); t.put("cf", "u32", cf); t.put("slot", "u32", slot);
        t.put("t0", "f64", times(t0)); t.put("t1", "f64", times(t1)); t.put("feeds", "u32", feeds);
        t.put("partial", "u8", partial); t.put("merges", "u32", merges);   // #455: an L2 accumulator's partial
        t.put("copy", "u8", copy);                                         // #387: the walker's copies
        tables["l2_residency"] = write_table(t, dir);
    }
    if (phases) {
        Table t{"chain", "chain.bin", rec.chains.size(), {}};
        std::vector<std::uint32_t> tile, station, rows, cols, calls, preload, streamed;
        std::vector<std::uint8_t> dataflow;
        std::vector<Cycle> in0, front, in1, last, out1;
        for (const Chain& c : rec.chains) {
            tile.push_back(c.tile); station.push_back(c.station); rows.push_back(c.rows); cols.push_back(c.cols);
            calls.push_back(c.calls); in0.push_back(c.in0); front.push_back(c.front); in1.push_back(c.in1);
            last.push_back(c.last); out1.push_back(c.out1);
            dataflow.push_back(c.dataflow); preload.push_back(c.preload); streamed.push_back(c.streamed);
        }
        t.put("tile", "u32", tile); t.put("station", "u32", station); t.put("rows", "u32", rows);
        t.put("cols", "u32", cols); t.put("calls", "u32", calls); t.put("in0", "f64", times(in0));
        t.put("front", "f64", times(front)); t.put("in1", "f64", times(in1)); t.put("last", "f64", times(last));
        t.put("out1", "f64", times(out1));
        t.put("dataflow", "u8", dataflow); t.put("preload", "u32", preload); t.put("streamed", "u32", streamed);   // #395
        tables["chain"] = write_table(t, dir);
    }
    if (!rec.l1_residency.empty()) {   // #962: the L1 stations' holds, in a record whose program states them
        Table t{"l1_residency", "l1_residency.bin", rec.l1_residency.size(), {}};
        std::vector<std::uint32_t> tile, node, lane, reads;
        std::vector<std::uint8_t> station;
        std::vector<Cycle> t0, t1;
        for (const L1Residency& r : rec.l1_residency) {
            tile.push_back(r.tile); node.push_back(r.node); station.push_back(r.station); lane.push_back(r.lane);
            t0.push_back(r.t0); t1.push_back(r.t1); reads.push_back(r.reads);
        }
        t.put("tile", "u32", tile); t.put("node", "u32", node); t.put("station", "u8", station); t.put("lane", "u32", lane);
        t.put("t0", "f64", times(t0)); t.put("t1", "f64", times(t1)); t.put("reads", "u32", reads);
        tables["l1_residency"] = write_table(t, dir);
    }
    if (!rec.resources.empty()) {
        json rs = json::array();
        for (const Resource& r : rec.resources)
            rs.push_back(json{{"name", r.name}, {"kind", r.kind}, {"node", r.node}, {"index", r.index}, {"ports", r.ports}});
        m["resources"] = rs;
        Table t{"transaction", "transaction.bin", rec.transactions.size(), {}};
        std::vector<std::uint32_t> resource, op, tile, path, block, blocks, bytes;
        std::vector<std::uint8_t> verb, leg, hop, side;
        std::vector<double> t0, t1, contended;
        for (const Transaction& x : rec.transactions) {
            resource.push_back(x.resource); verb.push_back(x.verb); op.push_back(x.op); leg.push_back(x.leg);
            tile.push_back(x.tile); path.push_back(x.path); hop.push_back(x.hop); block.push_back(x.block);
            blocks.push_back(x.blocks); bytes.push_back(x.bytes); side.push_back(x.side);
            t0.push_back(x.t0); t1.push_back(x.t1); contended.push_back(x.contended);
        }
        t.put("resource", "u32", resource); t.put("verb", "u8", verb); t.put("op", "u32", op); t.put("leg", "u8", leg);
        t.put("tile", "u32", tile); t.put("path", "u32", path); t.put("hop", "u8", hop); t.put("block", "u32", block);
        t.put("blocks", "u32", blocks); t.put("bytes", "u32", bytes); t.put("side", "u8", side);
        t.put("t0", "f64", t0); t.put("t1", "f64", t1); t.put("contended", "f64", contended);
        tables["transaction"] = write_table(t, dir);
    }
    m["tables"] = tables;

    std::ofstream out(dir + "/manifest.json", std::ios::binary);
    out << m.dump(1) << "\n";
    if (!out) throw RecordError("record: cannot write " + dir + "/manifest.json");

    // The pyramid is derived, so it is written beside the record rather than inside it: a
    // consumer that wants only the record never reads it, and the checker verifies it.
    write_lod(build_lod(rec), dir);
}


TileFlowRecord read_tflow(const std::string& dir) {
    json m;
    try {
        m = json::parse(slurp(dir + "/manifest.json"));
    } catch (const nlohmann::json::parse_error& e) {
        throw RecordError(std::string("record: manifest is not valid JSON: ") + e.what());
    }
    if (m.value("format", "") != "kpu-tflow") throw RecordError("record: not a kpu-tflow bundle");
    if (m.value("version", 0) == 1)
        throw RecordError("record: a version-1 bundle has no op_tiles.written column; re-record "
                          "it with this build's kpu-run --tflow");
    if (m.value("version", 0) == 2)
        throw RecordError("record: a version-2 bundle records writeback as a DMA read (hop 5 = "
                          "dma:l3->dram); re-record it with this build's kpu-run --tflow");
    const int version = m.value("version", 0);
    if (version < 3 || version > 7)
        throw RecordError("record: version " + std::to_string(version) + " is not one this build reads (3 to 7)");
    TileFlowRecord rec;
    if (version >= 4) {
        const char* ops = version == 7 ? "csp2-actions" : "csp-actions";
        if (m.value("ops", "") != ops)
            throw RecordError("record: a version-" + std::to_string(version) + " bundle must say what its ops are (\"ops\": \"" +
                              ops + "\")");
        rec.op_space = ops;
    }
    if (version >= 5) {
        const std::string v = std::to_string(version);
        if (!m.contains("l3_banks") || !m.at("l3_banks").is_number_unsigned())
            throw RecordError("record: a version-" + v + " bundle must say its L3 banks (l3_banks)");
        rec.l3_banks = m.at("l3_banks").get<std::uint32_t>();
        if (rec.l3_banks == 0) throw RecordError("record: a version-" + v + " bundle needs l3_banks >= 1");
    }
    if (version >= 6) {
        if (!m.contains("l2_slots") || !m.at("l2_slots").is_number_unsigned())
            throw RecordError("record: a version-6 bundle must say its L2 slots (l2_slots)");
        rec.phases = true;
        rec.l2_slots = m.at("l2_slots").get<std::uint32_t>();
    }
    rec.level = m.at("level").get<std::string>();
    rec.device = m.at("device").get<std::string>();
    rec.device_label = m.at("device_label").get<std::string>();
    rec.deployment_digest = m.at("deployment_digest").get<std::string>();
    rec.makespan = m.at("makespan").get<Cycle>();
    rec.foreign_slots = m.at("foreign_slots").get<std::uint64_t>();
    rec.unmodelled = m.at("unmodelled").get<std::vector<std::string>>();
    for (const json& s : m.at("stations"))
        rec.stations.push_back({s.at("name").get<std::string>(), s.at("kind").get<std::string>(),
                                s.at("capacity").get<std::uint64_t>(), s.at("pooled").get<bool>(),
                                s.at("modelled").get<bool>()});
    rec.element_bytes = m.value("element_bytes", Dim{0});
    if (m.contains("operands"))
        for (const json& o : m.at("operands"))
            rec.operands.push_back({o.at("name").get<std::string>(), o.at("rows").get<Dim>(),
                                    o.at("cols").get<Dim>(), o.at("tile_rows").get<Dim>(),
                                    o.at("tile_cols").get<Dim>(), o.value("element_bytes", Dim{0})});
    if (m.contains("movers"))
        for (const json& p : m.at("movers"))
            rec.movers.push_back({p.at("name").get<std::string>(), p.at("lanes").get<Dim>()});
    for (const json& t : m.at("tiles"))
        rec.tiles.push_back({t.at(0).get<std::string>(), t.at(1).get<Dim>(), t.at(2).get<Dim>()});

    const json& tables = m.at("tables");
    auto blob_of = [&](const char* name) { return slurp(dir + "/" + tables.at(name).at("file").get<std::string>()); };
    // A time column read back must hold cycles: finite, non-negative, whole, and no larger
    // than the writer could have written exactly. Casting anything else would be undefined
    // behaviour or a silently different run.
    auto cycles = [](const std::vector<double>& v) {
        std::vector<Cycle> out(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
            const double t = v[i];
            if (!std::isfinite(t) || t < 0.0 || std::floor(t) != t ||
                t > static_cast<double>(kMaxExactCycle))
                throw RecordError("record: a time column holds " + std::to_string(t) +
                                  ", which is not a cycle count");
            out[i] = static_cast<Cycle>(t);
        }
        return out;
    };
    {
        const json& t = tables.at("residency");
        const std::string b = blob_of("residency");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto tile = read_col<std::uint32_t>(t, b, "tile", "u32", n);
        const auto station = read_col<std::uint32_t>(t, b, "station", "u32", n);
        const auto t0 = cycles(read_col<double>(t, b, "t0", "f64", n));
        const auto t1 = cycles(read_col<double>(t, b, "t1", "f64", n));
        const auto flags = read_col<std::uint8_t>(t, b, "flags", "u8", n);
        std::vector<std::uint32_t> l3_tile(n, kNoSlot), slot(n, kNoSlot), bank(n, kNoSlot);
        if (version >= 5) {
            l3_tile = read_col<std::uint32_t>(t, b, "l3_tile", "u32", n);
            slot = read_col<std::uint32_t>(t, b, "slot", "u32", n);
            bank = read_col<std::uint32_t>(t, b, "bank", "u32", n);
        }
        for (std::size_t i = 0; i < n; ++i)
            rec.residency.push_back({tile[i], station[i], t0[i], t1[i], flags[i], l3_tile[i], slot[i], bank[i]});
    }
    {
        const json& t = tables.at("transit");
        const std::string b = blob_of("transit");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto tile = read_col<std::uint32_t>(t, b, "tile", "u32", n);
        const auto op = read_col<std::uint32_t>(t, b, "op", "u32", n);
        const auto hop = read_col<std::uint8_t>(t, b, "hop", "u8", n);
        const auto mover = read_col<std::uint8_t>(t, b, "mover", "u8", n);
        const auto lane = read_col<std::uint32_t>(t, b, "lane", "u32", n);
        const auto t0 = cycles(read_col<double>(t, b, "t0", "f64", n));
        const auto t1 = cycles(read_col<double>(t, b, "t1", "f64", n));
        const auto src = read_col<std::uint32_t>(t, b, "src", "u32", n);
        const auto dst = read_col<std::uint32_t>(t, b, "dst", "u32", n);
        for (std::size_t i = 0; i < n; ++i)
            rec.transits.push_back({tile[i], op[i], hop[i], mover[i], lane[i], t0[i], t1[i], src[i], dst[i]});
    }
    {
        const json& t = tables.at("compute");
        const std::string b = blob_of("compute");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto op = read_col<std::uint32_t>(t, b, "op", "u32", n);
        const auto station = read_col<std::uint32_t>(t, b, "station", "u32", n);
        const auto t0 = cycles(read_col<double>(t, b, "t0", "f64", n));
        const auto t1 = cycles(read_col<double>(t, b, "t1", "f64", n));
        for (std::size_t i = 0; i < n; ++i) rec.computes.push_back({op[i], station[i], t0[i], t1[i]});
    }
    {
        const json& t = tables.at("op_tiles");
        const std::string b = blob_of("op_tiles");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto kind = read_col<std::uint8_t>(t, b, "kind", "u8", n);
        const auto offset = read_col<std::uint32_t>(t, b, "offset", "u32", n + 1);
        if (offset[0] != 0) throw RecordError("record: op_tiles offsets must start at 0");
        for (std::size_t i = 0; i < n; ++i)
            if (offset[i] > offset[i + 1])
                throw RecordError("record: op_tiles offset " + std::to_string(i + 1) +
                                  " decreases; the op tile table is corrupt");
        const auto tile = read_col<std::uint32_t>(t, b, "tile", "u32", n ? offset[n] : 0);
        const auto written = read_col<std::uint8_t>(t, b, "written", "u8", n ? offset[n] : 0);
        for (std::size_t i = 0; i < n; ++i)
            rec.ops.push_back({kind[i],
                               std::vector<std::uint32_t>(tile.begin() + offset[i], tile.begin() + offset[i + 1]),
                               std::vector<std::uint8_t>(written.begin() + offset[i], written.begin() + offset[i + 1])});
    }
    if (version >= 6) {
        const json& t = tables.at("l2_residency");
        const std::string b = blob_of("l2_residency");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto tile = read_col<std::uint32_t>(t, b, "tile", "u32", n);
        const auto cf = read_col<std::uint32_t>(t, b, "cf", "u32", n);
        const auto slot = read_col<std::uint32_t>(t, b, "slot", "u32", n);
        const auto t0 = cycles(read_col<double>(t, b, "t0", "f64", n));
        const auto t1 = cycles(read_col<double>(t, b, "t1", "f64", n));
        const auto feeds = read_col<std::uint32_t>(t, b, "feeds", "u32", n);
        const auto partial = read_col_or<std::uint8_t>(t, b, "partial", "u8", n, 0);   // #455; older records: none
        const auto merges = read_col_or<std::uint32_t>(t, b, "merges", "u32", n, 0);
        const auto copy = read_col_or<std::uint8_t>(t, b, "copy", "u8", n, 0);   // #387; older records: none
        for (std::size_t i = 0; i < n; ++i)
            rec.l2_residency.push_back({tile[i], cf[i], slot[i], t0[i], t1[i], feeds[i], partial[i], merges[i], copy[i]});
    }
    if (version >= 6) {
        const json& t = tables.at("chain");
        const std::string b = blob_of("chain");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto tile = read_col<std::uint32_t>(t, b, "tile", "u32", n);
        const auto station = read_col<std::uint32_t>(t, b, "station", "u32", n);
        const auto rows = read_col<std::uint32_t>(t, b, "rows", "u32", n);
        const auto cols = read_col<std::uint32_t>(t, b, "cols", "u32", n);
        const auto calls = read_col<std::uint32_t>(t, b, "calls", "u32", n);
        const auto in0 = cycles(read_col<double>(t, b, "in0", "f64", n));
        const auto front = cycles(read_col<double>(t, b, "front", "f64", n));
        const auto in1 = cycles(read_col<double>(t, b, "in1", "f64", n));
        const auto last = cycles(read_col<double>(t, b, "last", "f64", n));
        const auto out1 = cycles(read_col<double>(t, b, "out1", "f64", n));
        const auto dataflow = read_col_or<std::uint8_t>(t, b, "dataflow", "u8", n, 1);   // #395; older: os
        const auto preload = read_col_or<std::uint32_t>(t, b, "preload", "u32", n, 0);
        const auto streamed = read_col_or<std::uint32_t>(t, b, "streamed", "u32", n, 0);
        for (std::size_t i = 0; i < n; ++i)
            rec.chains.push_back({tile[i], station[i], rows[i], cols[i], calls[i], in0[i], front[i], in1[i], last[i], out1[i],
                                  dataflow[i], preload[i], streamed[i]});
    }
    if (version == 7 && tables.contains("l1_residency")) {   // #962, optional
        const json& t = tables.at("l1_residency");
        const std::string b = blob_of("l1_residency");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto tile = read_col<std::uint32_t>(t, b, "tile", "u32", n);
        const auto node = read_col<std::uint32_t>(t, b, "node", "u32", n);
        const auto station = read_col<std::uint8_t>(t, b, "station", "u8", n);
        const auto lane = read_col<std::uint32_t>(t, b, "lane", "u32", n);
        const auto t0 = cycles(read_col<double>(t, b, "t0", "f64", n));
        const auto t1 = cycles(read_col<double>(t, b, "t1", "f64", n));
        const auto reads = read_col<std::uint32_t>(t, b, "reads", "u32", n);
        for (std::size_t i = 0; i < n; ++i) {
            (void)l1_station_name(station[i], lane[i]);   // refuses a station of no kind
            rec.l1_residency.push_back({tile[i], node[i], station[i], lane[i], t0[i], t1[i], reads[i]});
        }
    }
    // L-T2 (#286's first slice): the deployment's resources and the transaction table, both or neither, in a version-7
    // record only.
    if (m.contains("resources") != tables.contains("transaction") ||
        (m.value("level", "") == "L-T2" && !tables.contains("transaction")))
        throw RecordError("record: an L-T2 record needs both its resources and its transaction table");
    if (tables.contains("transaction")) {
        if (version != 7) throw RecordError("record: only a version-7 record carries L-T2's transactions");
        if (!m.at("resources").is_array()) throw RecordError("record: resources must be a list");
        for (const json& r : m.at("resources")) {
            Resource x{r.at("name").get<std::string>(), r.at("kind").get<std::string>(), r.at("node").get<std::uint32_t>(),
                       r.at("index").get<std::uint32_t>(), r.at("ports").get<std::uint32_t>()};
            if (x.ports == 0) throw RecordError("record: resource " + x.name + " has no ports");
            rec.resources.push_back(std::move(x));
        }
        const json& t = tables.at("transaction");
        const std::string b = blob_of("transaction");
        const std::size_t n = t.at("rows").get<std::size_t>();
        const auto resource = read_col<std::uint32_t>(t, b, "resource", "u32", n);
        const auto verb = read_col<std::uint8_t>(t, b, "verb", "u8", n);
        const auto op = read_col<std::uint32_t>(t, b, "op", "u32", n);
        const auto leg = read_col<std::uint8_t>(t, b, "leg", "u8", n);
        const auto tile = read_col<std::uint32_t>(t, b, "tile", "u32", n);
        const auto path = read_col<std::uint32_t>(t, b, "path", "u32", n);
        const auto hop = read_col<std::uint8_t>(t, b, "hop", "u8", n);
        const auto block = read_col<std::uint32_t>(t, b, "block", "u32", n);
        const auto blocks = read_col<std::uint32_t>(t, b, "blocks", "u32", n);
        const auto bytes = read_col<std::uint32_t>(t, b, "bytes", "u32", n);
        const auto side = read_col<std::uint8_t>(t, b, "side", "u8", n);
        const auto t0 = read_col<double>(t, b, "t0", "f64", n);
        const auto t1 = read_col<double>(t, b, "t1", "f64", n);
        const auto contended = read_col<double>(t, b, "contended", "f64", n);
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(t0[i]) || !std::isfinite(t1[i]) || !std::isfinite(contended[i]) || t0[i] < 0.0 || t1[i] < t0[i] ||
                contended[i] < 0.0 || t1[i] > static_cast<double>(rec.makespan) + kTxnSlack)
                throw RecordError("record: transaction " + std::to_string(i) + "'s interval [" + std::to_string(t0[i]) + ", " +
                                  std::to_string(t1[i]) + ") is not inside the run's [0, " + std::to_string(rec.makespan) + "]");
            if (verb[i] > static_cast<std::uint8_t>(csp::Verb::Push))
                throw RecordError("record: transaction " + std::to_string(i) + " has verb " + std::to_string(verb[i]));
            if (block[i] >= blocks[i])
                throw RecordError("record: transaction " + std::to_string(i) + " is block " + std::to_string(block[i]) + " of " +
                                  std::to_string(blocks[i]));
            rec.transactions.push_back({resource[i], verb[i], op[i], leg[i], tile[i], path[i], hop[i], block[i], blocks[i], bytes[i],
                                        side[i], t0[i], t1[i], contended[i]});
        }
    }
    // Every index points into its table, so a consumer (the occupancy sweep, the viewer) can
    // index without checking -- the checks are here, once, at the trust boundary.
    auto in = [](std::uint32_t i, std::size_t n, const char* what) {
        if (i >= n)
            throw RecordError(std::string("record: a ") + what + " index " + std::to_string(i) +
                              " is out of range (" + std::to_string(n) + ")");
    };
    for (const Residency& r : rec.residency) { in(r.tile, rec.tiles.size(), "tile"); in(r.station, rec.stations.size(), "station"); }
    // Version 5: every residency's slot is an address in its L3 station's capacity.
    if (rec.l3_banks > 0)
        for (const Residency& r : rec.residency)
            if (r.slot == kNoSlot || r.slot >= rec.stations[r.station].capacity)
                throw RecordError("record: a residency holds slot " + std::to_string(r.slot) + " of an L3 with " +
                                  std::to_string(rec.stations[r.station].capacity) + " slots");
    for (const Transit& x : rec.transits) {
        in(x.tile, rec.tiles.size(), "tile"); in(x.op, rec.ops.size(), "op");
        in(x.src, rec.stations.size(), "station"); in(x.dst, rec.stations.size(), "station");
    }
    for (const Compute& c : rec.computes) { in(c.op, rec.ops.size(), "op"); in(c.station, rec.stations.size(), "station"); }
    for (const Op& o : rec.ops) for (std::uint32_t t : o.tiles) in(t, rec.tiles.size(), "tile");
    for (const Transaction& x : rec.transactions) {
        in(x.resource, rec.resources.size(), "resource"); in(x.op, rec.ops.size(), "op"); in(x.tile, rec.tiles.size(), "tile");
    }
    // Version 6: every staged copy is in one of the program's L2 slots, in the L2 of a compute tile,
    // over an interval that is not inverted; every chain runs on a compute tile, its phases in order.
    std::size_t n_cf = 0;
    for (const Station& st : rec.stations) n_cf += st.kind == "cf";
    for (const L2Residency& r : rec.l2_residency) {
        in(r.tile, rec.tiles.size(), "tile");
        if (r.t0 > r.t1)
            throw RecordError("record: a staged copy's L2 interval [" + std::to_string(r.t0) + ", " +
                              std::to_string(r.t1) + ") is inverted");
        if (r.cf >= n_cf)
            throw RecordError("record: a staged copy is in the L2 of compute tile " + std::to_string(r.cf) + " of " +
                              std::to_string(n_cf));
        if (r.slot >= rec.l2_slots)
            throw RecordError("record: a staged copy holds L2 slot " + std::to_string(r.slot) + " of " +
                              std::to_string(rec.l2_slots));
    }
    // The L1 stations' holds (#962): a tile of the record's, an interval not inverted, on a node with an L1 station.
    std::size_t n_l1 = 0;
    for (const Station& st : rec.stations) n_l1 += st.kind == "l1" ? 1u : 0u;
    for (const L1Residency& r : rec.l1_residency) {
        in(r.tile, rec.tiles.size(), "tile");
        if (r.t0 > r.t1)
            throw RecordError("record: an L1 hold's interval [" + std::to_string(r.t0) + ", " + std::to_string(r.t1) +
                              ") is inverted");
        if (r.node >= n_l1)
            throw RecordError("record: an L1 hold is on node " + std::to_string(r.node) + ", of " + std::to_string(n_l1) +
                              " with an L1 station");
    }
    for (const Chain& c : rec.chains) {
        in(c.tile, rec.tiles.size(), "tile");
        in(c.station, rec.stations.size(), "station");
        if (rec.stations[c.station].kind != "cf")
            throw RecordError("record: a chain runs on " + rec.stations[c.station].name + ", not a compute tile");
        if (c.in0 > c.in1 || c.in1 > c.out1)
            throw RecordError("record: a chain's phases are out of order (in0 " + std::to_string(c.in0) + ", in1 " +
                              std::to_string(c.in1) + ", out1 " + std::to_string(c.out1) + ")");
    }
    return rec;
}

} // namespace sw::kpu::program::record
