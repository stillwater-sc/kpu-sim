// ============================================================================
// src/program/tile_flow_lod.cpp
// The level-of-detail pyramid over a tile-flow record (#286 step 3). See the header for the
// rows, the metrics and why every metric merges exactly.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#include <sw/kpu/program/record/tile_flow_lod.hpp>

#include <sw/kpu/program/hop.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>
#include <utility>

namespace sw::kpu::program::record {

namespace {
using json = nlohmann::ordered_json;
using Interval = std::pair<Cycle, Cycle>;

// One row's metrics at the base level, by an exact sweep: occupancy is a step function of
// time, constant between interval ends, so each constant segment adds level x overlap to every
// bin it crosses and raises that bin's peak to its level. Ends sort before starts at the same
// cycle -- the executor's order, in which completions return credits before ops fire -- and a
// zero-length interval occupies no time, matching peak_l3_occupancy().
void accumulate(const std::vector<Interval>& iv, std::uint32_t constant, Cycle makespan,
                Cycle width, std::uint64_t bins, double* occ, std::uint32_t* peak,
                std::uint32_t* starts) {
    auto bin_of = [&](Cycle t) { return std::min<std::uint64_t>(t / width, bins - 1); };
    for (const Interval& x : iv) ++starts[bin_of(x.first)];

    std::vector<std::pair<Cycle, int>> ev;
    for (const Interval& x : iv)
        if (x.second > x.first) {
            ev.emplace_back(x.first, +1);
            ev.emplace_back(x.second, -1);
        }
    std::sort(ev.begin(), ev.end());

    auto segment = [&](Cycle a, Cycle b, std::int64_t level) {
        if (b <= a || level <= 0) return;
        for (std::uint64_t bi = a / width; bi < bins && bi * width < b; ++bi) {
            const Cycle lo = std::max<Cycle>(a, bi * width), hi = std::min<Cycle>(b, (bi + 1) * width);
            occ[bi] += static_cast<double>(level) * static_cast<double>(hi - lo);
            peak[bi] = std::max<std::uint32_t>(peak[bi], static_cast<std::uint32_t>(level));
        }
    };
    std::int64_t cur = constant;
    Cycle prev = 0;
    // A zero-length run holds its foreign slots for no time, but peak_l3_occupancy() still
    // reports them, and the pyramid's peak has to agree with it.
    if (makespan == 0) peak[0] = std::max(peak[0], constant);
    for (std::size_t i = 0; i < ev.size();) {
        const Cycle t = ev[i].first;
        segment(prev, std::min(t, makespan), cur);
        while (i < ev.size() && ev[i].first == t) cur += ev[i++].second;
        prev = std::max(prev, std::min(t, makespan));
    }
    segment(prev, makespan, cur);
}

} // namespace

LodLevel merge_level(const LodLevel& c, std::size_t rows) {
    LodLevel p;
    p.k = c.k + 1;
    p.bins = (c.bins + 1) / 2;
    p.occ.assign(rows * p.bins, 0.0);
    p.peak.assign(rows * p.bins, 0);
    p.starts.assign(rows * p.bins, 0);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::uint64_t b = 0; b < c.bins; ++b) {
            const std::size_t from = r * c.bins + b, to = r * p.bins + b / 2;
            p.occ[to] += c.occ[from];
            p.peak[to] = std::max(p.peak[to], c.peak[from]);
            p.starts[to] += c.starts[from];
        }
    return p;
}

Lod build_lod_rows(std::vector<LodRow> rows, const std::vector<std::vector<Interval>>& intervals,
                   const std::vector<std::uint32_t>& constants, Cycle makespan,
                   std::uint64_t max_base_bins) {
    if (max_base_bins == 0) throw RecordError("lod: max_base_bins must be positive");
    if (intervals.size() != rows.size() || constants.size() != rows.size())
        throw RecordError("lod: one interval list and one constant per row");
    Lod lod;
    lod.rows = std::move(rows);

    unsigned k = 0;
    auto bins_at = [&](unsigned kk) {
        const Cycle w = Cycle{1} << kk;
        return std::max<std::uint64_t>(1, (makespan + w - 1) / w);
    };
    while (bins_at(k) > max_base_bins) ++k;
    LodLevel base;
    base.k = k;
    base.bins = bins_at(k);
    const std::size_t n = lod.rows.size();
    base.occ.assign(n * base.bins, 0.0);
    base.peak.assign(n * base.bins, 0);
    base.starts.assign(n * base.bins, 0);
    const Cycle width = Cycle{1} << k;
    for (std::size_t r = 0; r < n; ++r)
        accumulate(intervals[r], constants[r], makespan, width, base.bins,
                   base.occ.data() + r * base.bins, base.peak.data() + r * base.bins,
                   base.starts.data() + r * base.bins);
    lod.levels.push_back(std::move(base));
    while (lod.levels.back().bins > 1) lod.levels.push_back(merge_level(lod.levels.back(), n));
    return lod;
}

// Which compute tile's L2 the station `s` is: its place among the L2 stations.
static std::uint32_t l2_index(const TileFlowRecord& rec, std::size_t s) {
    std::uint32_t k = 0;
    for (std::size_t i = 0; i < s; ++i)
        if (rec.stations[i].kind == "l2") ++k;
    return k;
}

// Which node's station of its kind the station `s` is: its place among the stations of its kind (#962's L1).
static std::uint32_t kind_index(const TileFlowRecord& rec, std::size_t s) {
    std::uint32_t k = 0;
    for (std::size_t i = 0; i < s; ++i)
        if (rec.stations[i].kind == rec.stations[s].kind) ++k;
    return k;
}

Lod build_lod(const TileFlowRecord& rec, std::uint64_t max_base_bins) {
    std::vector<LodRow> rows;
    for (const Station& s : rec.stations)
        rows.push_back({s.name, s.kind, s.capacity, s.modelled});
    for (const MoverPool& m : rec.movers)
        rows.push_back({"mover:" + m.name, "mover", m.lanes, true});

    std::vector<std::vector<Interval>> iv(rows.size());
    std::vector<std::uint32_t> constant(rows.size(), 0);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (r < rec.stations.size()) {
            const std::string& kind = rec.stations[r].kind;
            if (kind == "l3") {
                for (const Residency& x : rec.residency)
                    if (x.station == r) iv[r].emplace_back(x.t0, x.t1);
                constant[r] = static_cast<std::uint32_t>(rec.foreign_slots);
            } else if (kind == "cf") {
                for (const Compute& c : rec.computes)
                    if (c.station == r) iv[r].emplace_back(c.t0, c.t1);
            } else if (kind == "l2" && rec.l2_slots > 0) {    // version 6: the staged copies
                // The k-th L2 station is compute tile k's L2 (a flat record has one, compute tile 0's;
                // a csp 2 record, version 7, one per node).
                // Version 7: one L2 station per node, each its compute tile's. Before, one pooled station holds all.
                const bool per_node = rec.op_space == "csp2-actions";
                const std::uint32_t cf = l2_index(rec, r);
                for (const L2Residency& x : rec.l2_residency)
                    if (!per_node || x.cf == cf) iv[r].emplace_back(x.t0, x.t1);
            } else if (kind == "l1") {   // #962: the stations a program names on the node, the k-th L1 node k's
                const std::uint32_t node = kind_index(rec, r);
                for (const L1Residency& x : rec.l1_residency)
                    if (x.node == node) iv[r].emplace_back(x.t0, x.t1);
            }
        } else {
            const std::string& pool = rec.movers[r - rec.stations.size()].name;
            for (const Transit& t : rec.transits)
                if (to_string(static_cast<Mover>(t.mover)) == pool) iv[r].emplace_back(t.t0, t.t1);
        }
    }
    // Version 5: one row per L3 slot, capacity 1, after every station and mover row (so no
    // existing row moves). A slot is an address in the program's L3; its row is the residencies
    // placed there.
    if (rec.l3_banks > 0) {
        for (std::size_t s = 0; s < rec.stations.size(); ++s) {
            if (rec.stations[s].kind != "l3") continue;
            for (std::uint64_t slot = 0; slot < rec.stations[s].capacity; ++slot) {
                rows.push_back({rec.stations[s].name + "/slot[" + std::to_string(slot) + "]", "l3_slot", 1, true});
                iv.emplace_back();
                constant.push_back(0);
                for (const Residency& x : rec.residency)
                    if (x.station == s && x.slot == slot) iv.back().emplace_back(x.t0, x.t1);
            }
        }
    }
    // Version 6: one row per L2 slot, capacity 1, the staged copies placed there; then two rows per
    // compute tile, its chains' operand streams [in0, in1) and their results leaving [in1, out1).
    // Results overlap the next chain's operands, which is the fabric (plan §3.1); the out row can
    // reach 2 where a short chain's results overtake into the previous one's link wait.
    if (rec.phases) {
        for (std::size_t s = 0; s < rec.stations.size(); ++s) {
            if (rec.stations[s].kind != "l2") continue;
            const bool per_node = rec.op_space == "csp2-actions";
            const std::uint32_t cf = l2_index(rec, s);
            // Version 7: the station's own slots, none included; an older record's pooled L2 has the program's.
            const std::uint64_t slots = per_node ? rec.stations[s].capacity : rec.l2_slots;
            for (std::uint32_t slot = 0; slot < slots; ++slot) {
                rows.push_back({rec.stations[s].name + "/slot[" + std::to_string(slot) + "]", "l2_slot", 1, true});
                iv.emplace_back();
                constant.push_back(0);
                for (const L2Residency& x : rec.l2_residency)
                    if ((!per_node || x.cf == cf) && x.slot == slot) iv.back().emplace_back(x.t0, x.t1);
            }
        }
        for (std::size_t s = 0; s < rec.stations.size(); ++s) {
            if (rec.stations[s].kind != "cf") continue;
            for (const char* phase : {"in", "out"}) {
                const bool in = phase[0] == 'i';
                rows.push_back({rec.stations[s].name + "/" + phase, in ? "cf_in" : "cf_out", 1, true});
                iv.emplace_back();
                constant.push_back(0);
                for (const Chain& c : rec.chains)
                    if (c.station == s) iv.back().emplace_back(in ? c.in0 : c.in1, in ? c.in1 : c.out1);
            }
        }
    }
    // #962: one row per L1 station a program names, after every other row (so no existing row moves): a lane's
    // vector from its stream to its pass, a receiver's tile from its call to its collect; A lanes, then B lanes, then
    // the receivers, per node.
    {
        std::map<std::tuple<std::uint32_t, std::uint8_t, std::uint32_t>, std::vector<Interval>> by;
        for (const L1Residency& x : rec.l1_residency) by[{x.node, x.station, x.lane}].emplace_back(x.t0, x.t1);
        for (auto& [key, ivs] : by) {
            const auto [node, station, lane] = key;
            std::size_t s = rec.stations.size();
            for (std::size_t i = 0; i < rec.stations.size(); ++i)
                if (rec.stations[i].kind == "l1" && kind_index(rec, i) == node) s = i;
            if (s == rec.stations.size())
                throw RecordError("lod: an L1 residency on node " + std::to_string(node) + ", which has no L1 station");
            rows.push_back({rec.stations[s].name + "/" + l1_station_name(station, lane),
                            station <= 2 ? "l1_lane" : "l1_receiver", 1, true});
            iv.push_back(std::move(ivs));
            constant.push_back(0);
        }
    }
    return build_lod_rows(std::move(rows), iv, constant, rec.makespan, max_base_bins);
}

// ---- files -------------------------------------------------------------------
namespace {
template <class T> std::size_t append(std::string& blob, const std::vector<T>& v) {
    while (blob.size() % 8) blob.push_back('\0');
    const std::size_t off = blob.size();
    blob.resize(off + v.size() * sizeof(T));
    if (!v.empty()) std::memcpy(blob.data() + off, v.data(), v.size() * sizeof(T));
    return off;
}

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw RecordError("lod: cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

template <class T> std::vector<T> take(const std::string& blob, std::size_t off, std::size_t n) {
    if (off > blob.size() || n > (blob.size() - off) / sizeof(T))
        throw RecordError("lod: a column runs past the end of lod.bin");
    std::vector<T> v(n);
    if (n) std::memcpy(v.data(), blob.data() + off, n * sizeof(T));
    return v;
}
} // namespace

void write_lod(const Lod& lod, const std::string& dir) {
    std::string blob;
    json m = json::object();
    m["format"] = "kpu-tflow-lod";
    m["version"] = 1;
    json rows = json::array();
    for (const LodRow& r : lod.rows)
        rows.push_back(json{{"name", r.name}, {"kind", r.kind}, {"capacity", r.capacity}, {"modelled", r.modelled}});
    m["rows"] = rows;
    m["metrics"] = json{{"occ", "f64 occupancy x cycles; merges by sum"},
                        {"peak", "u32 max occupancy in the bin; merges by max"},
                        {"starts", "u32 intervals beginning in the bin; merges by sum"}};
    json levels = json::array();
    for (const LodLevel& l : lod.levels) {
        json o = json{{"k", l.k}, {"bins", l.bins}};
        o["occ"] = append(blob, l.occ);
        o["peak"] = append(blob, l.peak);
        o["starts"] = append(blob, l.starts);
        levels.push_back(o);
    }
    m["file"] = "lod.bin";
    m["levels"] = levels;
    std::ofstream bin(dir + "/lod.bin", std::ios::binary);
    bin << blob;
    std::ofstream js(dir + "/lod.json", std::ios::binary);
    js << m.dump(1) << "\n";
    if (!bin || !js) throw RecordError("lod: cannot write " + dir + "/lod.{json,bin}");
}

Lod read_lod(const std::string& dir) {
    json m;
    try {
        m = json::parse(slurp(dir + "/lod.json"));
    } catch (const nlohmann::json::parse_error& e) {
        throw RecordError(std::string("lod: lod.json is not valid JSON: ") + e.what());
    }
    if (m.value("format", "") != "kpu-tflow-lod" || m.value("version", 0) != 1)
        throw RecordError("lod: not a version-1 kpu-tflow-lod file");
    Lod lod;
    for (const json& r : m.at("rows"))
        lod.rows.push_back({r.at("name").get<std::string>(), r.at("kind").get<std::string>(),
                            r.at("capacity").get<std::uint64_t>(), r.at("modelled").get<bool>()});
    const std::string blob = slurp(dir + "/" + m.at("file").get<std::string>());
    for (const json& l : m.at("levels")) {
        LodLevel x;
        x.k = l.at("k").get<unsigned>();
        x.bins = l.at("bins").get<std::uint64_t>();
        // Checked before the multiply: a hostile bin count must be refused, not wrap around
        // into a small allocation that the column reads then overrun.
        if (x.bins == 0) throw RecordError("lod: a level declares zero bins");
        if (!lod.rows.empty() && x.bins > std::numeric_limits<std::size_t>::max() / lod.rows.size())
            throw RecordError("lod: a level declares " + std::to_string(x.bins) +
                              " bins, more than any file could hold");
        const std::size_t n = lod.rows.size() * static_cast<std::size_t>(x.bins);
        x.occ = take<double>(blob, l.at("occ").get<std::size_t>(), n);
        x.peak = take<std::uint32_t>(blob, l.at("peak").get<std::size_t>(), n);
        x.starts = take<std::uint32_t>(blob, l.at("starts").get<std::size_t>(), n);
        lod.levels.push_back(std::move(x));
    }
    return lod;
}

} // namespace sw::kpu::program::record
