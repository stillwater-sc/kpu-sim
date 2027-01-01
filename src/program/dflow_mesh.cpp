// ============================================================================
// src/program/dflow_mesh.cpp
// The shared tile-flow record's version 8 for programs bound to a mesh: its writer and reader (and version 7's reader)
// (include/sw/kpu/program/record/dflow_mesh.hpp; docs/plans/dflow-v7-level2.md).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/record/dflow_mesh.hpp>
#include <sw/kpu/program/record/columnar.hpp>
#include <sw/kpu/program/record/domain_flow_record.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <map>
#include <utility>

namespace sw::kpu::program::record {

using namespace columnar;
using L2R = DflowMeshRecord;

namespace {

// An element in its operand's number system, little-endian (§2.7, as version 6's payload). In memory an
// element is a 32-bit word (numeric.hpp): fp32's float, another system's bit pattern zero-extended; the
// bundle keeps its low bytes, its operand's width (dflow_element_bytes), and reads them back zero-extended.
void put_element(std::vector<std::uint8_t>& out, const std::string& type, float word) {
    const std::uint32_t w = dflow_element_bytes(type);
    std::uint32_t bits;
    std::memcpy(&bits, &word, sizeof bits);
    for (std::uint32_t b = 0; b < w; ++b) out.push_back(static_cast<std::uint8_t>(bits >> (8 * b)));
}
float get_element(const std::uint8_t* p, const std::string& type) {
    const std::uint32_t w = dflow_element_bytes(type);
    std::uint32_t bits = 0;
    for (std::uint32_t b = 0; b < w; ++b) bits |= std::uint32_t(p[b]) << (8 * b);
    float word;
    std::memcpy(&word, &bits, sizeof word);
    return word;
}

// The record as the format requires it: every reference in range, every event's span ordered.
void validate(const L2R& r) {
    const auto bad = [](const std::string& what) { throw RecordError("record: a .dflow record of a mesh program: " + what); };
    for (const auto& t : r.tiles)
        if (t.operand >= r.operands.size()) bad("a tile of operand " + std::to_string(t.operand));
    // The lists the record declares: its own, read back, or the current ones, written. Never past the current lists,
    // which a writer emits whatever a record declares (CodeRabbit on #968).
    const std::size_t kinds = std::min(r.declared_step_kinds.value_or(dflow7_step_kinds().size()), dflow7_step_kinds().size());
    const std::size_t procs = std::min(r.declared_processes.value_or(dflow7_processes().size()), dflow7_processes().size());
    for (const auto& pl : r.preloads)   // #1057
        if (pl.tile >= r.tiles.size()) bad("a preload of tile " + std::to_string(pl.tile));
    for (const auto& s : r.steps) {
        if (s.kind >= kinds || s.process >= procs) bad("a step's kind or process");
        if (s.tile != L2R::kNone32 && s.tile >= r.tiles.size()) bad("a step of tile " + std::to_string(s.tile));
    }
    for (std::size_t i = 0; i < r.events.size(); ++i) {
        const auto& e = r.events[i];
        const std::string at = "event " + std::to_string(i);
        if (e.kind >= dflow7_event_kinds().size()) bad(at + "'s kind " + std::to_string(e.kind));
        if (e.lane >= r.lanes.size()) bad(at + "'s lane " + std::to_string(e.lane) + ", past the lanes");
        if (e.tile != L2R::kNone32 && e.tile >= r.tiles.size()) bad(at + "'s tile");
        if (e.action != L2R::kNone64 && e.action >= r.steps.size()) bad(at + "'s action");
        if (e.parent != L2R::kNone64 && e.parent >= r.events.size()) bad(at + "'s parent");
        if (e.process != L2R::kNone8 && e.process >= procs) bad(at + "'s process");
        for (const std::uint8_t l : {e.src, e.dst})
            if (l != L2R::kNone8 && l >= dflow7_layers().size()) bad(at + "'s layer");
        if (e.end < e.cycle) bad(at + " ends before it starts");
    }
    if (!r.values && (!r.snapshots.empty() || !r.elements.empty())) bad("snapshots without `values`");
    if (!r.causes_recorded && !r.causes.empty()) bad("causes from a level that says it records none");
    for (std::size_t i = 0; i < r.causes.size(); ++i) {
        const auto& c = r.causes[i];
        const std::string at = "cause " + std::to_string(i);
        if (c.from >= r.events.size() || c.to >= r.events.size()) bad(at + " names an event past the events");
        if (c.from == c.to) bad(at + " is an event's own cause");
        if (c.kind >= dflow8_cause_kinds().size()) bad(at + "'s kind " + std::to_string(c.kind));
        if (c.gate >= dflow8_gates().size()) bad(at + "'s gate " + std::to_string(c.gate));
        if (c.last > 1) bad(at + "'s last is " + std::to_string(c.last));
        // `last` says the gate opened in the clock its waiter started: it is that, both ways (CodeRabbit on #1029).
        if ((c.last == 1) != (c.at == r.events[c.to].cycle))
            bad(at + "'s last is " + std::to_string(c.last) + ", but it opened at " + std::to_string(c.at) +
                " and its event started at " + std::to_string(r.events[c.to].cycle));
    }
    if (!r.residencies_recorded && !r.residencies.empty()) bad("residencies from a level that says it records none");
    {
        // Each slot holds one tile at a time: a pool's residencies of one slot, by arrival, each freed before the next.
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::size_t>> by_slot;
        for (std::size_t i = 0; i < r.residencies.size(); ++i) {
            const auto& x = r.residencies[i];
            const std::string at = "residency " + std::to_string(i);
            if (x.lane >= r.lanes.size()) bad(at + "'s lane " + std::to_string(x.lane) + ", past the lanes");
            if (x.tile != L2R::kNone32 && x.tile >= r.tiles.size()) bad(at + "'s tile");
            if (x.layer >= dflow7_layers().size() || (dflow7_layers()[x.layer] != "l3" && dflow7_layers()[x.layer] != "l2"))
                bad(at + "'s layer is not l3 or l2");
            if (x.writer != L2R::kNone64 && x.writer >= r.events.size()) bad(at + "'s writer is past the events");
            if (x.reader != L2R::kNone64 && x.reader >= r.events.size()) bad(at + "'s reader is past the events");
            if ((x.ready != L2R::kNone64 && x.ready < x.arrive) || (x.release != L2R::kNone64 && x.release < x.arrive) ||
                (x.ready != L2R::kNone64 && x.release != L2R::kNone64 && x.release < x.ready))
                bad(at + " is ready or released before it arrived, or released before it was ready");
            by_slot[{x.lane, x.slot}].push_back(i);
        }
        for (auto& [key, rows] : by_slot) {
            std::stable_sort(rows.begin(), rows.end(),
                             [&](std::size_t a, std::size_t b) { return r.residencies[a].arrive < r.residencies[b].arrive; });
            for (std::size_t k = 1; k < rows.size(); ++k) {
                const auto& prev = r.residencies[rows[k - 1]];
                if (prev.release > r.residencies[rows[k]].arrive)   // none (held to the end) is the largest
                    bad("residency " + std::to_string(rows[k]) + " arrives in slot " + std::to_string(key.second) +
                        " of lane " + std::to_string(key.first) + " while residency " + std::to_string(rows[k - 1]) +
                        " holds it");
            }
        }
    }
    for (std::size_t i = 0; i < r.snapshots.size(); ++i) {
        const auto& s = r.snapshots[i];
        const std::string at = "snapshot " + std::to_string(i);
        if (s.tile >= r.tiles.size()) bad(at + "'s tile");
        if (s.step != L2R::kNone64 && s.step >= r.steps.size()) bad(at + "'s step");
        if (s.layer != L2R::kNone8 && s.layer >= dflow7_layers().size()) bad(at + "'s layer");
        const std::uint64_t n = std::uint64_t(s.rows) * s.cols;
        if (s.first > r.elements.size() || n > r.elements.size() - s.first) bad(at + " runs past the elements");
        // #713's local review: a snapshot is its whole tile, an edge tile's reduced shape included.
        if (s.tile < r.tiles.size() && r.tiles[s.tile].operand < r.operands.size()) {
            const auto& t = r.tiles[s.tile];
            const auto& o = r.operands[t.operand];
            const std::uint64_t r0 = std::uint64_t(t.ti) * o.tile_rows, c0 = std::uint64_t(t.tj) * o.tile_cols;
            if (o.tile_rows == 0 || o.tile_cols == 0 || r0 >= o.rows || c0 >= o.cols) {
                bad(at + "'s tile lies outside its operand");
            } else {
                const std::uint64_t h = std::min<std::uint64_t>(o.tile_rows, o.rows - r0), w = std::min<std::uint64_t>(o.tile_cols, o.cols - c0);
                if (s.rows != h || s.cols != w)
                    bad(at + " is " + std::to_string(s.rows) + "x" + std::to_string(s.cols) + ", its tile " + std::to_string(h) + "x" +
                        std::to_string(w));
            }
        }
    }
}

}  // namespace

void write_dflow_mesh(const L2R& r, const std::string& dir) {
    if (!little_endian()) throw RecordError("record: the .dflow writer assumes a little-endian host");
    validate(r);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) throw RecordError("record: cannot create " + dir + ": " + ec.message());

    json m = json::object();
    m["format"] = "kpu-dflow";
    m["version"] = kDflowMeshVersion;
    m["level"] = r.level;
    m["producer"] = r.producer;
    m["run_id"] = r.run_id;
    m["program"] = json{{"form", "dcsp"}, {"name", r.program_name}, {"text", r.program_text}};
    m["layers"] = dflow7_layers();
    m["event_kinds"] = dflow7_event_kinds();
    m["processes"] = dflow7_processes();
    m["step_kinds"] = dflow7_step_kinds();
    json clocks = json::array();
    for (const auto& c : r.clocks) clocks.push_back(json{{"name", c.name}, {"period_ps", c.period_ps}});
    m["time"] = json{{"unit", "ps"}, {"clocks", clocks}, {"end_ps", r.end_ps}};
    json ops = json::array();
    for (const auto& o : r.operands)
        ops.push_back(json{{"name", o.name}, {"element", o.type}, {"io", o.io}, {"rows", o.rows}, {"cols", o.cols},
                           {"tile_rows", o.tile_rows}, {"tile_cols", o.tile_cols}});
    m["operands"] = ops;
    json lanes = json::array();
    for (const auto& l : r.lanes) lanes.push_back(json{{"block", l.block}});
    m["lanes"] = lanes;
    m["structure"] = r.structure_digest.empty() ? json(nullptr) : json{{"digest", r.structure_digest}};
    m["causes"] = r.causes_recorded;
    if (!r.preloads.empty()) {   // #1057: optional, so a record without preloads is byte for byte what it was
        json pls = json::array();
        for (const auto& pl : r.preloads) pls.push_back({{"tile", pl.tile}, {"node", pl.node}, {"slot", pl.slot}, {"reads", pl.reads}});
        m["preloads"] = pls;
    }
    m["cause_kinds"] = dflow8_cause_kinds();
    m["gates"] = dflow8_gates();

    json tables = json::object();
    {
        Table t;
        t.file = "tiles.bin";
        t.rows = r.tiles.size();
        std::vector<std::uint32_t> op, ti, tj;
        for (const auto& x : r.tiles) {
            op.push_back(x.operand);
            ti.push_back(x.ti);
            tj.push_back(x.tj);
        }
        t.put("operand", "u32", op);
        t.put("ti", "u32", ti);
        t.put("tj", "u32", tj);
        tables["tiles"] = write_table(t, dir);
    }
    {
        Table t;
        t.file = "steps.bin";
        t.rows = r.steps.size();
        std::vector<std::uint8_t> kind, proc;
        std::vector<std::uint32_t> node, tile, line;
        for (const auto& s : r.steps) {
            kind.push_back(s.kind);
            proc.push_back(s.process);
            node.push_back(s.node);
            tile.push_back(s.tile);
            line.push_back(s.line);
        }
        t.put("kind", "u8", kind);
        t.put("process", "u8", proc);
        t.put("node", "u32", node);
        t.put("tile", "u32", tile);
        t.put("line", "u32", line);
        tables["steps"] = write_table(t, dir);
    }
    {
        Table t;
        t.file = "events.bin";
        t.rows = r.events.size();
        std::vector<std::uint64_t> id, parent, action, src_addr, dst_addr, cycle, end;
        std::vector<std::uint32_t> tile, lane, row, beat;
        std::vector<std::uint8_t> kind, proc, src, dst;
        for (std::size_t i = 0; i < r.events.size(); ++i) {
            const auto& e = r.events[i];
            id.push_back(i);
            parent.push_back(e.parent);
            action.push_back(e.action);
            src_addr.push_back(e.src_addr);
            dst_addr.push_back(e.dst_addr);
            cycle.push_back(e.cycle);
            end.push_back(e.end);
            tile.push_back(e.tile);
            lane.push_back(e.lane);
            row.push_back(e.row);
            beat.push_back(e.beat);
            kind.push_back(e.kind);
            proc.push_back(e.process);
            src.push_back(e.src);
            dst.push_back(e.dst);
        }
        t.put("id", "u64", id);
        t.put("parent", "u64", parent);
        t.put("action", "u64", action);
        t.put("src_addr", "u64", src_addr);
        t.put("dst_addr", "u64", dst_addr);
        t.put("tile", "u32", tile);
        t.put("lane", "u32", lane);
        t.put("row", "u32", row);
        t.put("beat", "u32", beat);
        t.put("kind", "u8", kind);
        t.put("process", "u8", proc);
        t.put("src", "u8", src);
        t.put("dst", "u8", dst);
        t.put("cycle", "u64", cycle);
        t.put("end", "u64", end);
        tables["events"] = write_table(t, dir);
    }
    {
        Table t;
        t.file = "causes.bin";
        t.rows = r.causes.size();
        std::vector<std::uint64_t> from, to, at;
        std::vector<std::uint8_t> kind, gate, last;
        for (const auto& c : r.causes) {
            from.push_back(c.from);
            to.push_back(c.to);
            kind.push_back(c.kind);
            gate.push_back(c.gate);
            last.push_back(c.last);
            at.push_back(c.at);
        }
        t.put("from", "u64", from);
        t.put("to", "u64", to);
        t.put("kind", "u8", kind);
        t.put("gate", "u8", gate);
        t.put("last", "u8", last);
        t.put("at", "u64", at);
        tables["causes"] = write_table(t, dir);
    }
    if (r.residencies_recorded) {
        m["residencies"] = true;
        Table t;
        t.file = "residencies.bin";
        t.rows = r.residencies.size();
        std::vector<std::uint32_t> lane, slot, tile;
        std::vector<std::uint8_t> layer;
        std::vector<std::uint64_t> arrive, ready, release, writer, reader;
        for (const auto& x : r.residencies) {
            lane.push_back(x.lane);
            slot.push_back(x.slot);
            tile.push_back(x.tile);
            layer.push_back(x.layer);
            arrive.push_back(x.arrive);
            ready.push_back(x.ready);
            release.push_back(x.release);
            writer.push_back(x.writer);
            reader.push_back(x.reader);
        }
        t.put("lane", "u32", lane);
        t.put("slot", "u32", slot);
        t.put("tile", "u32", tile);
        t.put("layer", "u8", layer);
        t.put("arrive", "u64", arrive);
        t.put("ready", "u64", ready);
        t.put("release", "u64", release);
        t.put("writer", "u64", writer);
        t.put("reader", "u64", reader);
        tables["residencies"] = write_table(t, dir);
    }
    if (r.values) {
        m["values"] = json{{"format", "per-operand"}, {"expected", false},   // L-B is the oracle: its values are the expected ones
                           {"cut_at", r.values_cut_at ? json(*r.values_cut_at) : json(nullptr)}};
        std::vector<std::uint8_t> payload;
        std::vector<std::uint64_t> step, first;
        std::vector<std::uint32_t> tile, height, width, node, slot;
        std::vector<std::uint8_t> role, layer;
        for (const auto& s : r.snapshots) {
            const std::string& type = r.operands.at(r.tiles.at(s.tile).operand).type;
            step.push_back(s.step);
            first.push_back(payload.size());
            for (std::uint64_t e = 0; e < std::uint64_t(s.rows) * s.cols; ++e) put_element(payload, type, r.elements[s.first + e]);
            tile.push_back(s.tile);
            height.push_back(s.rows);
            width.push_back(s.cols);
            role.push_back(0);
            layer.push_back(s.layer);
            node.push_back(s.node);
            slot.push_back(s.slot);
        }
        Table t;
        t.file = "snapshots.bin";
        t.rows = r.snapshots.size();
        t.put("step", "u64", step);
        t.put("first", "u64", first);
        t.put("tile", "u32", tile);
        t.put("height", "u32", height);
        t.put("width", "u32", width);
        t.put("role", "u8", role);
        t.put("layer", "u8", layer);
        t.put("node", "u32", node);
        t.put("slot", "u32", slot);
        tables["snapshots"] = write_table(t, dir);
        Table e;
        e.file = "elements.bin";
        e.rows = payload.size();
        e.put("b", "u8", payload);
        tables["elements"] = write_table(e, dir);
    }
    m["tables"] = tables;
    std::ofstream out(dir + "/manifest.json");
    if (!out) throw RecordError("record: cannot write " + dir + "/manifest.json");
    out << m.dump(2);
    out.close();
    if (!out) throw RecordError("record: writing " + dir + "/manifest.json failed");
}

L2R read_dflow_mesh(const std::string& dir) {
    json m;
    try {
        m = json::parse(slurp(dir + "/manifest.json"));
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json is not JSON: " + e.what());
    }
    L2R r;
    try {
        if (m.value("format", std::string{}) != "kpu-dflow") throw RecordError("record: " + dir + " is not a kpu-dflow bundle");
        const std::uint32_t version = m.value("version", 0u);
        if ((version != 7 && version != kDflowMeshVersion) || m.at("program").value("form", std::string{}) != "dcsp")
            throw RecordError("record: " + dir + " is not a .dflow version 7 or 8 record of a mesh (dcsp) program");
        r.version = version;
        for (const char* list : {"layers", "event_kinds", "processes", "step_kinds"}) {
            const auto& want = std::string(list) == "layers"        ? dflow7_layers()
                               : std::string(list) == "event_kinds" ? dflow7_event_kinds()
                               : std::string(list) == "processes"   ? dflow7_processes()
                                                                    : dflow7_step_kinds();
            const auto got = m.at(list).get<std::vector<std::string>>();
            // A record written before #962 names no stream, collect or Combiner: its lists are those before them.
            const bool before = std::string(list) == "processes"    ? got == dflow7_processes_before_l1()
                              : std::string(list) == "step_kinds"   ? got == dflow7_step_kinds_before_l1()
                                                                    : false;
            if (got != want && !before)
                throw RecordError("record: " + dir + ": its " + list + " are not version 7's");
            if (std::string(list) == "processes") r.declared_processes = got.size();
            if (std::string(list) == "step_kinds") r.declared_step_kinds = got.size();
        }
        r.level = m.at("level");
        r.producer = m.at("producer");
        r.run_id = m.at("run_id");
        r.program_name = m.at("program").at("name");
        r.program_text = m.at("program").at("text");
        const json& time = m.at("time");
        if (time.at("unit") != "ps") throw RecordError("record: " + dir + ": a mesh program's record keeps its time in ps");
        for (const json& c : time.at("clocks")) r.clocks.push_back({c.at("name"), c.at("period_ps")});
        r.end_ps = time.at("end_ps");
        for (const json& o : m.at("operands"))
            r.operands.push_back({o.at("name"), o.at("element"), o.at("io"), o.at("rows"), o.at("cols"), o.at("tile_rows"),
                                  o.at("tile_cols")});
        for (const json& l : m.at("lanes")) r.lanes.push_back({l.at("block")});
        if (!m.at("structure").is_null()) r.structure_digest = m.at("structure").at("digest");
        const json& tables = m.at("tables");
        const auto table = [&](const char* name) {
            const json& t = tables.at(name);
            return std::pair<const json&, std::string>(t, slurp(dir + "/" + t.at("file").get<std::string>()));
        };
        {
            auto [t, blob] = table("tiles");
            const std::size_t n = t.at("rows");
            const auto op = read_col<std::uint32_t>(t, blob, "operand", "u32", n);
            const auto ti = read_col<std::uint32_t>(t, blob, "ti", "u32", n);
            const auto tj = read_col<std::uint32_t>(t, blob, "tj", "u32", n);
            for (std::size_t i = 0; i < n; ++i) r.tiles.push_back({op[i], ti[i], tj[i]});
        }
        {
            auto [t, blob] = table("steps");
            const std::size_t n = t.at("rows");
            const auto kind = read_col<std::uint8_t>(t, blob, "kind", "u8", n);
            const auto proc = read_col<std::uint8_t>(t, blob, "process", "u8", n);
            const auto node = read_col<std::uint32_t>(t, blob, "node", "u32", n);
            const auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
            const auto line = read_col<std::uint32_t>(t, blob, "line", "u32", n);
            for (std::size_t i = 0; i < n; ++i) r.steps.push_back({kind[i], proc[i], node[i], tile[i], line[i]});
        }
        {
            auto [t, blob] = table("events");
            const std::size_t n = t.at("rows");
            const auto u64 = [&](const char* c) { return read_col<std::uint64_t>(t, blob, c, "u64", n); };
            const auto u32 = [&](const char* c) { return read_col<std::uint32_t>(t, blob, c, "u32", n); };
            const auto u8 = [&](const char* c) { return read_col<std::uint8_t>(t, blob, c, "u8", n); };
            const auto id = u64("id"), parent = u64("parent"), action = u64("action"), sa = u64("src_addr"),
                       da = u64("dst_addr"), cycle = u64("cycle"), end = u64("end");
            const auto tile = u32("tile"), lane = u32("lane"), row = u32("row"), beat = u32("beat");
            const auto kind = u8("kind"), proc = u8("process"), src = u8("src"), dst = u8("dst");
            for (std::size_t i = 0; i < n; ++i) {
                if (id[i] != i) throw RecordError("record: " + dir + ": event row " + std::to_string(i) + " has id " + std::to_string(id[i]));
                L2R::Event e;
                e.parent = parent[i];
                e.action = action[i];
                e.src_addr = sa[i];
                e.dst_addr = da[i];
                e.tile = tile[i];
                e.lane = lane[i];
                e.row = row[i];
                e.beat = beat[i];
                e.kind = kind[i];
                e.process = proc[i];
                e.src = src[i];
                e.dst = dst[i];
                e.cycle = cycle[i];
                e.end = end[i];
                r.events.push_back(e);
            }
        }
        if (version >= 8) {   // the causes: version 8's lists verbatim, and its table
            const auto gates = m.at("gates").get<std::vector<std::string>>();
            if (m.at("cause_kinds").get<std::vector<std::string>>() != dflow8_cause_kinds() || !dflow8_gates_known(gates))
                throw RecordError("record: " + dir + ": its cause_kinds or gates are not version 8's");
            if (!m.at("causes").is_boolean()) throw RecordError("record: " + dir + ": `causes` is not a boolean");
            r.causes_recorded = m.at("causes").get<bool>();
            auto [t, blob] = table("causes");
            const std::size_t n = t.at("rows");
            const auto from = read_col<std::uint64_t>(t, blob, "from", "u64", n);
            const auto to = read_col<std::uint64_t>(t, blob, "to", "u64", n);
            const auto kind = read_col<std::uint8_t>(t, blob, "kind", "u8", n);
            const auto gate = read_col<std::uint8_t>(t, blob, "gate", "u8", n);
            const auto last = read_col<std::uint8_t>(t, blob, "last", "u8", n);
            const auto at = read_col<std::uint64_t>(t, blob, "at", "u64", n);
            for (std::size_t i = 0; i < n; ++i) {
                if (gate[i] >= gates.size())   // a gate its own list does not name (a record from before `lane`)
                    throw RecordError("record: " + dir + ": cause " + std::to_string(i) + "'s gate " +
                                      std::to_string(gate[i]) + " is past its " + std::to_string(gates.size()) + " gates");
                r.causes.push_back({from[i], to[i], kind[i], gate[i], last[i], at[i]});
            }
        }
        if (version >= 8 && m.contains("residencies")) {   // step 4b's: a record without the key has none
            if (!m.at("residencies").is_boolean()) throw RecordError("record: " + dir + ": `residencies` is not a boolean");
            r.residencies_recorded = m.at("residencies").get<bool>();
            if (r.residencies_recorded) {
                auto [t, blob] = table("residencies");
                const std::size_t n = t.at("rows");
                const auto u64 = [&](const char* c) { return read_col<std::uint64_t>(t, blob, c, "u64", n); };
                const auto u32 = [&](const char* c) { return read_col<std::uint32_t>(t, blob, c, "u32", n); };
                const auto lane = u32("lane"), slot = u32("slot"), tile = u32("tile");
                const auto layer = read_col<std::uint8_t>(t, blob, "layer", "u8", n);
                const auto arrive = u64("arrive"), ready = u64("ready"), release = u64("release"), writer = u64("writer"),
                           reader = u64("reader");
                for (std::size_t i = 0; i < n; ++i)
                    r.residencies.push_back({lane[i], slot[i], tile[i], layer[i], arrive[i], ready[i], release[i], writer[i],
                                             reader[i]});
            }
        }
        if (m.contains("preloads")) {   // #1057
            const json& pls = m.at("preloads");
            if (!pls.is_array()) throw RecordError("record: " + dir + ": `preloads` is not a list");
            for (const json& x : pls) {
                if (!x.is_object()) throw RecordError("record: " + dir + ": a preload is not an object");
                DflowMeshRecord::Preload pl;
                for (const auto& [k, f] : {std::pair<const char*, std::uint32_t*>{"tile", &pl.tile}, {"node", &pl.node},
                                           {"slot", &pl.slot}, {"reads", &pl.reads}}) {
                    if (!x.contains(k) || !x.at(k).is_number_unsigned() || x.at(k).get<std::uint64_t>() > 0xFFFFFFFFull)
                        throw RecordError("record: " + dir + ": a preload's `" + k + "` is not a 32-bit unsigned integer");
                    *f = static_cast<std::uint32_t>(x.at(k).get<std::uint64_t>());
                }
                r.preloads.push_back(pl);
            }
        }
        if (m.contains("values") && !m.at("values").is_null()) {
            const json& v = m.at("values");
            if (v.value("format", std::string{}) != "per-operand")
                throw RecordError("record: " + dir + ": values in format " + v.value("format", std::string{"?"}) + ", not per-operand");
            // #713's review: L-B's values are the expected ones, so the record says expected false; a record
            // that says otherwise contradicts its snapshots' role, and is refused as they are.
            if (!v.contains("expected") || !v.at("expected").is_boolean() || v.at("expected").get<bool>())
                throw RecordError("record: " + dir + ": values.expected is not false; this reader holds L-B's values only");
            r.values = true;
            if (v.contains("cut_at") && !v.at("cut_at").is_null()) r.values_cut_at = v.at("cut_at").get<std::uint64_t>();
            auto [st, sblob] = table("snapshots");
            const std::size_t n = st.at("rows");
            const auto step = read_col<std::uint64_t>(st, sblob, "step", "u64", n);
            const auto first = read_col<std::uint64_t>(st, sblob, "first", "u64", n);
            const auto tile = read_col<std::uint32_t>(st, sblob, "tile", "u32", n);
            const auto height = read_col<std::uint32_t>(st, sblob, "height", "u32", n);
            const auto width = read_col<std::uint32_t>(st, sblob, "width", "u32", n);
            const auto role = read_col<std::uint8_t>(st, sblob, "role", "u8", n);
            const auto layer = read_col<std::uint8_t>(st, sblob, "layer", "u8", n);
            const auto node = read_col<std::uint32_t>(st, sblob, "node", "u32", n);
            const auto slot = read_col<std::uint32_t>(st, sblob, "slot", "u32", n);
            auto [et, eblob] = table("elements");
            const std::size_t nb = et.at("rows");
            const auto payload = read_col<std::uint8_t>(et, eblob, "b", "u8", nb);
            for (std::size_t i = 0; i < n; ++i) {
                if (role[i] != 0) throw RecordError("record: " + dir + ": snapshot " + std::to_string(i) + " is an expected value; this reader holds actual values only");
                if (tile[i] >= r.tiles.size()) throw RecordError("record: " + dir + ": snapshot " + std::to_string(i) + "'s tile");
                // #713's local review: a RecordError, not the out_of_range of operands.at(), for a bad operand.
                if (r.tiles[tile[i]].operand >= r.operands.size())
                    throw RecordError("record: " + dir + ": snapshot " + std::to_string(i) + "'s tile has no operand");
                const std::string& type = r.operands.at(r.tiles[tile[i]].operand).type;
                const std::uint64_t w = dflow_element_bytes(type), count = std::uint64_t(height[i]) * width[i];
                // By division, not count * w, which a malformed height and width can wrap past the payload.
                if (first[i] > payload.size() || count > (payload.size() - first[i]) / w)
                    throw RecordError("record: " + dir + ": snapshot " + std::to_string(i) + " runs past elements.bin");
                L2R::Snapshot s;
                s.step = step[i];
                s.tile = tile[i];
                s.rows = height[i];
                s.cols = width[i];
                s.layer = layer[i];
                s.node = node[i];
                s.slot = slot[i];
                s.first = r.elements.size();
                for (std::uint64_t e = 0; e < count; ++e) r.elements.push_back(get_element(&payload[first[i] + e * w], type));
                r.snapshots.push_back(s);
            }
        }
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json: " + e.what());
    }
    validate(r);
    return r;
}

}  // namespace sw::kpu::program::record
