// ============================================================================
// src/program/dflow_level2.cpp
// The shared tile-flow record's version 7 for level-2 programs: its writer and reader
// (include/sw/kpu/program/record/dflow_level2.hpp; docs/plans/dflow-v7-level2.md).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/record/dflow_level2.hpp>
#include <sw/kpu/program/record/columnar.hpp>

#include <filesystem>

namespace sw::kpu::program::record {

using namespace columnar;
using L2R = DflowLevel2Record;

namespace {

// The record as the format requires it: every reference in range, every event's span ordered.
void validate(const L2R& r) {
    const auto bad = [](const std::string& what) { throw RecordError("record: a .dflow v7 level-2 record: " + what); };
    for (const auto& t : r.tiles)
        if (t.operand >= r.operands.size()) bad("a tile of operand " + std::to_string(t.operand));
    for (const auto& s : r.steps) {
        if (s.kind >= dflow7_step_kinds().size() || s.process >= dflow7_processes().size()) bad("a step's kind or process");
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
        if (e.process != L2R::kNone8 && e.process >= dflow7_processes().size()) bad(at + "'s process");
        for (const std::uint8_t l : {e.src, e.dst})
            if (l != L2R::kNone8 && l >= dflow7_layers().size()) bad(at + "'s layer");
        if (e.end < e.cycle) bad(at + " ends before it starts");
    }
}

}  // namespace

void write_dflow_level2(const L2R& r, const std::string& dir) {
    if (!little_endian()) throw RecordError("record: the .dflow writer assumes a little-endian host");
    validate(r);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) throw RecordError("record: cannot create " + dir + ": " + ec.message());

    json m = json::object();
    m["format"] = "kpu-dflow";
    m["version"] = kDflowLevel2Version;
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
    m["tables"] = tables;
    std::ofstream out(dir + "/manifest.json");
    if (!out) throw RecordError("record: cannot write " + dir + "/manifest.json");
    out << m.dump(2);
    out.close();
    if (!out) throw RecordError("record: writing " + dir + "/manifest.json failed");
}

L2R read_dflow_level2(const std::string& dir) {
    json m;
    try {
        m = json::parse(slurp(dir + "/manifest.json"));
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json is not JSON: " + e.what());
    }
    L2R r;
    try {
        if (m.value("format", std::string{}) != "kpu-dflow") throw RecordError("record: " + dir + " is not a kpu-dflow bundle");
        if (m.value("version", 0u) != kDflowLevel2Version || m.at("program").value("form", std::string{}) != "dcsp")
            throw RecordError("record: " + dir + " is not a .dflow version 7 level-2 (dcsp) record");
        for (const char* list : {"layers", "event_kinds", "processes", "step_kinds"}) {
            const auto& want = std::string(list) == "layers"        ? dflow7_layers()
                               : std::string(list) == "event_kinds" ? dflow7_event_kinds()
                               : std::string(list) == "processes"   ? dflow7_processes()
                                                                    : dflow7_step_kinds();
            if (m.at(list).get<std::vector<std::string>>() != want)
                throw RecordError("record: " + dir + ": its " + list + " are not version 7's");
        }
        r.level = m.at("level");
        r.producer = m.at("producer");
        r.run_id = m.at("run_id");
        r.program_name = m.at("program").at("name");
        r.program_text = m.at("program").at("text");
        const json& time = m.at("time");
        if (time.at("unit") != "ps") throw RecordError("record: " + dir + ": a level-2 record's time is in ps");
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
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json: " + e.what());
    }
    validate(r);
    return r;
}

}  // namespace sw::kpu::program::record
