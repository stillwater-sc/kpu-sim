// ============================================================================
// src/program/domain_flow_record.cpp
// The .dflow bundle: writer and reader (docs/plans/domain-flow-debugger.md §3.4).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/record/domain_flow_record.hpp>
#include <sw/kpu/program/record/columnar.hpp>

#include <sw/kpu/version.hpp>

#include <cstring>
#include <filesystem>
#include <set>

namespace sw::kpu::program::record {

using namespace columnar;
using DFR = DomainFlowRecord;

namespace {

const char* kChanNames[csp::kChannels] = {"dram", "l3", "l2", "cf"};
const char* kHeld[csp::kChannels] = {"held_dram", "held_l3", "held_l2", "held_cf"};
const char* kPeak[csp::kChannels] = {"peak_dram", "peak_l3", "peak_l2", "peak_cf"};

template <class T, class R, class F> std::vector<T> col(const std::vector<R>& rows, F get) {
    std::vector<T> v;
    v.reserve(rows.size());
    for (const R& r : rows) v.push_back(static_cast<T>(get(r)));
    return v;
}

}  // namespace

void write_dflow(const DFR& rec, const std::string& dir) {
    if (!little_endian()) throw RecordError("record: the .dflow writer assumes a little-endian host");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) throw RecordError("record: cannot create " + dir + ": " + ec.message());

    json m = json::object();
    m["format"] = "kpu-dflow";
    m["version"] = kDflowVersion;
    m["level"] = rec.level;
    // 6.2 (#402): a timed level's L2, accumulator and array edge, addressed by slot.
    if (rec.timed()) m["minor"] = 2;
    m["producer"] = "kpu-sim " + std::string(sw::kpu::VERSION_FULL);
    m["run_id"] = rec.run_id;
    m["program"] = json{{"name", rec.program_name}, {"text", rec.program_text}};
    m["machine"] = json{{"kind", "flat"}, {"l3", rec.l3}, {"banks", rec.banks}, {"place", rec.place}, {"l2", rec.l2}};
    json chans = json::array();
    for (std::size_t c = 0; c < csp::kChannels; ++c) {
        // Only L3's capacity is declared by a program bound to the flat machine; the others are unbounded at L-B.
        chans.push_back(json{{"name", kChanNames[c]},
                             {"capacity", c == static_cast<std::size_t>(csp::Chan::L3) ? json(rec.l3) : json(nullptr)}});
    }
    m["channels"] = chans;
    m["processes"] = json::array({"dma", "bm", "str", "cf"});
    json kinds = json::array();
    for (int k = 0; k <= static_cast<int>(csp::Action::Kind::L2Release); ++k)
        kinds.push_back(csp::to_string(static_cast<csp::Action::Kind>(k)));
    m["kinds"] = kinds;
    json ops = json::array();
    for (const auto& o : rec.operands)
        ops.push_back(json{{"name", o.name}, {"rows", o.rows}, {"cols", o.cols}, {"tile_rows", o.tile_rows},
                           {"tile_cols", o.tile_cols}, {"element", o.element}, {"domain", json{{"kind", "dense"}}}});
    m["operands"] = ops;
    // Version 6: the shared record's enums, verbatim (docs/plans/shared-tile-flow-record.md §3).
    m["layers"] = json::array({"dram", "l3", "l2", "acc", "l1"});
    m["event_kinds"] = json::array({"DMA", "BLOCK_MOVE", "STREAM", "COMPUTE", "DRAIN", "CREDIT", "TOKEN", "BM_ROW",
                                    "STR_ROW", "DRAIN_ROW"});
    m["time"] = nullptr;                                // L-B has no time (§3.7 of the domain-flow plan)
    if (rec.timed()) m["time"] = json{{"unit", "cycle"}, {"clock", nullptr}, {"cycles", rec.cycles}};
    m["geometry"] = json{
        {"dram", json{{"modelled", true}}},
        {"l3", json{{"modelled", true}, {"slots", rec.l3}, {"banks", rec.banks}}},
        {"l2", json{{"modelled", false},
                    {"why", "L-B moves whole tiles through L2 (and stages them in machine.l2 slots); its banks and rows are not modelled"}}},
        {"acc", json{{"modelled", false},
                     {"why", "L-B holds an accumulator as a whole tile in the fabric; its banks and rows are not modelled"}}},
        {"l1", json{{"modelled", false}, {"why", "L-B feeds whole tiles to the fabric; the array's edge is not modelled"}}}};
    if (rec.timed())
        m["geometry"] = json{
            {"dram", json{{"modelled", true}}},
            {"l3", json{{"modelled", true}, {"slots", rec.l3}, {"banks", rec.banks}}},
            // By slot (6.2): the program's L2 slots, where a staged copy or a partial is; an
            // unstaged tile's L2 address is none. The accumulator and the edge have none.
            {"l2", rec.l2_rows ? json{{"modelled", true}, {"banks", rec.l2_rows->banks}, {"rows", rec.l2_rows->rows},
                                      {"row_bytes", rec.l2_rows->row_bytes}, {"interleave", "row-mod-banks"}}
                               : json{{"modelled", true}, {"slots", rec.l2}}},
            {"acc", json{{"modelled", true}, {"slots", 0}}},
            {"l1", rec.pe_rows ? json{{"modelled", true}, {"rows", rec.pe_rows}, {"cols", rec.pe_cols}}
                               : json{{"modelled", true}, {"slots", 0}}}};
    m["result"] = json{{"cycles", rec.timed() ? json(rec.cycles) : json(nullptr)}, {"values", "unchecked"}, {"bound", nullptr}};
    m["vars"] = rec.vars;
    m["totals"] = json{{"actions", rec.actions}, {"loads", rec.loads}, {"stores", rec.stores}};
    m["step_limit"] = rec.step_limit;
    m["cut"] = rec.cut;
    m["refusal"] = rec.refusal ? json{{"action", rec.refusal->action}, {"what", rec.refusal->what}} : json(nullptr);
    m["not_modelled"] = json::array({"time: L-B has no time; the axis is the step (action)",
                                     "L2 and fabric capacity for tiles in transit: unbounded at L-B (a program declares L3, and the L2 slots it stages into)",
                                     "tile values between the recorded actions: a snapshot is taken only where an action leaves a selected tile"});
    if (rec.timed()) m["not_modelled"] = rec.level_notes;
    {
        json v = json::object();
        v["format"] = "per-operand";                // each operand's element type (fp32: tile_check's ElementFormat)
        v["expected"] = false;                      // L-B is the oracle: its values are the expected ones
        v["selected"] = rec.values_selected;
        v["cap_bytes"] = rec.values_cap;
        v["cut_at"] = rec.values_cut_at ? json(*rec.values_cut_at) : json(nullptr);
        v["finals"] = rec.finals_note.empty() ? json(true) : json(rec.finals_note);
        m["values"] = v;
    }

    json tables = json::object();
    {
        Table t{"steps", "steps.bin", rec.steps.size(), {}};
        t.put("action", "u64", col<std::uint64_t>(rec.steps, [](const DFR::Step& s) { return s.action; }));
        t.put("residency", "u64", col<std::uint64_t>(rec.steps, [](const DFR::Step& s) { return s.residency; }));
        t.put("where", "u64", col<std::uint64_t>(rec.steps, [](const DFR::Step& s) { return s.where; }));
        t.put("tile", "u32", col<std::uint32_t>(rec.steps, [](const DFR::Step& s) { return s.tile; }));
        for (std::size_t c = 0; c < csp::kChannels; ++c)
            t.put(kHeld[c], "u32", col<std::uint32_t>(rec.steps, [c](const DFR::Step& s) { return s.held[c]; }));
        t.put("l3_tile", "u32", col<std::uint32_t>(rec.steps, [](const DFR::Step& s) { return s.l3_tile; }));
        t.put("slot", "u32", col<std::uint32_t>(rec.steps, [](const DFR::Step& s) { return s.slot; }));
        t.put("bank", "u32", col<std::uint32_t>(rec.steps, [](const DFR::Step& s) { return s.bank; }));
        t.put("kind", "u8", col<std::uint8_t>(rec.steps, [](const DFR::Step& s) { return s.kind; }));
        t.put("process", "u8", col<std::uint8_t>(rec.steps, [](const DFR::Step& s) { return s.process; }));
        t.put("from", "u8", col<std::uint8_t>(rec.steps, [](const DFR::Step& s) { return s.from; }));
        t.put("to", "u8", col<std::uint8_t>(rec.steps, [](const DFR::Step& s) { return s.to; }));
        t.put("flags", "u8", col<std::uint8_t>(rec.steps, [](const DFR::Step& s) { return s.flags; }));
        t.put("staging", "u64", col<std::uint64_t>(rec.steps, [](const DFR::Step& s) { return s.staging; }));
        t.put("l2_cf", "u32", col<std::uint32_t>(rec.steps, [](const DFR::Step& s) { return s.l2_cf; }));
        t.put("l2_slot", "u32", col<std::uint32_t>(rec.steps, [](const DFR::Step& s) { return s.l2_slot; }));
        t.put("merge", "u8", col<std::uint8_t>(rec.steps, [](const DFR::Step& s) { return s.merge; }));   // #455
        t.put("stages", "u16", col<std::uint16_t>(rec.steps, [](const DFR::Step& s) { return s.stages; }));   // #456
        t.put("init_tile", "u32", col<std::uint32_t>(rec.steps, [](const DFR::Step& s) { return s.init_tile; }));
        t.put("dataflow", "u8", col<std::uint8_t>(rec.steps, [](const DFR::Step& s) { return s.dataflow; }));   // #395
        tables["steps"] = write_table(t, dir);
    }
    {
        using St = DFR::Staging;
        Table t{"l2_staging", "l2_staging.bin", rec.stagings.size(), {}};
        t.put("open", "u64", col<std::uint64_t>(rec.stagings, [](const St& x) { return x.open; }));
        t.put("close", "u64", col<std::uint64_t>(rec.stagings, [](const St& x) { return x.close; }));
        t.put("residency", "u64", col<std::uint64_t>(rec.stagings, [](const St& x) { return x.residency; }));
        t.put("feeds", "u64", col<std::uint64_t>(rec.stagings, [](const St& x) { return x.feeds; }));
        t.put("tile", "u32", col<std::uint32_t>(rec.stagings, [](const St& x) { return x.tile; }));
        t.put("cf", "u32", col<std::uint32_t>(rec.stagings, [](const St& x) { return x.cf; }));
        t.put("slot", "u32", col<std::uint32_t>(rec.stagings, [](const St& x) { return x.slot; }));
        t.put("partial", "u8", col<std::uint8_t>(rec.stagings, [](const St& x) { return x.partial; }));   // #455
        t.put("merges", "u64", col<std::uint64_t>(rec.stagings, [](const St& x) { return x.merges; }));
        tables["l2_staging"] = write_table(t, dir);
    }
    {
        Table t{"tiles", "tiles.bin", rec.tiles.size(), {}};
        t.put("operand", "u32", col<std::uint32_t>(rec.tiles, [](const DFR::Tile& x) { return x.operand; }));
        t.put("ti", "u32", col<std::uint32_t>(rec.tiles, [](const DFR::Tile& x) { return x.ti; }));
        t.put("tj", "u32", col<std::uint32_t>(rec.tiles, [](const DFR::Tile& x) { return x.tj; }));
        tables["tiles"] = write_table(t, dir);
    }
    {
        Table t{"residency", "residency.bin", rec.residencies.size(), {}};
        t.put("open", "u64", col<std::uint64_t>(rec.residencies, [](const DFR::Residency& r) { return r.open; }));
        t.put("close", "u64", col<std::uint64_t>(rec.residencies, [](const DFR::Residency& r) { return r.close; }));
        t.put("tile", "u32", col<std::uint32_t>(rec.residencies, [](const DFR::Residency& r) { return r.tile; }));
        t.put("l3_tile", "u32", col<std::uint32_t>(rec.residencies, [](const DFR::Residency& r) { return r.l3_tile; }));
        t.put("slot", "u32", col<std::uint32_t>(rec.residencies, [](const DFR::Residency& r) { return r.slot; }));
        t.put("bank", "u32", col<std::uint32_t>(rec.residencies, [](const DFR::Residency& r) { return r.bank; }));
        t.put("chan", "u8", col<std::uint8_t>(rec.residencies, [](const DFR::Residency& r) { return r.chan; }));
        t.put("flags", "u8", col<std::uint8_t>(rec.residencies, [](const DFR::Residency& r) { return r.flags; }));
        tables["residency"] = write_table(t, dir);
    }
    {
        Table t{"where", "where.bin", rec.wheres.size(), {}};
        t.put("line", "u32", col<std::uint32_t>(rec.wheres, [](const DFR::Where& w) { return w.line; }));
        t.put("loop_first", "u32", col<std::uint32_t>(rec.wheres, [](const DFR::Where& w) { return w.loop_first; }));
        t.put("loop_count", "u16", col<std::uint16_t>(rec.wheres, [](const DFR::Where& w) { return w.loop_count; }));
        tables["where"] = write_table(t, dir);
    }
    {
        Table t{"loops", "loops.bin", rec.loops.size(), {}};
        t.put("value", "i64", col<std::int64_t>(rec.loops, [](const DFR::Loop& l) { return l.value; }));
        t.put("hi", "i64", col<std::int64_t>(rec.loops, [](const DFR::Loop& l) { return l.hi; }));
        t.put("var", "u32", col<std::uint32_t>(rec.loops, [](const DFR::Loop& l) { return l.var; }));
        t.put("line", "u32", col<std::uint32_t>(rec.loops, [](const DFR::Loop& l) { return l.line; }));
        tables["loops"] = write_table(t, dir);
    }
    {
        Table t{"iteration", "iteration.bin", rec.iterations.size(), {}};
        using It = DFR::Iteration;
        t.put("value", "i64", col<std::int64_t>(rec.iterations, [](const It& x) { return x.value; }));
        t.put("first", "u64", col<std::uint64_t>(rec.iterations, [](const It& x) { return x.first; }));
        t.put("last", "u64", col<std::uint64_t>(rec.iterations, [](const It& x) { return x.last; }));
        t.put("actions", "u64", col<std::uint64_t>(rec.iterations, [](const It& x) { return x.actions; }));
        t.put("loads", "u64", col<std::uint64_t>(rec.iterations, [](const It& x) { return x.loads; }));
        t.put("stores", "u64", col<std::uint64_t>(rec.iterations, [](const It& x) { return x.stores; }));
        t.put("line", "u32", col<std::uint32_t>(rec.iterations, [](const It& x) { return x.line; }));
        for (std::size_t c = 0; c < csp::kChannels; ++c)
            t.put(kPeak[c], "u32", col<std::uint32_t>(rec.iterations, [c](const It& x) { return x.peak[c]; }));
        t.put("depth", "u16", col<std::uint16_t>(rec.iterations, [](const It& x) { return x.depth; }));
        tables["iteration"] = write_table(t, dir);
    }
    // The payload (version 6): each snapshot's elements at its operand's width, little-endian (the
    // host is, as checked above), back to back; `first` is each snapshot's byte offset. In memory
    // an element is a 32-bit word, so an int8's payload byte is its word's low byte.
    std::vector<std::uint64_t> byte_first(rec.snapshots.size());
    std::vector<std::uint8_t> payload;
    {
        std::vector<std::uint32_t> width(rec.operands.size());
        for (std::size_t o = 0; o < rec.operands.size(); ++o) width[o] = dflow_element_bytes(rec.operands[o].element);
        static_assert(sizeof(float) == 4, "a word is four bytes");
        for (std::size_t k = 0; k < rec.snapshots.size(); ++k) {
            const DFR::Snapshot& x = rec.snapshots[k];
            const std::uint32_t w = width.at(rec.tiles.at(x.tile).operand);
            const std::uint64_t n = static_cast<std::uint64_t>(x.rows) * x.cols;
            if (x.first > rec.elements.size() || n > rec.elements.size() - x.first)   // no wrap in first + n
                throw RecordError("record: snapshot " + std::to_string(k) + " runs past the elements it holds");
            byte_first[k] = payload.size();
            for (std::uint64_t e = 0; e < n; ++e) {
                std::uint32_t word;
                std::memcpy(&word, &rec.elements[x.first + e], sizeof word);
                for (std::uint32_t b = 0; b < w; ++b) payload.push_back(static_cast<std::uint8_t>(word >> (8 * b)));
            }
        }
    }
    {
        Table t{"snapshots", "snapshots.bin", rec.snapshots.size(), {}};
        using Sn = DFR::Snapshot;
        t.put("step", "u64", col<std::uint64_t>(rec.snapshots, [](const Sn& x) { return x.step; }));
        t.put("first", "u64", byte_first);
        t.put("tile", "u32", col<std::uint32_t>(rec.snapshots, [](const Sn& x) { return x.tile; }));
        t.put("height", "u32", col<std::uint32_t>(rec.snapshots, [](const Sn& x) { return x.rows; }));
        t.put("width", "u32", col<std::uint32_t>(rec.snapshots, [](const Sn& x) { return x.cols; }));
        t.put("chan", "u8", col<std::uint8_t>(rec.snapshots, [](const Sn& x) { return x.chan; }));
        t.put("role", "u8", std::vector<std::uint8_t>(rec.snapshots.size(), 0));   // actual: L-B's own
        tables["snapshots"] = write_table(t, dir);
    }
    {
        Table t{"elements", "elements.bin", payload.size(), {}};
        t.put("b", "u8", payload);
        tables["elements"] = write_table(t, dir);
    }
    {
        // Events (version 6): a timed level's DMAs, moves, streams, credits, tokens and row progress.
        // L-B's steps are its events, so it writes none, and no cycle column (L-B has no time).
        // A timed level (#402) writes its events, with cycle and end.
        using Ev = DFR::Event;
        const auto& E = rec.events;
        Table t{"events", "events.bin", E.size(), {}};
        std::vector<std::uint64_t> ids(E.size());
        for (std::size_t i = 0; i < E.size(); ++i) ids[i] = i;
        t.put("id", "u64", ids);
        t.put("parent", "u64", col<std::uint64_t>(E, [](const Ev& x) { return x.parent; }));
        t.put("action", "u64", col<std::uint64_t>(E, [](const Ev& x) { return x.action; }));
        t.put("where", "u64", col<std::uint64_t>(E, [](const Ev& x) { return x.where; }));
        t.put("src_addr", "u64", col<std::uint64_t>(E, [](const Ev& x) { return x.src_addr; }));
        t.put("dst_addr", "u64", col<std::uint64_t>(E, [](const Ev& x) { return x.dst_addr; }));
        t.put("tile", "u32", col<std::uint32_t>(E, [](const Ev& x) { return x.tile; }));
        t.put("lane", "u32", col<std::uint32_t>(E, [](const Ev& x) { return x.lane; }));
        t.put("row", "u32", col<std::uint32_t>(E, [](const Ev& x) { return x.row; }));
        t.put("beat", "u32", col<std::uint32_t>(E, [](const Ev& x) { return x.beat; }));
        t.put("kind", "u8", col<std::uint8_t>(E, [](const Ev& x) { return x.kind; }));
        t.put("process", "u8", col<std::uint8_t>(E, [](const Ev& x) { return x.process; }));
        t.put("src", "u8", col<std::uint8_t>(E, [](const Ev& x) { return x.src; }));
        t.put("dst", "u8", col<std::uint8_t>(E, [](const Ev& x) { return x.dst; }));
        if (rec.timed()) {
            t.put("cycle", "u64", col<std::uint64_t>(E, [](const Ev& x) { return x.cycle; }));
            t.put("end", "u64", col<std::uint64_t>(E, [](const Ev& x) { return x.end; }));
        }
        tables["events"] = write_table(t, dir);
    }
    {
        Table t{"lt1_legs", "lt1_legs.bin", rec.legs.size(), {}};
        using Lg = DFR::Leg;
        t.put("action", "u64", col<std::uint64_t>(rec.legs, [](const Lg& x) { return x.action; }));
        t.put("start", "u64", col<std::uint64_t>(rec.legs, [](const Lg& x) { return x.start; }));
        t.put("finish", "u64", col<std::uint64_t>(rec.legs, [](const Lg& x) { return x.finish; }));
        t.put("slot_wait", "u64", col<std::uint64_t>(rec.legs, [](const Lg& x) { return x.slot_wait; }));
        t.put("lane", "u32", col<std::uint32_t>(rec.legs, [](const Lg& x) { return x.lane; }));
        t.put("kind", "u8", col<std::uint8_t>(rec.legs, [](const Lg& x) { return x.kind; }));
        t.put("proc", "u8", col<std::uint8_t>(rec.legs, [](const Lg& x) { return x.proc; }));
        t.put("leg", "u8", col<std::uint8_t>(rec.legs, [](const Lg& x) { return x.leg; }));
        tables["lt1_legs"] = write_table(t, dir);
    }
    {
        Table t{"lt1_tiles", "lt1_tiles.bin", rec.proximity.size(), {}};
        using Px = DFR::Proximity;
        t.put("max_abs", "f64", col<double>(rec.proximity, [](const Px& x) { return x.max_abs; }));
        t.put("max_rel", "f64", col<double>(rec.proximity, [](const Px& x) { return x.max_rel; }));
        t.put("tile", "u32", col<std::uint32_t>(rec.proximity, [](const Px& x) { return x.tile; }));
        t.put("pass", "u8", col<std::uint8_t>(rec.proximity, [](const Px& x) { return x.pass ? 1 : 0; }));
        tables["lt1_tiles"] = write_table(t, dir);
    }
    {
        Table t{"lt1_chains", "lt1_chains.bin", rec.chains.size(), {}};
        using Ch = DFR::Chain;
        t.put("first_action", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.first_action; }));
        t.put("last_action", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.last_action; }));
        t.put("drain_action", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.drain_action; }));
        t.put("in0", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.in0; }));
        t.put("front", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.front; }));
        t.put("in1", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.in1; }));
        t.put("last", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.last; }));
        t.put("out1", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.out1; }));
        t.put("link_delay", "u64", col<std::uint64_t>(rec.chains, [](const Ch& x) { return x.link_delay; }));
        t.put("tile", "u32", col<std::uint32_t>(rec.chains, [](const Ch& x) { return x.tile; }));
        t.put("lane", "u32", col<std::uint32_t>(rec.chains, [](const Ch& x) { return x.lane; }));
        t.put("used_rows", "u32", col<std::uint32_t>(rec.chains, [](const Ch& x) { return x.rows; }));   // not "rows":
        // the checker keys a table's row count by that name
        t.put("used_cols", "u32", col<std::uint32_t>(rec.chains, [](const Ch& x) { return x.cols; }));
        t.put("calls", "u32", col<std::uint32_t>(rec.chains, [](const Ch& x) { return x.calls; }));
        t.put("dataflow", "u8", col<std::uint8_t>(rec.chains, [](const Ch& x) { return x.dataflow; }));   // #395
        t.put("preload", "u32", col<std::uint32_t>(rec.chains, [](const Ch& x) { return x.preload; }));
        t.put("streamed", "u32", col<std::uint32_t>(rec.chains, [](const Ch& x) { return x.streamed; }));
        tables["lt1_chains"] = write_table(t, dir);
    }
    {
        Table t{"lt1_calls", "lt1_calls.bin", rec.calls.size(), {}};
        using Ca = DFR::Call;
        t.put("action", "u64", col<std::uint64_t>(rec.calls, [](const Ca& x) { return x.action; }));
        t.put("chain", "u32", col<std::uint32_t>(rec.calls, [](const Ca& x) { return x.chain; }));
        t.put("pos", "u32", col<std::uint32_t>(rec.calls, [](const Ca& x) { return x.pos; }));
        tables["lt1_calls"] = write_table(t, dir);
    }
    if (rec.lt1) {
        json lanes = json::object();
        for (const auto& [p, n] : rec.lt1_lanes) lanes[p] = n;
        m["lt1"] = json{{"level", "L-T1"}, {"run_id", rec.lt1_run_id}, {"makespan", rec.lt1_makespan},
                        {"lanes", lanes}, {"slot_bound", rec.lt1_slot_bound},
                        {"slot_wait_cycles", rec.lt1_slot_wait_cycles}, {"uncalibrated", true},
                        {"bound", json{{"atol", rec.lt1_atol}, {"rtol", rec.lt1_rtol}}}, {"pass", rec.lt1_pass}};
        json one_leg = json::object();
        for (const auto& [why, n] : rec.one_leg) one_leg[why] = n;
        m["lt1"]["one_leg"] = one_leg;
        // The fabric pipeline: null when the deployment declares no PE array (every call one leg).
        // Its mapping is the chains' dataflow (#395): output-stationary drains north, weight- and
        // input-stationary leave south; a run that mixes them says so, and lt1_chains.dataflow
        // names each. A run with no chains keeps output-stationary, the fabric accumulator's.
        std::set<std::uint8_t> modes;
        for (const auto& ch : rec.chains) modes.insert(ch.dataflow);
        const char* mapping = "output-stationary";
        const char* edge = "north";
        if (modes.size() > 1) {
            mapping = edge = "per-chain";
        } else if (modes.count(2)) {
            mapping = "weight-stationary";
            edge = "south";
        } else if (modes.count(3)) {
            mapping = "input-stationary";
            edge = "south";
        }
        m["lt1"]["fabric"] = rec.fabric
            ? json{{"pe_rows", rec.pe_rows}, {"pe_cols", rec.pe_cols}, {"mapping", mapping},
                   {"drain_edge", edge}, {"default_dataflow", rec.default_dataflow}, {"chains", rec.chains.size()},
                   {"link_delay_cycles", rec.link_delay_cycles}}
            : json(nullptr);
    } else {
        m["lt1"] = nullptr;
    }
    m["tables"] = tables;

    std::ofstream out(dir + "/manifest.json", std::ios::binary);
    out << m.dump(1) << "\n";
    if (!out) throw RecordError("record: cannot write " + dir + "/manifest.json");
}

DFR read_dflow(const std::string& dir) {
    if (!little_endian()) throw RecordError("record: the .dflow reader assumes a little-endian host");
    json m;
    try {
        m = json::parse(slurp(dir + "/manifest.json"));
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json: " + e.what());
    }
    try {
        if (m.at("format").get<std::string>() != "kpu-dflow") throw RecordError("record: " + dir + " is not a .dflow bundle");
        const auto version = m.at("version").get<std::uint32_t>();
        if (version < 1 || version > kDflowVersion)
            throw RecordError("record: .dflow version " + m.at("version").dump() + " (this reader reads 1 to " +
                              std::to_string(kDflowVersion) + ")");
        DFR rec;
        rec.run_id = m.at("run_id").get<std::string>();
        rec.program_name = m.at("program").at("name").get<std::string>();
        rec.program_text = m.at("program").at("text").get<std::string>();
        rec.l3 = m.at("machine").at("l3").get<std::uint32_t>();
        rec.banks = m.at("machine").at("banks").get<std::uint32_t>();
        rec.place = m.at("machine").at("place").get<std::string>();
        if (version >= 5) rec.l2 = m.at("machine").at("l2").get<std::uint32_t>();
        if (version >= 6) {
            // This record holds what L-B writes: dense operands, each in a number system the
            // registry computes in (fp32, int8, int32). Another bundle (a triangular domain, fp8,
            // ...) is read by tools/trace/dflow_check.py instead.
            for (const json& o : m.at("operands")) {
                const std::string name = o.at("name").get<std::string>();
                const std::string element = o.at("element").get<std::string>();
                if (o.at("domain").at("kind").get<std::string>() != "dense")
                    throw RecordError("record: " + dir + ": operand " + name + " is " +
                                      o.at("domain").at("kind").get<std::string>() +
                                      "; this reader holds dense operands only (L-B's)");
                try {
                    (void)dflow_element_bytes(element);
                } catch (const RecordError& e) {
                    throw RecordError("record: " + dir + ": operand " + name + ": " + e.what());
                }
            }
        }
        for (const json& o : m.at("operands"))
            rec.operands.push_back({o.at("name").get<std::string>(), o.at("rows").get<std::uint64_t>(),
                                    o.at("cols").get<std::uint64_t>(), o.at("tile_rows").get<std::uint64_t>(),
                                    o.at("tile_cols").get<std::uint64_t>(),
                                    version >= 6 ? o.at("element").get<std::string>() : std::string(numeric::kFp32)});
        if (version >= 6) {
            rec.level = m.at("level").get<std::string>();
            if (!m.at("time").is_null()) rec.cycles = m.at("time").at("cycles").get<std::uint64_t>();
            if (rec.timed()) {
                for (const json& s : m.at("not_modelled")) rec.level_notes.push_back(s.get<std::string>());
                // A banked L2's rows (#401), when the record declares them.
                const json& l2 = m.at("geometry").at("l2");
                if (l2.contains("rows") && l2.contains("slots"))
                    throw RecordError("read_dflow: geometry.l2 declares both slots and rows");
                if (l2.contains("rows") && l2.value("interleave", std::string()) != "row-mod-banks")
                    throw RecordError("read_dflow: geometry.l2 is by rows, but its interleave is not row-mod-banks");
                if (l2.contains("rows"))
                    for (const char* k : {"banks", "rows", "row_bytes"}) {
                        const json& v = l2.at(k);
                        if (!v.is_number_integer() || v.get<std::int64_t>() <= 0 ||
                            v.get<std::int64_t>() > std::int64_t(std::numeric_limits<std::uint32_t>::max()))
                            throw RecordError(std::string("read_dflow: geometry.l2.") + k +
                                              " must be positive and fit 32 bits");
                    }
                if (l2.contains("rows"))
                    rec.l2_rows = DFR::L2Rows{l2.at("banks").get<std::uint32_t>(), l2.at("rows").get<std::uint32_t>(),
                                              l2.at("row_bytes").get<std::uint32_t>()};
                // A timed record's array edge is its geometry's (it has no L-T1 overlay to carry it).
                const json& l1 = m.at("geometry").at("l1");
                if (l1.contains("rows")) {
                    rec.fabric = true;
                    rec.pe_rows = l1.at("rows").get<std::uint32_t>();
                    rec.pe_cols = l1.at("cols").get<std::uint32_t>();
                }
            }
        }
        rec.vars = m.at("vars").get<std::vector<std::string>>();
        rec.actions = m.at("totals").at("actions").get<std::uint64_t>();
        rec.loads = m.at("totals").at("loads").get<std::uint64_t>();
        rec.stores = m.at("totals").at("stores").get<std::uint64_t>();
        rec.step_limit = m.at("step_limit").get<std::uint64_t>();
        rec.cut = m.at("cut").get<bool>();
        if (!m.at("refusal").is_null())
            rec.refusal = DFR::Refusal{m.at("refusal").at("action").get<std::uint64_t>(),
                                       m.at("refusal").at("what").get<std::string>()};
        const json& tables = m.at("tables");
        auto table = [&](const char* name, std::size_t& rows) -> std::pair<const json&, std::string> {
            const json& t = tables.at(name);
            rows = t.at("rows").get<std::size_t>();
            return {t, slurp(dir + "/" + t.at("file").get<std::string>())};
        };
        std::size_t n = 0;
        {
            auto [t, blob] = table("steps", n);
            auto action = read_col<std::uint64_t>(t, blob, "action", "u64", n);
            auto residency = read_col<std::uint64_t>(t, blob, "residency", "u64", n);
            auto where = read_col<std::uint64_t>(t, blob, "where", "u64", n);
            auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
            std::array<std::vector<std::uint32_t>, csp::kChannels> held;
            for (std::size_t c = 0; c < csp::kChannels; ++c) held[c] = read_col<std::uint32_t>(t, blob, kHeld[c], "u32", n);
            auto l3_tile = read_col<std::uint32_t>(t, blob, "l3_tile", "u32", n);
            auto slot = read_col<std::uint32_t>(t, blob, "slot", "u32", n);
            auto bank = read_col<std::uint32_t>(t, blob, "bank", "u32", n);
            auto kind = read_col<std::uint8_t>(t, blob, "kind", "u8", n);
            auto process = read_col<std::uint8_t>(t, blob, "process", "u8", n);
            auto from = read_col<std::uint8_t>(t, blob, "from", "u8", n);
            auto to = read_col<std::uint8_t>(t, blob, "to", "u8", n);
            auto flags = read_col<std::uint8_t>(t, blob, "flags", "u8", n);
            rec.steps.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                DFR::Step& s = rec.steps[i];
                s.action = action[i];
                s.residency = residency[i];
                s.where = where[i];
                s.tile = tile[i];
                for (std::size_t c = 0; c < csp::kChannels; ++c) s.held[c] = held[c][i];
                s.l3_tile = l3_tile[i];
                s.slot = slot[i];
                s.bank = bank[i];
                s.kind = kind[i];
                s.process = process[i];
                s.from = from[i];
                s.to = to[i];
                s.flags = flags[i];
            }
            if (version >= 5) {
                auto staging = read_col<std::uint64_t>(t, blob, "staging", "u64", n);
                auto l2_cf = read_col<std::uint32_t>(t, blob, "l2_cf", "u32", n);
                auto l2_slot = read_col<std::uint32_t>(t, blob, "l2_slot", "u32", n);
                auto merge = columnar::read_col_or<std::uint8_t>(t, blob, "merge", "u8", n, 0);   // #455; older: none
                auto stages = columnar::read_col_or<std::uint16_t>(t, blob, "stages", "u16", n, 0);   // #456; older: none
                auto init_tile = columnar::read_col_or<std::uint32_t>(t, blob, "init_tile", "u32", n, kNone32);
                auto dataflow = columnar::read_col_or<std::uint8_t>(t, blob, "dataflow", "u8", n, 0);   // #395; older: default
                for (std::size_t i = 0; i < n; ++i) {
                    rec.steps[i].staging = staging[i];
                    rec.steps[i].l2_cf = l2_cf[i];
                    rec.steps[i].l2_slot = l2_slot[i];
                    rec.steps[i].merge = merge[i];
                    rec.steps[i].stages = stages[i];
                    rec.steps[i].init_tile = init_tile[i];
                    rec.steps[i].dataflow = dataflow[i];
                }
            }
        }
        if (version >= 5) {
            auto [t, blob] = table("l2_staging", n);
            auto open = read_col<std::uint64_t>(t, blob, "open", "u64", n);
            auto close = read_col<std::uint64_t>(t, blob, "close", "u64", n);
            auto residency = read_col<std::uint64_t>(t, blob, "residency", "u64", n);
            auto feeds = read_col<std::uint64_t>(t, blob, "feeds", "u64", n);
            auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
            auto cf = read_col<std::uint32_t>(t, blob, "cf", "u32", n);
            auto slot = read_col<std::uint32_t>(t, blob, "slot", "u32", n);
            auto partial = columnar::read_col_or<std::uint8_t>(t, blob, "partial", "u8", n, 0);   // #455; older: none
            auto merges = columnar::read_col_or<std::uint64_t>(t, blob, "merges", "u64", n, 0);
            for (std::size_t i = 0; i < n; ++i)
                rec.stagings.push_back({tile[i], cf[i], slot[i], open[i], close[i], residency[i], feeds[i], partial[i], merges[i]});
        }
        {
            auto [t, blob] = table("tiles", n);
            auto operand = read_col<std::uint32_t>(t, blob, "operand", "u32", n);
            auto ti = read_col<std::uint32_t>(t, blob, "ti", "u32", n);
            auto tj = read_col<std::uint32_t>(t, blob, "tj", "u32", n);
            for (std::size_t i = 0; i < n; ++i) rec.tiles.push_back({operand[i], ti[i], tj[i]});
        }
        {
            auto [t, blob] = table("residency", n);
            auto open = read_col<std::uint64_t>(t, blob, "open", "u64", n);
            auto close = read_col<std::uint64_t>(t, blob, "close", "u64", n);
            auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
            auto l3_tile = read_col<std::uint32_t>(t, blob, "l3_tile", "u32", n);
            auto slot = read_col<std::uint32_t>(t, blob, "slot", "u32", n);
            auto bank = read_col<std::uint32_t>(t, blob, "bank", "u32", n);
            auto chan = read_col<std::uint8_t>(t, blob, "chan", "u8", n);
            auto flags = read_col<std::uint8_t>(t, blob, "flags", "u8", n);
            for (std::size_t i = 0; i < n; ++i)
                rec.residencies.push_back({tile[i], chan[i], open[i], close[i], l3_tile[i], slot[i], bank[i], flags[i]});
        }
        {
            auto [t, blob] = table("where", n);
            auto line = read_col<std::uint32_t>(t, blob, "line", "u32", n);
            auto first = read_col<std::uint32_t>(t, blob, "loop_first", "u32", n);
            auto count = read_col<std::uint16_t>(t, blob, "loop_count", "u16", n);
            for (std::size_t i = 0; i < n; ++i) rec.wheres.push_back({line[i], first[i], count[i]});
        }
        {
            auto [t, blob] = table("loops", n);
            auto value = read_col<std::int64_t>(t, blob, "value", "i64", n);
            auto hi = read_col<std::int64_t>(t, blob, "hi", "i64", n);
            auto var = read_col<std::uint32_t>(t, blob, "var", "u32", n);
            auto line = read_col<std::uint32_t>(t, blob, "line", "u32", n);
            for (std::size_t i = 0; i < n; ++i) rec.loops.push_back({var[i], value[i], hi[i], line[i]});
        }
        {
            auto [t, blob] = table("iteration", n);
            auto value = read_col<std::int64_t>(t, blob, "value", "i64", n);
            auto first = read_col<std::uint64_t>(t, blob, "first", "u64", n);
            auto last = read_col<std::uint64_t>(t, blob, "last", "u64", n);
            auto actions = read_col<std::uint64_t>(t, blob, "actions", "u64", n);
            auto loads = read_col<std::uint64_t>(t, blob, "loads", "u64", n);
            auto stores = read_col<std::uint64_t>(t, blob, "stores", "u64", n);
            auto line = read_col<std::uint32_t>(t, blob, "line", "u32", n);
            std::array<std::vector<std::uint32_t>, csp::kChannels> peak;
            for (std::size_t c = 0; c < csp::kChannels; ++c) peak[c] = read_col<std::uint32_t>(t, blob, kPeak[c], "u32", n);
            auto depth = read_col<std::uint16_t>(t, blob, "depth", "u16", n);
            for (std::size_t i = 0; i < n; ++i) {
                DFR::Iteration it;
                it.depth = depth[i];
                it.line = line[i];
                it.value = value[i];
                it.first = first[i];
                it.last = last[i];
                it.actions = actions[i];
                it.loads = loads[i];
                it.stores = stores[i];
                for (std::size_t c = 0; c < csp::kChannels; ++c) it.peak[c] = peak[c][i];
                rec.iterations.push_back(it);
            }
        }
        if (version >= 2) {
            const json& v = m.at("values");
            rec.values_selected = v.at("selected").get<std::string>();
            rec.values_cap = v.at("cap_bytes").get<std::uint64_t>();
            if (!v.at("cut_at").is_null()) rec.values_cut_at = v.at("cut_at").get<std::uint64_t>();
            if (!v.at("finals").is_boolean()) rec.finals_note = v.at("finals").get<std::string>();
            {
                auto [t, blob] = table("snapshots", n);
                auto step = read_col<std::uint64_t>(t, blob, "step", "u64", n);
                auto first = read_col<std::uint64_t>(t, blob, "first", "u64", n);
                auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
                auto rows = read_col<std::uint32_t>(t, blob, "height", "u32", n);
                auto cols = read_col<std::uint32_t>(t, blob, "width", "u32", n);
                auto chan = read_col<std::uint8_t>(t, blob, "chan", "u8", n);
                std::vector<std::uint8_t> role(n, 0);
                if (version >= 6) role = read_col<std::uint8_t>(t, blob, "role", "u8", n);
                for (std::size_t i = 0; i < n; ++i) {
                    std::uint64_t f = first[i];
                    if (version >= 6) {
                        if (role[i] != 0) throw RecordError("record: " + dir + ": snapshot " + std::to_string(i) +
                                                            " is an expected value; this reader holds L-B's actual values only");
                    }   // version 6: a byte offset, turned into an element index with the payload below
                    rec.snapshots.push_back({step[i], f, tile[i], rows[i], cols[i], chan[i]});
                }
            }
            if (version >= 6) {
                auto [t, blob] = table("elements", n);
                const auto bytes = read_col<std::uint8_t>(t, blob, "b", "u8", n);
                // Each snapshot's elements at its operand's width, read into words (zero-extended:
                // an int8's byte is its word's low byte, as numeric::encode writes it).
                for (std::size_t k = 0; k < rec.snapshots.size(); ++k) {
                    DFR::Snapshot& x = rec.snapshots[k];
                    if (x.tile >= rec.tiles.size() || rec.tiles[x.tile].operand >= rec.operands.size())
                        throw RecordError("record: " + dir + ": snapshot " + std::to_string(k) + " names no tile");
                    const std::uint32_t w = dflow_element_bytes(rec.operands[rec.tiles[x.tile].operand].element);
                    const std::uint64_t count = static_cast<std::uint64_t>(x.rows) * x.cols;
                    if (x.first > bytes.size() || count > (bytes.size() - x.first) / w)   // no wrap in count * w
                        throw RecordError("record: " + dir + ": snapshot " + std::to_string(k) + " runs past the payload (" +
                                          std::to_string(bytes.size()) + " bytes)");
                    const std::uint64_t at = x.first;
                    x.first = rec.elements.size();
                    for (std::uint64_t e = 0; e < count; ++e) {
                        std::uint32_t word = 0;
                        for (std::uint32_t b = 0; b < w; ++b)
                            word |= static_cast<std::uint32_t>(bytes[at + e * w + b]) << (8 * b);
                        rec.elements.emplace_back();
                        std::memcpy(&rec.elements.back(), &word, sizeof word);
                    }
                }
            } else {
                auto [t, blob] = table("elements", n);
                rec.elements = read_col<float>(t, blob, "v", "f32", n);
            }
        }
        if (version >= 3 && !m.at("lt1").is_null()) {
            const json& o = m.at("lt1");
            rec.lt1 = true;
            rec.lt1_run_id = o.at("run_id").get<std::string>();
            rec.lt1_makespan = o.at("makespan").get<std::uint64_t>();
            rec.lt1_slot_bound = o.at("slot_bound").get<std::uint64_t>();
            rec.lt1_slot_wait_cycles = o.at("slot_wait_cycles").get<std::uint64_t>();
            for (const auto& [p, n] : o.at("lanes").items()) rec.lt1_lanes.emplace_back(p, n.get<std::uint32_t>());
            rec.lt1_atol = o.at("bound").at("atol").get<double>();
            rec.lt1_rtol = o.at("bound").at("rtol").get<double>();
            rec.lt1_pass = o.at("pass").get<bool>();
        }
        if (version >= 3) {
            {
                auto [t, blob] = table("lt1_legs", n);
                auto action = read_col<std::uint64_t>(t, blob, "action", "u64", n);
                auto start = read_col<std::uint64_t>(t, blob, "start", "u64", n);
                auto finish = read_col<std::uint64_t>(t, blob, "finish", "u64", n);
                auto wait = read_col<std::uint64_t>(t, blob, "slot_wait", "u64", n);
                auto lane = read_col<std::uint32_t>(t, blob, "lane", "u32", n);
                auto kind = read_col<std::uint8_t>(t, blob, "kind", "u8", n);
                auto proc = read_col<std::uint8_t>(t, blob, "proc", "u8", n);
                auto leg = read_col<std::uint8_t>(t, blob, "leg", "u8", n);
                for (std::size_t i = 0; i < n; ++i)
                    rec.legs.push_back({action[i], start[i], finish[i], wait[i], lane[i], kind[i], proc[i], leg[i]});
            }
            {
                auto [t, blob] = table("lt1_tiles", n);
                auto max_abs = read_col<double>(t, blob, "max_abs", "f64", n);
                auto max_rel = read_col<double>(t, blob, "max_rel", "f64", n);
                auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
                auto pass = read_col<std::uint8_t>(t, blob, "pass", "u8", n);
                for (std::size_t i = 0; i < n; ++i) rec.proximity.push_back({tile[i], max_abs[i], max_rel[i], pass[i] != 0});
            }
        }
        if (version >= 4) {
            if (rec.lt1) {
                const json& o = m.at("lt1");
                for (const auto& [why, k] : o.at("one_leg").items()) rec.one_leg.emplace_back(why, k.get<std::uint64_t>());
                if (!o.at("fabric").is_null()) {
                    const json& f = o.at("fabric");
                    rec.fabric = true;
                    rec.pe_rows = f.at("pe_rows").get<std::uint32_t>();
                    rec.pe_cols = f.at("pe_cols").get<std::uint32_t>();
                    rec.default_dataflow = f.value("default_dataflow", std::string("os"));   // #395; older: os
                    rec.link_delay_cycles = f.at("link_delay_cycles").get<std::uint64_t>();
                }
            }
            {
                auto [t, blob] = table("lt1_chains", n);
                auto first = read_col<std::uint64_t>(t, blob, "first_action", "u64", n);
                auto lastA = read_col<std::uint64_t>(t, blob, "last_action", "u64", n);
                auto drain = read_col<std::uint64_t>(t, blob, "drain_action", "u64", n);
                auto in0 = read_col<std::uint64_t>(t, blob, "in0", "u64", n);
                auto front = read_col<std::uint64_t>(t, blob, "front", "u64", n);
                auto in1 = read_col<std::uint64_t>(t, blob, "in1", "u64", n);
                auto last = read_col<std::uint64_t>(t, blob, "last", "u64", n);
                auto out1 = read_col<std::uint64_t>(t, blob, "out1", "u64", n);
                auto delay = read_col<std::uint64_t>(t, blob, "link_delay", "u64", n);
                auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
                auto lane = read_col<std::uint32_t>(t, blob, "lane", "u32", n);
                auto rows = read_col<std::uint32_t>(t, blob, "used_rows", "u32", n);
                auto cols = read_col<std::uint32_t>(t, blob, "used_cols", "u32", n);
                auto calls = read_col<std::uint32_t>(t, blob, "calls", "u32", n);
                auto dataflow = columnar::read_col_or<std::uint8_t>(t, blob, "dataflow", "u8", n, 1);   // #395; older: os
                auto preload = columnar::read_col_or<std::uint32_t>(t, blob, "preload", "u32", n, 0);
                auto streamed = columnar::read_col_or<std::uint32_t>(t, blob, "streamed", "u32", n, 0);
                for (std::size_t i = 0; i < n; ++i)
                    rec.chains.push_back({tile[i], lane[i], rows[i], cols[i], calls[i], first[i], lastA[i], drain[i],
                                          in0[i], front[i], in1[i], last[i], out1[i], delay[i], dataflow[i], preload[i],
                                          streamed[i]});
            }
            {
                auto [t, blob] = table("lt1_calls", n);
                auto action = read_col<std::uint64_t>(t, blob, "action", "u64", n);
                auto chain = read_col<std::uint32_t>(t, blob, "chain", "u32", n);
                auto pos = read_col<std::uint32_t>(t, blob, "pos", "u32", n);
                for (std::size_t i = 0; i < n; ++i) rec.calls.push_back({action[i], chain[i], pos[i]});
            }
        }
        if (version >= 6 && tables.contains("events")) {
            auto [t, blob] = table("events", n);
            const auto parent = read_col<std::uint64_t>(t, blob, "parent", "u64", n);
            const auto action = read_col<std::uint64_t>(t, blob, "action", "u64", n);
            const auto where = read_col<std::uint64_t>(t, blob, "where", "u64", n);
            const auto src_addr = read_col<std::uint64_t>(t, blob, "src_addr", "u64", n);
            const auto dst_addr = read_col<std::uint64_t>(t, blob, "dst_addr", "u64", n);
            const auto tile = read_col<std::uint32_t>(t, blob, "tile", "u32", n);
            const auto lane = read_col<std::uint32_t>(t, blob, "lane", "u32", n);
            const auto row = read_col<std::uint32_t>(t, blob, "row", "u32", n);
            const auto beat = read_col<std::uint32_t>(t, blob, "beat", "u32", n);
            const auto kind = read_col<std::uint8_t>(t, blob, "kind", "u8", n);
            const auto process = read_col<std::uint8_t>(t, blob, "process", "u8", n);
            const auto src = read_col<std::uint8_t>(t, blob, "src", "u8", n);
            const auto dst = read_col<std::uint8_t>(t, blob, "dst", "u8", n);
            const auto cycle = rec.timed() ? read_col<std::uint64_t>(t, blob, "cycle", "u64", n) : std::vector<std::uint64_t>(n);
            const auto end = rec.timed() ? read_col<std::uint64_t>(t, blob, "end", "u64", n) : std::vector<std::uint64_t>(n);
            for (std::size_t i = 0; i < n; ++i)
                rec.events.push_back({parent[i], action[i], where[i], src_addr[i], dst_addr[i], tile[i], lane[i], row[i],
                                      beat[i], kind[i], process[i], src[i], dst[i], cycle[i], end[i]});
        }
        return rec;
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json: " + e.what());
    }
}

} // namespace sw::kpu::program::record
