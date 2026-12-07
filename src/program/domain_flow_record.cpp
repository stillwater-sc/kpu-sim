// ============================================================================
// src/program/domain_flow_record.cpp
// The version-6 .dflow bundle's reader (docs/plans/domain-flow-debugger.md §3.4). Its writer retired with the flat
// format (the one-format migration, M6-3).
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

const char* kHeld[csp::kChannels] = {"held_dram", "held_l3", "held_l2", "held_cf"};
const char* kPeak[csp::kChannels] = {"peak_dram", "peak_l3", "peak_l2", "peak_cf"};

}  // namespace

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
