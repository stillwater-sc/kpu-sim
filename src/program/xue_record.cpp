// ============================================================================
// src/program/xue_record.cpp
// The .xue series record's writer and reader (include/sw/kpu/program/record/xue_record.hpp).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/record/xue_record.hpp>
#include <sw/kpu/program/record/columnar.hpp>

#include <filesystem>

namespace sw::kpu::program::record {

using namespace columnar;

namespace {

const char* kStallCols[kXueStalls] = {"stall0", "stall1", "stall2", "stall3", "stall4"};

Table level_table(const std::vector<XueRecord::Row>& rows, std::size_t k) {
    Table t;
    t.file = "level" + std::to_string(k) + ".bin";
    t.rows = rows.size();
    const auto col = [&](auto get) {
        std::vector<std::uint64_t> v;
        v.reserve(rows.size());
        for (const XueRecord::Row& r : rows) v.push_back(get(r));
        return v;
    };
    std::vector<std::uint32_t> res;
    for (const XueRecord::Row& r : rows) res.push_back(r.resource);
    t.put("resource", "u32", res);
    t.put("bin", "u64", col([](const auto& r) { return r.bin; }));
    t.put("cycles", "u64", col([](const auto& r) { return r.cycles; }));
    t.put("arrivals", "u64", col([](const auto& r) { return r.arrivals; }));
    t.put("completions", "u64", col([](const auto& r) { return r.completions; }));
    t.put("busy", "u64", col([](const auto& r) { return r.busy; }));
    t.put("idle", "u64", col([](const auto& r) { return r.idle; }));
    for (std::size_t s = 0; s < kXueStalls; ++s)
        t.put(kStallCols[s], "u64", col([s](const auto& r) { return r.stalls[s]; }));
    t.put("occupancy", "u64", col([](const auto& r) { return r.occupancy; }));
    t.put("occupancy_end", "u64", col([](const auto& r) { return r.occupancy_end; }));
    return t;
}

Table clock_table(const std::vector<XueRecord::Clock>& clk, std::size_t k) {
    Table t;
    t.file = "clocks" + std::to_string(k) + ".bin";
    t.rows = clk.size();
    std::vector<std::uint32_t> dom;
    std::vector<std::uint64_t> bin, cyc;
    for (const auto& c : clk) {
        dom.push_back(c.domain);
        bin.push_back(c.bin);
        cyc.push_back(c.cycles);
    }
    t.put("domain", "u32", dom);
    t.put("bin", "u64", bin);
    t.put("cycles", "u64", cyc);
    return t;
}

Table states_table(const std::vector<XueRecord::StateRun>& runs) {
    Table t;
    t.file = "states.bin";
    t.rows = runs.size();
    std::vector<std::uint32_t> res;
    std::vector<std::uint64_t> from, to, cyc;
    std::vector<std::uint8_t> state, cause;
    for (const auto& r : runs) {
        res.push_back(r.resource);
        from.push_back(r.from_ps);
        to.push_back(r.to_ps);
        cyc.push_back(r.cycles);
        state.push_back(r.state);
        cause.push_back(r.cause);
    }
    t.put("resource", "u32", res);
    t.put("from_ps", "u64", from);
    t.put("to_ps", "u64", to);
    t.put("cycles", "u64", cyc);
    t.put("state", "u8", state);
    t.put("cause", "u8", cause);
    return t;
}

}  // namespace

void write_xue(const XueRecord& rec, const std::string& dir) {
    if (!little_endian()) throw RecordError("record: the .xue writer assumes a little-endian host");
    if (rec.bin_ps == 0) throw RecordError("record: an .xue record needs a positive bin_ps");
    if (rec.stall_names.size() != kXueStalls)
        throw RecordError("record: an .xue record names " + std::to_string(rec.stall_names.size()) + " stall causes, not " +
                          std::to_string(kXueStalls));
    for (const auto& r : rec.resources)
        if (r.domain >= rec.domains.size())
            throw RecordError("record: an .xue resource (" + r.name + ") of domain " + std::to_string(r.domain) + ", past the " +
                              std::to_string(rec.domains.size()) + " domains");
    for (const auto& level : rec.levels)
        for (const auto& r : level)
            if (r.resource >= rec.resources.size())
                throw RecordError("record: an .xue row of resource " + std::to_string(r.resource) + ", past the " +
                                  std::to_string(rec.resources.size()) + " resources");
    if (rec.clocks.size() != rec.levels.size())
        throw RecordError("record: an .xue record has " + std::to_string(rec.clocks.size()) + " clock levels for its " +
                          std::to_string(rec.levels.size()) + " levels");
    for (const auto& level : rec.clocks)
        for (const auto& c : level)
            if (c.domain >= rec.domains.size())
                throw RecordError("record: an .xue clock of domain " + std::to_string(c.domain) + ", past the " +
                                  std::to_string(rec.domains.size()) + " domains");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) throw RecordError("record: cannot create " + dir + ": " + ec.message());

    json m = json::object();
    m["format"] = "kpu-xue";
    m["version"] = kXueVersion;
    m["bin_ps"] = rec.bin_ps;
    m["end_ps"] = rec.end_ps;
    m["stalls"] = rec.stall_names;
    json doms = json::array();
    for (const auto& d : rec.domains) doms.push_back(json{{"name", d.name}, {"period_ps", d.period_ps}});
    m["domains"] = doms;
    json res = json::array();
    for (const auto& r : rec.resources)
        res.push_back(json{{"block", r.block}, {"name", r.name}, {"domain", r.domain}, {"link", r.link}});
    m["resources"] = res;
    json levels = json::array();
    for (std::size_t k = 0; k < rec.levels.size(); ++k) levels.push_back(write_table(level_table(rec.levels[k], k), dir));
    m["levels"] = levels;
    json clocks = json::array();
    for (std::size_t k = 0; k < rec.clocks.size(); ++k) clocks.push_back(write_table(clock_table(rec.clocks[k], k), dir));
    m["clocks"] = clocks;
    if (rec.has_states) {
        for (const auto& r : rec.states)
            if (r.resource >= rec.resources.size() || r.to_ps < r.from_ps || r.state > 2 || r.cause >= kXueStalls)
                throw RecordError("record: an .xue state run of resource " + std::to_string(r.resource) + " is malformed");
        m["states"] = write_table(states_table(rec.states), dir);
        m["states_from_ps"] = rec.states_from_ps;
        m["states_to_ps"] = rec.states_to_ps;
    }
    std::ofstream out(dir + "/manifest.json");
    if (!out) throw RecordError("record: cannot write " + dir + "/manifest.json");
    out << m.dump(2);
    out.close();
    if (!out) throw RecordError("record: writing " + dir + "/manifest.json failed");
}

XueRecord read_xue(const std::string& dir) {
    json m;
    try {
        m = json::parse(slurp(dir + "/manifest.json"));
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json is not JSON: " + e.what());
    }
    XueRecord rec;
    try {   // every manifest field inside: a field of the wrong type is a RecordError too
        if (!m.is_object() || m.value("format", std::string{}) != "kpu-xue")
            throw RecordError("record: " + dir + " is not a kpu-xue bundle");
        if (m.value("version", 0u) != kXueVersion)
            throw RecordError("record: " + dir + " is .xue version " + std::to_string(m.value("version", 0u)) +
                              "; this reader reads version " + std::to_string(kXueVersion));
        rec.bin_ps = m.at("bin_ps");
        rec.end_ps = m.at("end_ps");
        rec.stall_names = m.at("stalls").get<std::vector<std::string>>();
        for (const json& d : m.at("domains")) rec.domains.push_back({d.at("name"), d.at("period_ps")});
        for (const json& r : m.at("resources")) {
            const std::uint64_t domain = r.at("domain");   // checked before it narrows to 32 bits
            if (domain >= rec.domains.size())
                throw RecordError("record: " + dir + ": resource " + r.at("name").get<std::string>() + " of domain " +
                                  std::to_string(domain) + ", past the " + std::to_string(rec.domains.size()) + " domains");
            rec.resources.push_back({r.at("block"), r.at("name"), static_cast<std::uint32_t>(domain), r.at("link")});
        }
        if (rec.bin_ps == 0) throw RecordError("record: " + dir + ": bin_ps is 0; an .xue record's bins are at least 1 ps");
        if (rec.stall_names.size() != kXueStalls)
            throw RecordError("record: " + dir + ": " + std::to_string(rec.stall_names.size()) + " stall names, not " +
                              std::to_string(kXueStalls));
        for (const json& t : m.at("levels")) {
            const std::string blob = slurp(dir + "/" + t.at("file").get<std::string>());
            const std::size_t n = t.at("rows");
            const auto u64 = [&](const char* c) { return read_col<std::uint64_t>(t, blob, c, "u64", n); };
            const auto res = read_col<std::uint32_t>(t, blob, "resource", "u32", n);
            const auto bin = u64("bin"), cyc = u64("cycles"), arr = u64("arrivals"), cmp = u64("completions");
            const auto busy = u64("busy"), idle = u64("idle"), occ = u64("occupancy"), end = u64("occupancy_end");
            std::array<std::vector<std::uint64_t>, kXueStalls> st;
            for (std::size_t s = 0; s < kXueStalls; ++s) st[s] = u64(kStallCols[s]);
            std::vector<XueRecord::Row> rows(n);
            for (std::size_t i = 0; i < n; ++i) {
                XueRecord::Row& r = rows[i];
                r.resource = res[i];
                r.bin = bin[i];
                r.cycles = cyc[i];
                r.arrivals = arr[i];
                r.completions = cmp[i];
                r.busy = busy[i];
                r.idle = idle[i];
                for (std::size_t s = 0; s < kXueStalls; ++s) r.stalls[s] = st[s][i];
                r.occupancy = occ[i];
                r.occupancy_end = end[i];
                if (r.resource >= rec.resources.size())
                    throw RecordError("record: " + dir + ": a row of resource " + std::to_string(r.resource));
                if (i && (rows[i - 1].resource > r.resource || (rows[i - 1].resource == r.resource && rows[i - 1].bin >= r.bin)))
                    throw RecordError("record: " + dir + ": rows not sorted by (resource, bin)");   // counts() bisects them
            }
            rec.levels.push_back(std::move(rows));
        }
        for (const json& t : m.at("clocks")) {
            const std::string blob = slurp(dir + "/" + t.at("file").get<std::string>());
            const std::size_t n = t.at("rows");
            const auto dom = read_col<std::uint32_t>(t, blob, "domain", "u32", n);
            const auto bin = read_col<std::uint64_t>(t, blob, "bin", "u64", n);
            const auto cyc = read_col<std::uint64_t>(t, blob, "cycles", "u64", n);
            std::vector<XueRecord::Clock> clk(n);
            for (std::size_t i = 0; i < n; ++i) {
                if (dom[i] >= rec.domains.size())
                    throw RecordError("record: " + dir + ": a clock of domain " + std::to_string(dom[i]) + ", past the " +
                                      std::to_string(rec.domains.size()) + " domains");
                if (i && (dom[i - 1] > dom[i] || (dom[i - 1] == dom[i] && bin[i - 1] >= bin[i])))
                    throw RecordError("record: " + dir + ": clock rows not sorted by (domain, bin)");
                clk[i] = {dom[i], bin[i], cyc[i]};
            }
            rec.clocks.push_back(std::move(clk));
        }
        if (rec.clocks.size() != rec.levels.size())
            throw RecordError("record: " + dir + ": " + std::to_string(rec.clocks.size()) + " clock levels for its " +
                              std::to_string(rec.levels.size()) + " levels");
        if (m.contains("states")) {
            const json& t = m.at("states");
            const std::string blob = slurp(dir + "/" + t.at("file").get<std::string>());
            const std::size_t n = t.at("rows");
            const auto res = read_col<std::uint32_t>(t, blob, "resource", "u32", n);
            const auto from = read_col<std::uint64_t>(t, blob, "from_ps", "u64", n);
            const auto to = read_col<std::uint64_t>(t, blob, "to_ps", "u64", n);
            const auto cyc = read_col<std::uint64_t>(t, blob, "cycles", "u64", n);
            const auto state = read_col<std::uint8_t>(t, blob, "state", "u8", n);
            const auto cause = read_col<std::uint8_t>(t, blob, "cause", "u8", n);
            rec.has_states = true;
            rec.states_from_ps = m.at("states_from_ps");
            rec.states_to_ps = m.at("states_to_ps");
            for (std::size_t i = 0; i < n; ++i) {
                if (res[i] >= rec.resources.size()) throw RecordError("record: " + dir + ": a state run of resource " + std::to_string(res[i]));
                if (state[i] > 2 || cause[i] >= kXueStalls || to[i] < from[i])   // the writer's rules
                    throw RecordError("record: " + dir + ": state run " + std::to_string(i) + " is malformed (state " +
                                      std::to_string(state[i]) + ", cause " + std::to_string(cause[i]) + ", [" +
                                      std::to_string(from[i]) + ", " + std::to_string(to[i]) + "))");
                rec.states.push_back({res[i], from[i], to[i], cyc[i], state[i], cause[i]});
            }
        }
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json: " + e.what());
    }
    return rec;
}

}  // namespace sw::kpu::program::record
