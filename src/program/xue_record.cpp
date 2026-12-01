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

// Every unsigned column at the narrowest width that holds it (columnar::put_uint, #715).
template <class Rows, class Get>
std::vector<std::uint64_t> column(const Rows& rows, Get get) {
    std::vector<std::uint64_t> v;
    v.reserve(rows.size());
    for (const auto& r : rows) v.push_back(get(r));
    return v;
}

// Level 0's rows. No T and no idle: a row's T is its domain's clock in its bin, and idle is T less busy and
// the stalls, which the reader computes (xue_record.hpp, version 4).
Table rows_table(const std::vector<XueRecord::Row>& rows) {
    Table t;
    t.file = "rows.bin";
    t.rows = rows.size();
    put_uint(t, "resource", column(rows, [](const auto& r) { return r.resource; }));
    put_uint(t, "bin", column(rows, [](const auto& r) { return r.bin; }));
    put_uint(t, "arrivals", column(rows, [](const auto& r) { return r.arrivals; }));
    put_uint(t, "completions", column(rows, [](const auto& r) { return r.completions; }));
    put_uint(t, "busy", column(rows, [](const auto& r) { return r.busy; }));
    for (std::size_t s = 0; s < kXueStalls; ++s)
        put_uint(t, kStallCols[s], column(rows, [s](const auto& r) { return r.stalls[s]; }));
    put_uint(t, "occupancy", column(rows, [](const auto& r) { return r.occupancy; }));
    put_uint(t, "occupancy_end", column(rows, [](const auto& r) { return r.occupancy_end; }));
    return t;
}

Table clock_table(const std::vector<XueRecord::Clock>& clk) {
    Table t;
    t.file = "clocks.bin";
    t.rows = clk.size();
    put_uint(t, "domain", column(clk, [](const auto& c) { return c.domain; }));
    put_uint(t, "bin", column(clk, [](const auto& c) { return c.bin; }));
    put_uint(t, "cycles", column(clk, [](const auto& c) { return c.cycles; }));
    return t;
}

Table states_table(const std::vector<XueRecord::StateRun>& runs) {
    Table t;
    t.file = "states.bin";
    t.rows = runs.size();
    put_uint(t, "resource", column(runs, [](const auto& r) { return r.resource; }));
    put_uint(t, "from_ps", column(runs, [](const auto& r) { return r.from_ps; }));
    put_uint(t, "to_ps", column(runs, [](const auto& r) { return r.to_ps; }));
    put_uint(t, "cycles", column(runs, [](const auto& r) { return r.cycles; }));
    put_uint(t, "state", column(runs, [](const auto& r) { return r.state; }));
    put_uint(t, "cause", column(runs, [](const auto& r) { return r.cause; }));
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
    // Level 0 only (version 4): a reader builds the coarser levels from it.
    if (rec.levels.empty() || rec.clocks.empty())
        throw RecordError("record: an .xue record has no level 0 (" + std::to_string(rec.levels.size()) + " levels, " +
                          std::to_string(rec.clocks.size()) + " clock levels)");
    const std::uint64_t last = rec.end_ps / rec.bin_ps;   // the run's last bin
    for (const auto& r : rec.levels[0]) {
        if (r.resource >= rec.resources.size())
            throw RecordError("record: an .xue row of resource " + std::to_string(r.resource) + ", past the " +
                              std::to_string(rec.resources.size()) + " resources");
        if (r.bin > last)
            throw RecordError("record: an .xue row in bin " + std::to_string(r.bin) + ", past the run's last, " +
                              std::to_string(last));
    }
    for (const auto& c : rec.clocks[0]) {
        if (c.domain >= rec.domains.size())
            throw RecordError("record: an .xue clock of domain " + std::to_string(c.domain) + ", past the " +
                              std::to_string(rec.domains.size()) + " domains");
        if (c.bin > last)
            throw RecordError("record: an .xue clock in bin " + std::to_string(c.bin) + ", past the run's last, " +
                              std::to_string(last));
    }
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
    m["rows"] = write_table(rows_table(rec.levels[0]), dir);
    m["clocks"] = write_table(clock_table(rec.clocks[0]), dir);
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
        const std::uint64_t last = rec.end_ps / rec.bin_ps;   // the run's last bin: the top level's one
        // build_pyramid sums level 0 into 64 bits. A coarse bin's sum is at most its run's total, so the run's
        // totals must fit: each domain's clocks, and each resource's arrivals, completions and occupancy (busy and
        // the stalls are within the clocks). #722's review.
        const auto add = [&](std::uint64_t& total, std::uint64_t n, const std::string& what) {
            if (n > ~std::uint64_t{0} - total)
                throw RecordError("record: " + dir + ": " + what + " sum past 2^64 over the run; a coarser level would wrap");
            total += n;
        };
        std::vector<std::uint64_t> clock_total(rec.domains.size());
        {
            const json& t = m.at("clocks");
            const std::string blob = slurp(dir + "/" + t.at("file").get<std::string>());
            const std::size_t n = t.at("rows");
            const auto dom = read_uint(t, blob, "domain", n);
            const auto bin = read_uint(t, blob, "bin", n);
            const auto cyc = read_uint(t, blob, "cycles", n);
            std::vector<XueRecord::Clock> clk(n);
            for (std::size_t i = 0; i < n; ++i) {
                if (dom[i] >= rec.domains.size())
                    throw RecordError("record: " + dir + ": a clock of domain " + std::to_string(dom[i]) + ", past the " +
                                      std::to_string(rec.domains.size()) + " domains");
                if (i && (dom[i - 1] > dom[i] || (dom[i - 1] == dom[i] && bin[i - 1] >= bin[i])))
                    throw RecordError("record: " + dir + ": clock rows not sorted by (domain, bin)");
                if (bin[i] > last)
                    throw RecordError("record: " + dir + ": a clock in bin " + std::to_string(bin[i]) + ", past the run's last, " +
                                      std::to_string(last));
                add(clock_total[dom[i]], cyc[i], "domain " + std::to_string(dom[i]) + "'s clocks");
                clk[i] = {static_cast<std::uint32_t>(dom[i]), bin[i], cyc[i]};
            }
            rec.clocks.push_back(std::move(clk));
        }
        {
            const json& t = m.at("rows");
            const std::size_t k = 0;
            const std::string blob = slurp(dir + "/" + t.at("file").get<std::string>());
            const std::size_t n = t.at("rows");
            const auto u = [&](const char* c) { return read_uint(t, blob, c, n); };
            const auto res = u("resource"), bin = u("bin"), arr = u("arrivals"), cmp = u("completions");
            const auto busy = u("busy"), occ = u("occupancy"), end = u("occupancy_end");
            std::array<std::vector<std::uint64_t>, kXueStalls> st;
            for (std::size_t s = 0; s < kXueStalls; ++s) st[s] = u(kStallCols[s]);
            std::vector<XueRecord::Row> rows(n);
            std::array<std::uint64_t, 3> total{};   // the current resource's arrivals, completions, occupancy
            for (std::size_t i = 0; i < n; ++i) {
                if (res[i] >= rec.resources.size())
                    throw RecordError("record: " + dir + ": a row of resource " + std::to_string(res[i]));
                XueRecord::Row& r = rows[i];
                r.resource = static_cast<std::uint32_t>(res[i]);
                r.bin = bin[i];
                r.arrivals = arr[i];
                r.completions = cmp[i];
                r.busy = busy[i];
                for (std::size_t s = 0; s < kXueStalls; ++s) r.stalls[s] = st[s][i];
                r.occupancy = occ[i];
                r.occupancy_end = end[i];
                if (i && rows[i - 1].resource != r.resource) total = {};
                const std::string who = "resource " + std::to_string(r.resource) + "'s ";
                add(total[0], r.arrivals, who + "arrivals");
                add(total[1], r.completions, who + "completions");
                add(total[2], r.occupancy, who + "occupancy");
                if (i && (rows[i - 1].resource > r.resource || (rows[i - 1].resource == r.resource && rows[i - 1].bin >= r.bin)))
                    throw RecordError("record: " + dir + ": rows not sorted by (resource, bin)");   // counts() bisects them
                if (r.bin > last)
                    throw RecordError("record: " + dir + ": a row in bin " + std::to_string(r.bin) + ", past the run's last, " +
                                      std::to_string(last));
                // T: the domain's clock in the bin; idle: T less busy and the stalls (version 3 stores neither).
                // Each count is checked against what the clock leaves, so no sum can wrap past the check.
                r.cycles = rec.clock_at(k, rec.resources[r.resource].domain, r.bin);
                std::uint64_t left = r.cycles;
                const auto take = [&](std::uint64_t n, const char* what) {
                    if (n > left)
                        throw RecordError("record: " + dir + ": level " + std::to_string(k) + " row " + std::to_string(i) +
                                          " counts " + std::to_string(n) + " " + what + " cycles, past the " +
                                          std::to_string(left) + " its domain's " + std::to_string(r.cycles) +
                                          " in the bin leave");
                    left -= n;
                };
                take(r.busy, "busy");
                for (std::size_t s = 0; s < kXueStalls; ++s) take(r.stalls[s], kStallCols[s]);
                r.idle = left;
            }
            rec.levels.push_back(std::move(rows));
        }
        // The coarser levels: sums of level 0, built here rather than stored (version 4). Each is within its
        // clocks because level 0 is: a level-k row sums rows each within its own bin's clock.
        rec.build_pyramid();
        if (m.contains("states")) {
            const json& t = m.at("states");
            const std::string blob = slurp(dir + "/" + t.at("file").get<std::string>());
            const std::size_t n = t.at("rows");
            const auto res = read_uint(t, blob, "resource", n);
            const auto from = read_uint(t, blob, "from_ps", n);
            const auto to = read_uint(t, blob, "to_ps", n);
            const auto cyc = read_uint(t, blob, "cycles", n);
            const auto state = read_uint(t, blob, "state", n);
            const auto cause = read_uint(t, blob, "cause", n);
            rec.has_states = true;
            rec.states_from_ps = m.at("states_from_ps");
            rec.states_to_ps = m.at("states_to_ps");
            for (std::size_t i = 0; i < n; ++i) {
                if (res[i] >= rec.resources.size()) throw RecordError("record: " + dir + ": a state run of resource " + std::to_string(res[i]));
                if (state[i] > 2 || cause[i] >= kXueStalls || to[i] < from[i])   // the writer's rules
                    throw RecordError("record: " + dir + ": state run " + std::to_string(i) + " is malformed (state " +
                                      std::to_string(state[i]) + ", cause " + std::to_string(cause[i]) + ", [" +
                                      std::to_string(from[i]) + ", " + std::to_string(to[i]) + "))");
                rec.states.push_back({static_cast<std::uint32_t>(res[i]), from[i], to[i], cyc[i], static_cast<std::uint8_t>(state[i]),
                                      static_cast<std::uint8_t>(cause[i])});
            }
        }
    } catch (const json::exception& e) {
        throw RecordError("record: " + dir + "/manifest.json: " + e.what());
    }
    return rec;
}

}  // namespace sw::kpu::program::record
