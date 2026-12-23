// ============================================================================
// tests/cycle/test_cycle_aflow_recorder.cpp
// The PE-array dataflow record, aflow (#836; docs/plans/pe-array-dataflow-view.md §5, 1 to 3): the record is the
// array's and the Streamer's own state, the RTL's clocks are measured from it (never the other way round), and its
// window and cap record exactly what they say. The rig's array keeps its log (macs(), launches()), the record's
// independent witness; a machine run's arrays keep none, so there the record answers to the counters.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "array_rig.hpp"

#include <sw/kpu/cycle/record/aflow_recorder.hpp>
#include <sw/kpu/cycle/system/machine_run.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/gen/distributed_reduction.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace sw::kpu::cycle;
using namespace sw::kpu::cycle::test;
using Catch::Matchers::ContainsSubstring;
using sw::kpu::isa::MatrixID;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;

namespace {

constexpr Picoseconds kLimit = 1'000'000'000;

// The record's streams, read back as the view and the checker will: little-endian, fixed width.
struct Reader {
    const std::vector<std::uint8_t>& b;
    std::size_t at = 0;
    [[nodiscard]] bool done() const { return at >= b.size(); }
    std::uint32_t u8() { return b.at(at++); }
    std::uint32_t u16() {
        const std::uint32_t v = b.at(at) | (std::uint32_t(b.at(at + 1)) << 8);
        at += 2;
        return v;
    }
    std::uint32_t u32() {
        std::uint32_t v = 0;
        for (unsigned i = 0; i < 4; ++i) v |= std::uint32_t(b.at(at + i)) << (8 * i);
        at += 4;
        return v;
    }
};
struct RowR {
    std::uint32_t issued, returned, written, first_out, last_out;
    char side;
    std::uint32_t lane, command, slot, l2_row, elements, flags, words_at;
};
struct PeR {
    std::uint32_t clock = 0, row = 0, col = 0, loc = 0, flags = 0, command = 0, k = 0, origin = 0, value = 0;
};
struct LaneR {
    std::uint32_t clock = 0, lane = 0, left = 0, command = 0, credit = 0, loaded = 0, streamed_k = 0;
};
struct EdgeR {
    std::uint32_t clock, edge, index, command, k_or_row, flags, value;
};
// A command's firing (version 3, #879): its clock, and each gate's (kAflowNever: not the command's).
struct FireR {
    std::uint32_t fired = 0, order = 0, interval = 0, a = 0, b = 0, init = 0, halo = 0, slot = 0, drain = 0, buffer = 0;
    std::uint32_t command = 0, binding = 0;
    [[nodiscard]] std::vector<std::uint32_t> gates() const { return {order, interval, a, b, init, halo, slot, drain, buffer}; }
};
struct Decoded {
    std::vector<FireR> fires;
    std::vector<RowR> rows;
    std::vector<PeR> pes;
    std::vector<LaneR> lanes;
    std::vector<EdgeR> edges;
    std::vector<std::uint32_t> words;
    // Row `w`'s word k (version 2): the words stream at the row's words_at.
    [[nodiscard]] std::uint32_t word(const RowR& w, std::uint32_t k) const {
        REQUIRE(w.words_at != kAflowNever);
        REQUIRE(k < w.elements);
        return words.at(std::size_t(w.words_at) + k);
    }
};
Decoded decode(const AflowRecord& r, std::uint32_t node, std::uint32_t lanes_per_frame) {
    Decoded d;
    const std::string base = "node" + std::to_string(node);
    Reader rows{r.streams.at(base + ".rows")};
    REQUIRE(rows.b.size() % kAflowRowBytes == 0);
    while (!rows.done()) {
        RowR w{};
        w.issued = rows.u32();
        w.returned = rows.u32();
        w.written = rows.u32();
        w.first_out = rows.u32();
        w.last_out = rows.u32();
        w.side = static_cast<char>(rows.u8());
        w.lane = rows.u16();
        w.command = rows.u16();
        w.slot = rows.u16();
        w.l2_row = rows.u16();
        w.elements = rows.u16();
        w.flags = rows.u8();
        w.words_at = rows.u32();
        d.rows.push_back(w);
    }
    Reader pes{r.streams.at(base + ".pes")};
    while (!pes.done()) {
        const std::uint32_t clock = pes.u32(), n = pes.u32();
        REQUIRE(n > 0);   // a frame is written only for a clock that holds something
        for (std::uint32_t i = 0; i < n; ++i) {
            PeR e;
            e.clock = clock;
            e.row = pes.u16();
            e.col = pes.u16();
            e.loc = pes.u8();
            e.flags = pes.u8();
            e.command = pes.u16();
            e.k = pes.u16();
            e.origin = pes.u16();
            e.value = pes.u32();
            d.pes.push_back(e);
        }
    }
    Reader lanes{r.streams.at(base + ".lanes")};
    REQUIRE(lanes.b.size() % (4 + std::size_t(lanes_per_frame) * kAflowLaneBytes) == 0);
    while (!lanes.done()) {
        const std::uint32_t clock = lanes.u32();
        for (std::uint32_t i = 0; i < lanes_per_frame; ++i) {
            LaneR l;
            l.clock = clock;
            l.lane = i;
            l.left = lanes.u16();
            l.command = lanes.u16();
            l.credit = lanes.u8();
            l.loaded = lanes.u8();
            l.streamed_k = lanes.u16();
            d.lanes.push_back(l);
        }
    }
    Reader edges{r.streams.at(base + ".edges")};
    REQUIRE(edges.b.size() % kAflowEdgeBytes == 0);
    while (!edges.done()) {
        EdgeR e{};
        e.clock = edges.u32();
        e.edge = edges.u8();
        e.index = edges.u16();
        e.command = edges.u16();
        e.k_or_row = edges.u16();
        e.flags = edges.u8();
        e.value = edges.u32();
        d.edges.push_back(e);
    }
    Reader words{r.streams.at(base + ".words")};
    REQUIRE(words.b.size() % 4 == 0);
    while (!words.done()) d.words.push_back(words.u32());
    Reader fires{r.streams.at(base + ".fires")};
    REQUIRE(fires.b.size() % kAflowFireBytes == 0);
    while (!fires.done()) {
        FireR f;
        for (std::uint32_t* v : {&f.fired, &f.order, &f.interval, &f.a, &f.b, &f.init, &f.halo, &f.slot, &f.drain, &f.buffer})
            *v = fires.u32();
        f.command = fires.u16();
        f.binding = fires.u16();
        d.fires.push_back(f);
    }
    return d;
}

// What every fire holds to (aflow_check.py A13): in command order, at the latest of its gates, binding exactly the
// gates that held at its clock.
void check_fires(const Decoded& d) {
    for (std::size_t i = 0; i < d.fires.size(); ++i) {
        const FireR& f = d.fires[i];
        CAPTURE(i, f.fired);
        CHECK(f.command == i);
        CHECK(f.order == (i == 0 ? 0 : d.fires[i - 1].fired + 1));
        std::uint32_t latest = 0, binding = 0;
        const std::vector<std::uint32_t> g = f.gates();
        for (std::size_t k = 0; k < g.size(); ++k) {
            if (g[k] == kAflowNever) continue;
            CHECK(g[k] <= f.fired);
            latest = std::max(latest, g[k]);
            if (g[k] == f.fired) binding |= 1u << k;
        }
        CHECK(latest == f.fired);
        CHECK((f.binding & ~std::uint32_t(aflow_gate::merge)) == binding);
    }
}

// The whole path's rig (test_cycle_pe_array.cpp): A (4 x 16 blocks) and B in L2, a chain of `blocks` commands. One
// vector an L2 row: a command's 4 lanes of 4 vectors are 16 rows, lane m's vector v in row 16n + 4v + m.
struct Chain {
    ArrayRig rig;
    static constexpr std::uint32_t kSpan = 16;
    explicit Chain(std::uint32_t blocks) : rig(program(blocks), commands(blocks), ArrayRig::Options{}) {
        constexpr std::uint64_t kA = 0x10000, kB = 0x20000;
        for (std::uint32_t n = 0; n < blocks; ++n) {
            std::vector<std::vector<std::uint8_t>> la(4, std::vector<std::uint8_t>(16)), lb = la;
            for (std::uint32_t m = 0; m < 4; ++m)
                for (std::uint32_t k = 0; k < 16; ++k) {
                    la[m][k] = static_cast<std::uint8_t>(m * 7 + k + n);
                    lb[m][k] = static_cast<std::uint8_t>(m * 3 + 2 * k + n);
                }
            load_vectors(rig.l3, kA + std::uint64_t(n) * kSpan * 16, la, 4, 16);
            load_vectors(rig.l3, kB + std::uint64_t(n) * kSpan * 16, lb, 4, 16);
        }
    }
    static constexpr std::uint64_t kA = 0x10000, kB = 0x20000;
    static TileID ta() { return TileID{MatrixID::A, 0, 0, 0}; }
    static TileID tb() { return TileID{MatrixID::B, 0, 0, 0}; }
    static L2Program program(std::uint32_t blocks) {
        L2Program p{l2_move(0, ta(), kA, 16, kSpan * blocks), l2_move(1, tb(), kB, 16, kSpan * blocks)};
        for (std::uint32_t n = 0; n < blocks; ++n) {
            p.push_back(l2_feed(0, ta(), kSpan));
            p.push_back(l2_feed(1, tb(), kSpan));
        }
        p.push_back(l2_release(0, ta()));
        p.push_back(l2_release(1, tb()));
        return p;
    }
    static StreamerProgram commands(std::uint32_t blocks) {
        StreamerProgram cmds;
        for (std::uint32_t n = 0; n < blocks; ++n)
            cmds.push_back({{0, ta(), n * kSpan, 4}, {1, tb(), n * kSpan, 4}, 16, n == 0, n + 1 == blocks, std::nullopt});
        return cmds;
    }
};

}  // namespace

TEST_CASE("aflow: the record is the array's and the Streamer's own state", "[cycle][aflow]") {
    const std::uint32_t blocks = 3;
    Chain c(blocks);
    ArrayRig& r = c.rig;
    AflowRecorder rec(AflowWindow{}, r.kpu.period_ps(), "test");
    rec.attach(0, "array", r.array, r.st);
    REQUIRE(r.sim.run_until_idle(kLimit));
    rec.detach();
    const AflowRecord ar = rec.finish(r.kpu.cycle());
    CHECK_FALSE(rec.truncated_at());
    const std::uint32_t R = 4, C = 4, D = r.st.config().read_delay;
    const Decoded d = decode(ar, 0, R + C);

    SECTION("every A entry is a MAC the array logged, and every MAC is an A entry, with its B") {
        std::set<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> a, b, macs;
        for (const PeR& e : d.pes) {
            if (e.loc == std::uint32_t(AflowLoc::A)) a.insert({e.clock, e.row, e.col, e.command, e.k});
            if (e.loc == std::uint32_t(AflowLoc::B)) b.insert({e.clock, e.row, e.col, e.command, e.k});
        }
        for (const auto& m : r.array.macs()) macs.insert({std::uint32_t(m.at), m.row, m.col, m.command, m.k});
        CHECK(a == macs);
        CHECK(b == macs);   // the tile fills the array: every MAC has its B, of the same command and element
        // The accumulator is live at every MAC, and the reduction's first product is flagged first.
        std::size_t firsts = 0, acc_at_mac = 0;
        for (const PeR& e : d.pes)
            if (e.loc == std::uint32_t(AflowLoc::Acc)) {
                acc_at_mac += macs.count({e.clock, e.row, e.col, e.command, e.k});
                firsts += (e.flags & aflow_flag::first) != 0;
            }
        CHECK(acc_at_mac == macs.size());
        CHECK(firsts == std::size_t(R) * C);   // one reduction a PE, over the chain
    }
    SECTION("every result leaves the north edge where and when the array's log says") {
        std::set<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> out, launched;
        for (const EdgeR& e : d.edges)
            if (e.edge == std::uint32_t(AflowEdge::NorthOut)) out.insert({e.clock, e.index, e.k_or_row, e.command});
        for (const auto& l : r.array.launches()) launched.insert({std::uint32_t(l.left), l.col, l.row, l.command});
        CHECK(out == launched);
        // A result passing north is in the north register of each PE above its own, one row a clock.
        for (const auto& l : r.array.launches())
            for (std::uint32_t i = 0; i < l.row; ++i) {
                CAPTURE(l.row, l.col, i);
                const std::uint32_t at = std::uint32_t(l.at) + (l.row - i);
                CHECK(std::any_of(d.pes.begin(), d.pes.end(), [&](const PeR& e) {
                    return e.loc == std::uint32_t(AflowLoc::North) && e.clock == at && e.row == i && e.col == l.col &&
                           e.origin == l.row && e.command == l.command;
                }));
            }
    }
    SECTION("the rows are the Streamer's reads, one for one, written D clocks after their reads") {
        const auto& issues = r.st.issues();
        REQUIRE(d.rows.size() == issues.size());
        Cycle slack = ~Cycle{0};
        for (std::size_t i = 0; i < issues.size(); ++i) {
            const RowR& w = d.rows[i];
            CAPTURE(i);
            CHECK(w.issued == issues[i].at);
            CHECK(w.side == issues[i].side);
            CHECK(w.lane == issues[i].lane);
            CHECK(w.command == issues[i].command);
            CHECK(w.written == w.issued + D);
            CHECK(w.returned <= w.written);
            CHECK(w.elements == 4);                        // one vector: the lane's depth, the array's side
            CHECK(w.first_out == w.written + 1);           // the stream starts the clock after the parallel write
            CHECK(w.last_out == w.written + w.elements);   // one element a clock
            slack = std::min<Cycle>(slack, w.written - w.returned);
            // Lane m's vector v of command n is read at a + 1 + m + 4v, a the clock the command fired.
            CHECK(w.issued == r.st.records()[w.command].accepted + 1 + w.lane + 4 * issues[i].v);
        }
        CHECK(slack == D - r.st.max_round_trip());   // the narrowest slack is the read pipeline's spare depth
    }
    SECTION("the lanes' loads and seamless writes are the stream buffers' own counts") {
        std::map<std::uint32_t, std::uint64_t> loads, seamless;
        for (const LaneR& l : d.lanes) loads[l.lane] += l.loaded;
        for (const RowR& w : d.rows)
            seamless[(w.side == 'A' ? 0u : R) + w.lane] += (w.flags & aflow_row_flag::seamless) != 0;
        for (std::uint32_t m = 0; m < R; ++m) {
            CAPTURE(m);
            CHECK(loads[m] == r.st.a_lanes().stats(m).loads);
            CHECK(loads[R + m] == r.st.b_lanes().stats(m).loads);
            CHECK(seamless[m] == r.st.a_lanes().stats(m).seamless);
            CHECK(seamless[R + m] == r.st.b_lanes().stats(m).seamless);
            CHECK(seamless[m] == 4 * blocks - 1);   // the chain's vectors, 4 a command, stream with no gap
        }
        // While a lane streams, its left falls by one a clock, and the element it streamed is named.
        std::map<std::uint32_t, LaneR> prev;
        for (const LaneR& l : d.lanes) {
            const auto p = prev.find(l.lane);
            if (p != prev.end() && p->second.clock + 1 == l.clock && !l.loaded && p->second.left > 0) {
                CAPTURE(l.clock, l.lane);
                CHECK(l.left + 1 == p->second.left);
                CHECK(l.streamed_k == 4 - p->second.left);   // its place in the vector written
            }
            prev[l.lane] = l;
        }
    }
    SECTION("the orientation, measured: A enters west, B north, element k at PE(i, j) at s + 1 + i + j + k") {
        // s: the clock row 0's first element of command 0 enters the west edge, read from the record.
        Cycle s = 0;
        bool found = false;
        for (const EdgeR& e : d.edges)
            if (e.edge == std::uint32_t(AflowEdge::West) && e.index == 0 && e.command == 0 && e.k_or_row == 0) {
                s = e.clock;
                found = true;
                break;
            }
        REQUIRE(found);
        const std::uint32_t K = 16;
        for (const PeR& e : d.pes) {
            if (e.command != 0 || (e.loc != std::uint32_t(AflowLoc::A) && e.loc != std::uint32_t(AflowLoc::B))) continue;
            CAPTURE(e.row, e.col, e.k, e.loc);
            CHECK(e.clock == s + 1 + e.row + e.col + e.k);
        }
        // Element k of lane m enters its edge the clock after it leaves its stream buffer: a link of one clock.
        for (const EdgeR& e : d.edges) {
            if (e.edge != std::uint32_t(AflowEdge::West) && e.edge != std::uint32_t(AflowEdge::NorthIn)) continue;
            const char side = e.edge == std::uint32_t(AflowEdge::West) ? 'A' : 'B';
            const auto w = std::find_if(d.rows.begin(), d.rows.end(), [&](const RowR& x) {
                return x.side == side && x.lane == e.index && x.command == e.command;
            });
            REQUIRE(w != d.rows.end());
            CAPTURE(e.clock, e.edge, e.index, e.command, e.k_or_row);
            CHECK(e.clock == w->written + 2 + e.k_or_row);
        }
        // Column j carries row i's result at s + K + j + 2i (one command's reduction, the chain's whole K).
        const Cycle s0 = s;
        for (const EdgeR& e : d.edges)
            if (e.edge == std::uint32_t(AflowEdge::NorthOut))
                CHECK(e.clock == s0 + K * blocks + e.index + 2 * e.k_or_row);
    }
}

TEST_CASE("aflow: each command's fire is the Streamer's, with the clock each gate held (version 3)", "[cycle][aflow]") {
    // A chain of 3 commands on one A and one B residency: both tiles arrive once, so command 0 waits on them and the
    // rest on the interval, the L1 credit (I = max(K, h, w) = 16).
    const std::uint32_t blocks = 3;
    Chain c(blocks);
    ArrayRig& r = c.rig;
    AflowRecorder rec(AflowWindow{}, r.kpu.period_ps(), "test");
    rec.attach(0, "array", r.array, r.st);
    REQUIRE(r.sim.run_until_idle(kLimit));
    rec.detach();
    const AflowRecord ar = rec.finish(r.kpu.cycle());
    const Decoded d = decode(ar, 0, 8);
    REQUIRE(d.fires.size() == blocks);
    CHECK(ar.manifest["nodes"][0]["counts"]["fires"] == blocks);
    CHECK(ar.manifest["version"] == kAflowVersion);
    CHECK(ar.manifest["nodes"][0]["receiver"].is_null());   // no Combiner attached: no result side
    CHECK(ar.streams.at("node0.results").empty());
    check_fires(d);
    for (std::uint32_t n = 0; n < blocks; ++n) {
        const FireR& f = d.fires[n];
        CAPTURE(n);
        CHECK(f.fired == r.st.records().at(n).accepted);   // the Streamer's own record of when it fired
        // Its first row is read the clock after (aflow_check.py A14).
        std::uint32_t first = kAflowNever;
        for (const RowR& w : d.rows)
            if (w.command == n) first = std::min(first, w.issued);
        CHECK(first == f.fired + 1);
        CHECK(f.a == d.fires[0].a);   // one residency each: its token arrived once
        CHECK(f.b == d.fires[0].b);
        CHECK(f.init == kAflowNever);
        CHECK(f.halo == kAflowNever);
        CHECK(f.slot == kAflowNever);     // no result tile
        CHECK(f.buffer == kAflowNever);   // not a vector command
        CHECK((f.drain != kAflowNever) == (n + 1 == blocks));   // only the reduction's last
    }
    CHECK((d.fires[0].binding & (aflow_gate::a | aflow_gate::b)) != 0);   // the first waited on its tiles
    for (std::uint32_t n = 1; n < blocks; ++n) {
        CHECK(d.fires[n].interval == d.fires[n - 1].fired + 16);
        CHECK(d.fires[n].binding == aflow_gate::interval);   // the rest, on the L1 credit alone
    }
    const auto& cmds = ar.manifest["nodes"][0]["commands"];
    CHECK(cmds[0]["operands"]["a"]["slot"] == 0);
    CHECK(cmds[0]["operands"]["b"]["slot"] == 1);
    CHECK_FALSE(cmds[0]["operands"].contains("init"));
    CHECK(cmds[0]["result_tile"].is_null());
}

TEST_CASE("aflow: each location holds the value the array computes with (version 2)", "[cycle][aflow]") {
    const std::uint32_t blocks = 3;
    Chain c(blocks);
    ArrayRig& r = c.rig;
    AflowRecorder rec(AflowWindow{}, r.kpu.period_ps(), "test");
    rec.attach(0, "array", r.array, r.st);
    REQUIRE(r.sim.run_until_idle(kLimit));
    rec.detach();
    const AflowRecord ar = rec.finish(r.kpu.cycle());
    const std::uint32_t R = 4, C = 4, K = 16;
    const Decoded d = decode(ar, 0, R + C);
    CHECK(ar.manifest["version"] == kAflowVersion);   // later versions keep version 2's values, 3's fires, 4's result side
    CHECK(ar.manifest["nodes"][0]["a_lane_depth"] == R);   // the stream buffers as deep as the array's sides
    CHECK(ar.manifest["nodes"][0]["b_lane_depth"] == C);
    CHECK(ar.manifest["nodes"][0]["values"] == nlohmann::json{{"element", "int8"}, {"accumulator", "int32"}});
    CHECK(ar.manifest["nodes"][0]["counts"]["words"] == d.words.size());

    // The rig's operands, as Chain loads them into L3: A row m of block n, element k; B the same.
    const auto a_of = [](std::uint32_t n, std::uint32_t m, std::uint32_t k) { return (m * 7 + k + n) & 0xFFu; };
    const auto b_of = [](std::uint32_t n, std::uint32_t m, std::uint32_t k) { return (m * 3 + 2 * k + n) & 0xFFu; };
    // A lane's rows of a command are its vectors in turn, 4 elements each: element k is in vector k / 4.
    const auto vector_of = [&](const RowR& w) {
        std::uint32_t v = 0;
        for (const RowR& x : d.rows) {
            if (&x == &w) break;
            v += x.side == w.side && x.lane == w.lane && x.command == w.command;
        }
        return v;
    };
    const auto row_of = [&](char side, std::uint32_t lane, std::uint32_t command, std::uint32_t k) {
        std::uint32_t v = 0;
        for (const RowR& x : d.rows)
            if (x.side == side && x.lane == lane && x.command == command && v++ == k / 4) return x;
        FAIL("no row of " << side << " lane " << lane << " command " << command << " holds element " << k);
        return RowR{};
    };

    SECTION("each row's words are the elements L3 held") {
        REQUIRE(d.rows.size() == std::size_t(blocks) * (R + C) * (K / 4));
        for (const RowR& w : d.rows) {
            const std::uint32_t k0 = 4 * vector_of(w);
            for (std::uint32_t k = 0; k < w.elements; ++k) {
                CAPTURE(w.side, w.lane, w.command, k0, k);
                CHECK(d.word(w, k) == (w.side == 'A' ? a_of(w.command, w.lane, k0 + k) : b_of(w.command, w.lane, k0 + k)));
            }
        }
    }
    SECTION("an operand carries its row's element, at the edge and through every PE") {
        std::size_t seen = 0;
        for (const EdgeR& e : d.edges) {
            if (e.edge != std::uint32_t(AflowEdge::West) && e.edge != std::uint32_t(AflowEdge::NorthIn)) continue;
            const char side = e.edge == std::uint32_t(AflowEdge::West) ? 'A' : 'B';
            CAPTURE(e.clock, e.edge, e.index, e.command, e.k_or_row);
            CHECK(e.value == d.word(row_of(side, e.index, e.command, e.k_or_row), e.k_or_row % 4));
            ++seen;
        }
        CHECK(seen == std::size_t(blocks) * K * (R + C));
        for (const PeR& e : d.pes) {
            if (e.loc != std::uint32_t(AflowLoc::A) && e.loc != std::uint32_t(AflowLoc::B)) continue;
            CAPTURE(e.clock, e.row, e.col, e.loc, e.command, e.k);
            CHECK(e.value == (e.loc == std::uint32_t(AflowLoc::A) ? a_of(e.command, e.row, e.k) : b_of(e.command, e.col, e.k)));
        }
    }
    SECTION("the accumulator holds its partial sum, and the result that leaves is its last") {
        // The partial sum of PE(i, j) through block n's element k: the chain is one reduction.
        const auto sum_to = [&](std::uint32_t i, std::uint32_t j, std::uint32_t n, std::uint32_t k) {
            std::int64_t s = 0;
            for (std::uint32_t nn = 0; nn <= n; ++nn)
                for (std::uint32_t kk = 0; kk < (nn == n ? k + 1 : K); ++kk)
                    s += std::int64_t(std::int8_t(a_of(nn, i, kk))) * std::int8_t(b_of(nn, j, kk));
            return static_cast<std::uint32_t>(s);
        };
        std::size_t products = 0;
        for (const PeR& e : d.pes) {
            if (e.loc != std::uint32_t(AflowLoc::Acc)) continue;
            CAPTURE(e.clock, e.row, e.col, e.command, e.k);
            CHECK(e.value == sum_to(e.row, e.col, e.command, e.k));   // a product clock's, or the sum it holds
            ++products;
        }
        CHECK(products >= std::size_t(blocks) * K * R * C);
        std::size_t results = 0;
        for (const EdgeR& e : d.edges)
            if (e.edge == std::uint32_t(AflowEdge::NorthOut)) {
                CAPTURE(e.index, e.k_or_row);
                CHECK(e.value == sum_to(e.k_or_row, e.index, blocks - 1, K - 1));
                ++results;
            }
        CHECK(results == std::size_t(R) * C);
        for (const auto& l : r.array.launches()) {
            CAPTURE(l.row, l.col);
            CHECK(static_cast<std::uint32_t>(l.value) == sum_to(l.row, l.col, blocks - 1, K - 1));
        }
        // A result passing north carries its value.
        for (const PeR& e : d.pes)
            if (e.loc == std::uint32_t(AflowLoc::North)) CHECK(e.value == sum_to(e.origin, e.col, blocks - 1, K - 1));
    }
}

TEST_CASE("aflow: a recorder changes nothing the run does", "[cycle][aflow]") {
    Chain plain(2), recorded(2);
    AflowRecorder rec(AflowWindow{}, recorded.rig.kpu.period_ps(), "test");
    rec.attach(0, "array", recorded.rig.array, recorded.rig.st);
    REQUIRE(plain.rig.sim.run_until_idle(kLimit));
    REQUIRE(recorded.rig.sim.run_until_idle(kLimit));
    rec.detach();
    CHECK(plain.rig.sim.now() == recorded.rig.sim.now());
    REQUIRE(plain.rig.array.macs().size() == recorded.rig.array.macs().size());
    for (std::size_t i = 0; i < plain.rig.array.macs().size(); ++i) {
        const auto& x = plain.rig.array.macs()[i];
        const auto& y = recorded.rig.array.macs()[i];
        CHECK(std::tie(x.at, x.row, x.col, x.command, x.k) == std::tie(y.at, y.row, y.col, y.command, y.k));
    }
    REQUIRE(plain.rig.array.launches().size() == recorded.rig.array.launches().size());
    for (std::size_t i = 0; i < plain.rig.array.launches().size(); ++i) {
        CHECK(plain.rig.array.launches()[i].left == recorded.rig.array.launches()[i].left);
        CHECK(plain.rig.array.launches()[i].value == recorded.rig.array.launches()[i].value);
    }
    CHECK(plain.rig.array.counters().counts().busy == recorded.rig.array.counters().counts().busy);
}

TEST_CASE("aflow: the window records only its clocks, and a cap stops the recording, saying where", "[cycle][aflow]") {
    SECTION("from and to") {
        // A window of 20 clocks from 5 after the array's first multiply, the clock a plain run of the chain shows.
        Chain plain(2);
        REQUIRE(plain.rig.sim.run_until_idle(kLimit));
        REQUIRE_FALSE(plain.rig.array.macs().empty());
        const std::uint32_t from = static_cast<std::uint32_t>(plain.rig.array.macs().front().at) + 5, to = from + 20;
        Chain c(2);
        AflowWindow w;
        w.from = from;
        w.to = to;
        AflowRecorder rec(w, c.rig.kpu.period_ps(), "test");
        rec.attach(0, "array", c.rig.array, c.rig.st);
        REQUIRE(c.rig.sim.run_until_idle(kLimit));
        rec.detach();
        const AflowRecord ar = rec.finish(c.rig.kpu.cycle());
        const Decoded d = decode(ar, 0, 8);
        REQUIRE_FALSE(d.pes.empty());
        for (const PeR& e : d.pes) CHECK((e.clock >= from && e.clock < to));
        for (const LaneR& l : d.lanes) CHECK((l.clock >= from && l.clock < to));
        for (const EdgeR& e : d.edges) CHECK((e.clock >= from && e.clock < to));
        CHECK(d.rows.size() == c.rig.st.issues().size());   // the rows are whole, whatever the window
        CHECK(ar.manifest["window"]["from"] == from);
        CHECK(ar.manifest["window"]["to"] == to);
        CHECK(ar.manifest["truncated_at"].is_null());
    }
    SECTION("a cap that is too small") {
        Chain c(2);
        AflowWindow w;
        w.cap_bytes = 2000;
        AflowRecorder rec(w, c.rig.kpu.period_ps(), "test");
        rec.attach(0, "array", c.rig.array, c.rig.st);
        REQUIRE(c.rig.sim.run_until_idle(kLimit));   // the run goes on; the recording stops
        rec.detach();
        const AflowRecord ar = rec.finish(c.rig.kpu.cycle());
        REQUIRE(rec.truncated_at());
        CHECK(ar.manifest["truncated_at"] == *rec.truncated_at());
        CHECK(ar.bytes() <= 2000);
        const Decoded d = decode(ar, 0, 8);
        for (const PeR& e : d.pes) CHECK(e.clock <= *rec.truncated_at());
    }
    SECTION("an empty window and a cap of nothing are refused") {
        AflowWindow w;
        w.from = w.to = 5;
        CHECK_THROWS_WITH(AflowRecorder(w, 1000, "test"), ContainsSubstring("an empty clock window"));
        AflowWindow z;
        z.cap_bytes = 0;
        CHECK_THROWS_WITH(AflowRecorder(z, 1000, "test"), ContainsSubstring("a cap of 0 bytes"));
    }
}

TEST_CASE("aflow: a row the recorder cannot hold stops the recording, and the run goes on", "[cycle][aflow]") {
    // The third row's append fails as an allocation would. The recording stops at that read, keeping the two rows
    // before it; the reads after it are counted dropped, in sequence, so none of them throws (CodeRabbit on #842).
    Chain plain(2), c(2);
    REQUIRE(c.rig.st.issues().empty());
    AflowRecorder rec(AflowWindow{}, c.rig.kpu.period_ps(), "test");
    rec.attach(0, "array", c.rig.array, c.rig.st);
    detail::aflow_fail_row = 3;
    bool ran = false;
    REQUIRE_NOTHROW(ran = c.rig.sim.run_until_idle(kLimit));
    detail::aflow_fail_row = 0;
    REQUIRE(ran);
    REQUIRE(plain.rig.sim.run_until_idle(kLimit));
    rec.detach();
    CHECK(c.rig.sim.now() == plain.rig.sim.now());   // the run is the run without a recorder
    CHECK(c.rig.array.macs().size() == plain.rig.array.macs().size());
    REQUIRE(c.rig.st.issues().size() > 3);
    const AflowRecord ar = rec.finish(c.rig.kpu.cycle());
    REQUIRE(rec.truncated_at());
    CHECK(*rec.truncated_at() == c.rig.st.issues()[2].at);
    CHECK_THAT(rec.incomplete(), ContainsSubstring("out of memory"));
    CHECK(ar.manifest["incomplete"] == rec.incomplete());
    const Decoded d = decode(ar, 0, 8);
    CHECK(d.rows.size() == 2);
}

TEST_CASE("aflow: a node whose commands do not fit the record's u16 is not recorded, never wrapped", "[cycle][aflow]") {
    Simulator sim;
    Domain& kpu = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    const TileID ta{MatrixID::A, 0, 0, 0}, tb{MatrixID::B, 0, 0, 0};
    const StreamerCommand one{{0, ta, 0, 1}, {1, tb, 0, 1}, 1, true, true, std::nullopt};
    const auto streamer = [&](std::size_t n) {
        return Streamer("st" + std::to_string(n), kpu, Streamer::Config{}, StreamerProgram(n, one));
    };
    const Streamer fits = streamer(0xFFFF), past = streamer(0x10000);
    CHECK(AflowRecorder::unrecordable(fits).empty());
    CHECK_THAT(AflowRecorder::unrecordable(past), ContainsSubstring("65536 Streamer commands, past the record's 65535"));
    // An L2 whose rows or slots do not fit the record's u16 (CodeRabbit's local review of #836 PR 1).
    Streamer::Config deep;
    deep.rows_per_slot = 0x10001;
    const Streamer tall("tall", kpu, deep, StreamerProgram(1, one));
    CHECK_THAT(AflowRecorder::unrecordable(tall), ContainsSubstring("past the record's u16 slot and row"));
    // Stream buffers whose element count does not fit the record's u16 (CodeRabbit on #842: 65536 recorded as 0).
    Streamer::Config wide;
    wide.row_bytes = 0x10000;
    const Streamer broad("broad", kpu, wide, StreamerProgram(1, one));
    CHECK_THAT(AflowRecorder::unrecordable(broad), ContainsSubstring("65536 elements"));
    Streamer::Config edge;
    edge.row_bytes = 0xFFFF;
    const Streamer fits_row("fits_row", kpu, edge, StreamerProgram(1, one));
    CHECK(AflowRecorder::unrecordable(fits_row).empty());
    Streamer big = streamer(0x10000);
    PEArray array("array", kpu, PEArray::Config{});
    AflowRecorder rec(AflowWindow{}, 1000, "test");
    CHECK_THROWS_WITH(rec.attach(0, "array", array, big), ContainsSubstring("node 0 has 65536 Streamer commands"));
}

TEST_CASE("aflow: a machine run records the nodes asked for, into its run directory", "[cycle][aflow][dmm]") {
    const std::string src = std::string(KPU_SOURCE_DIR);
    const pf::DeploymentSpec s = pf::read_spec_file(src + "/tests/program/deploy/kpu_dmm_1x1.json");
    std::ifstream in(src + "/tests/program/csp2/matmul_int8_16_t4_bias_row.csp");
    std::stringstream text;
    text << in.rdbuf();
    const dist::DistributedProgram p = dist::lang::parse_distributed(text.str());
    MachineRunOptions o;
    AflowWindow w;
    w.nodes = {0, 3};
    o.aflow = w;
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.aflow);
    REQUIRE(mr.records.aflow_notes.size() == 1);
    CHECK_THAT(mr.records.aflow_notes[0], ContainsSubstring("node 3 is not in the 1-node mesh"));
    const AflowRecord& ar = *mr.records.aflow;
    REQUIRE(ar.manifest["nodes"].size() == 1);
    const auto& n0 = ar.manifest["nodes"][0];
    CHECK(n0["block"].get<std::string>().ends_with("/cf[0]/array"));   // the structure record's pe_array block
    CHECK(n0["array"].get<std::string>().ends_with(".array"));   // the component's name, which a fault message gives
    CHECK(ar.manifest["format"] == "kpu-aflow");
    CHECK(ar.manifest["end"] == mr.run.kpu_cycles);
    const std::uint32_t R = n0["rows"], C = n0["cols"];
    const Decoded d = decode(ar, 0, R + C);
    // The bias row: its init rows, read once by lane 0 and copied down the rest, each onto the south links at once.
    std::size_t init_rows = 0, copies = 0, south = 0;
    for (const RowR& w2 : d.rows)
        if (w2.side == 'I') {
            ++init_rows;
            copies += (w2.flags & aflow_row_flag::copy) != 0;
            CHECK(w2.first_out == w2.written);
            CHECK(w2.last_out == w2.written);
        }
    for (const EdgeR& e : d.edges) south += e.edge == std::uint32_t(AflowEdge::SouthIn);
    CHECK(init_rows > 0);
    CHECK(copies > 0);
    std::size_t init_words = 0;
    for (const RowR& w2 : d.rows)
        if (w2.side == 'I') init_words += w2.elements;
    CHECK(south == init_words);   // every init word enters the south edge
    // Each init word carries its row's word onto its column, a copy its lane 0's, and is the value its PE latches.
    const auto init_word = [&](std::uint32_t command, std::uint32_t row, std::uint32_t col) {
        const auto w2 = std::find_if(d.rows.begin(), d.rows.end(), [&](const RowR& x) {
            return x.side == 'I' && x.command == command && x.lane == row;
        });
        REQUIRE(w2 != d.rows.end());
        return d.word(*w2, col);
    };
    std::size_t latched = 0;
    for (const EdgeR& e : d.edges)
        if (e.edge == std::uint32_t(AflowEdge::SouthIn)) CHECK(e.value == init_word(e.command, e.k_or_row, e.index));
    for (const PeR& e : d.pes)
        if (e.loc == std::uint32_t(AflowLoc::CIn) || e.loc == std::uint32_t(AflowLoc::Init)) {
            CAPTURE(e.clock, e.row, e.col, e.loc);
            CHECK(e.value == init_word(e.command, e.origin, e.col));
            latched += e.loc == std::uint32_t(AflowLoc::CIn);
        }
    CHECK(latched > 0);
    const RowR& first_init = *std::find_if(d.rows.begin(), d.rows.end(), [](const RowR& x) { return x.side == 'I'; });
    CHECK(std::any_of(d.words.begin() + first_init.words_at, d.words.begin() + first_init.words_at + first_init.elements,
                      [](std::uint32_t v) { return v != 0; }));   // the bias is not all zeros, so the check above bites
    // Every PE's MACs are its A entries: the array's own count (a machine run keeps no log).
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint64_t> a;
    for (const PeR& e : d.pes)
        if (e.loc == std::uint32_t(AflowLoc::A)) ++a[{e.row, e.col}];
    std::uint64_t total = 0;
    for (const auto& [rc, n] : a) total += n;
    CHECK(total > 0);
    // Version 3 (#879): a fire per command, each at its latest gate; the merges' slot gate is the staged partial.
    REQUIRE(d.fires.size() == n0["commands"].size());
    check_fires(d);
    std::size_t results = 0, inits = 0;
    for (const FireR& f : d.fires) {
        const auto& cmd = n0["commands"][f.command];
        CHECK((f.init != kAflowNever) == (cmd["init_lanes"].get<std::uint32_t>() > 0));
        CHECK((f.slot != kAflowNever) == cmd["result"].get<bool>());
        const bool merge = !cmd["result_tile"].is_null() && cmd["result_tile"]["merge"].get<bool>();
        CHECK(((f.binding & aflow_gate::merge) != 0) == merge);
        results += f.slot != kAflowNever;
        inits += f.init != kAflowNever;
    }
    CHECK(results > 0);   // the fixture's reductions end in result tiles, so the slot gate is exercised
    CHECK(inits > 0);

    SECTION("written into the run directory, and a run without it leaves none behind") {
        const std::string dir = std::string(KPU_BINARY_DIR) + "/aflow_machine_run";
        std::filesystem::remove_all(dir);
        const auto arts = write_machine_records(mr.records, dir);
        CHECK(arts.at("aflow") == "aflow");
        CHECK(std::filesystem::is_regular_file(dir + "/aflow/manifest.json"));
        CHECK(std::filesystem::is_regular_file(dir + "/aflow/node0.pes"));
        CHECK_FALSE(std::filesystem::exists(dir + "/aflow.tmp"));
        CHECK(sw::kpu::program::record::bundle_format(dir + "/aflow") == "kpu-aflow");
        const MachineRun plain = run_machine(p, s, 0, dist::distributed_inputs(p, 1));
        CHECK_FALSE(plain.records.aflow);
        const auto arts2 = write_machine_records(plain.records, dir);
        CHECK_FALSE(arts2.count("aflow"));
        CHECK_FALSE(std::filesystem::exists(dir + "/aflow"));   // the earlier run's record is not left beside this one
        CHECK(plain.run.kpu_cycles == mr.run.kpu_cycles);       // and recording changed nothing the machine did
    }
}

namespace {
dist::DistributedProgram bias_row_program() {
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/csp2/matmul_int8_16_t4_bias_row.csp");
    std::stringstream text;
    text << in.rdbuf();
    return dist::lang::parse_distributed(text.str());
}
}  // namespace

TEST_CASE("aflow: a run that faults keeps its failing clock's PE frame, and says why it stopped", "[cycle][aflow][dmm]") {
    // An init lead too short: command 0's reduction starts at a PE before its init has reached it, an L1Fault the
    // array raises while it computes (CodeRabbit's local review of #836 PR 1: that clock's frame was lost).
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const dist::DistributedProgram p = bias_row_program();
    MachineRunOptions o;
    o.machine.init_lead_adjust = -1000;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE_FALSE(mr.run.ok);
    REQUIRE_THAT(mr.run.failure, ContainsSubstring("before its init has reached it"));
    REQUIRE(mr.records.aflow);
    const AflowRecord& ar = *mr.records.aflow;
    CHECK(ar.manifest["failure"] == mr.run.failure);
    // The fault names its clock ("cycle::PEArray ... at cycle N") and its PE: the record's last frame is that clock's,
    // and holds that PE's A, the product that could not start.
    const std::string& f = mr.run.failure;
    const std::size_t at = f.find("at cycle ");
    REQUIRE(at != std::string::npos);
    const std::uint32_t clock = static_cast<std::uint32_t>(std::stoul(f.substr(at + 9)));
    const std::size_t pe = f.find("PE(");
    REQUIRE(pe != std::string::npos);
    const std::uint32_t row = static_cast<std::uint32_t>(std::stoul(f.substr(pe + 3)));
    const std::uint32_t col = static_cast<std::uint32_t>(std::stoul(f.substr(f.find(',', pe) + 1)));
    const auto& n0 = ar.manifest["nodes"][0];
    // The fault names the array that raised it by the name the node records, so a view outlines its PE on that node only.
    CHECK_THAT(f, ContainsSubstring("cycle::PEArray " + n0["array"].get<std::string>() + " at cycle "));
    const Decoded d = decode(ar, 0, n0["rows"].get<std::uint32_t>() + n0["cols"].get<std::uint32_t>());
    REQUIRE_FALSE(d.pes.empty());
    CHECK(d.pes.back().clock == clock);
    CHECK(std::any_of(d.pes.begin(), d.pes.end(), [&](const PeR& e) {
        return e.clock == clock && e.row == row && e.col == col && e.loc == std::uint32_t(AflowLoc::A) &&
               (e.flags & aflow_flag::init) != 0;
    }));
}

TEST_CASE("aflow: a sequence of 8 tiles streams through stream buffers as deep as the array, a vector a tile (version 5)",
          "[cycle][aflow][dmm]") {
    // docs/plans/block-algebra-programs.md §3.1 (decisions A1, A10): 16 x 16 x 128 scheduled as one command on the
    // 16 x 16 fp32 pe16 array (the generator's --tile-k 128): a sequence of 8 A tiles and 8 B tiles, 16 x 16 each.
    // Each stream buffer holds 16 elements, so each lane streams one vector a tile, 8 vectors of 16, one L2 read each,
    // written as the one before it leaves; the run computes L-B's values.
    pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1_pe16.json");
    s.devices.at(0).cluster->l3_tile.slot_bytes = 8192;   // an L3 slot holds the 16 x 128 fp32 sequence (a capacity)
    pf::derive_mesh_views(s.devices.at(0));
    dist::gen::DistributedGemm g;
    g.ab_type = g.c_type = "fp32";   // the deck's MAC: a 16 x 16 array is fp32 (#941)
    g.m = g.n = 16;
    g.k = 128;
    g.tile = 16;
    g.tile_k = 128;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, s.device(0));
    MachineRunOptions o;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    INFO(mr.run.failure);
    REQUIRE(mr.run.ok);   // every tile within the bound of L-B's
    REQUIRE(mr.records.aflow);
    const AflowRecord& ar = *mr.records.aflow;
    const auto& n0 = ar.manifest["nodes"][0];
    const std::uint32_t R = n0["rows"].get<std::uint32_t>(), C = n0["cols"].get<std::uint32_t>();
    REQUIRE(R == 16);
    REQUIRE(C == 16);
    CHECK(n0["a_lane_depth"] == R);
    CHECK(n0["b_lane_depth"] == C);
    CHECK_FALSE(n0.contains("lane_capacity"));
    const Decoded d = decode(ar, 0, R + C);
    // The command of 8 tiles (128 elements a lane): each of its lanes has 8 rows, each a vector of 16, read 16 clocks
    // apart and written in the clock the one before it leaves.
    std::size_t long_k = 0;
    for (const auto& c : n0["commands"]) {
        if (c["vector"].get<bool>() || c["k"].get<std::uint32_t>() != 128) continue;
        ++long_k;
        const std::uint32_t id = c["id"].get<std::uint32_t>();
        for (const char side : {'A', 'B'})
            for (std::uint32_t m = 0; m < (side == 'A' ? c["a_lanes"] : c["b_lanes"]).get<std::uint32_t>(); ++m) {
                CAPTURE(id, side, m);
                std::vector<RowR> v;
                for (const RowR& w : d.rows)
                    if (w.side == side && w.lane == m && w.command == id) v.push_back(w);
                REQUIRE(v.size() == 8);
                for (std::size_t i = 0; i < v.size(); ++i) {
                    CAPTURE(i);
                    CHECK(v[i].elements == 16);
                    if (i == 0) continue;
                    CHECK(v[i].issued == v[i - 1].issued + 16);
                    CHECK(v[i].written == v[i - 1].last_out);   // seamless: as the one before it leaves
                    CHECK((v[i].flags & aflow_row_flag::seamless) != 0);
                }
            }
    }
    CHECK(long_k == 1);
    // No stream buffer ever holds more than its depth.
    for (const LaneR& l : d.lanes) CHECK(l.left <= 16);
    // Each element enters the west edge numbered by its place in the lane's stream, 0 to 127, each once a lane.
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::set<std::uint32_t>> west;
    for (const EdgeR& e : d.edges)
        if (e.edge == std::uint32_t(AflowEdge::West)) west[{e.command, e.index}].insert(e.k_or_row);
    for (const auto& [key, ks] : west) {
        CAPTURE(key.first, key.second);
        if (n0["commands"][key.first]["k"].get<std::uint32_t>() != 128) continue;
        CHECK(ks.size() == 128);
        CHECK(*ks.rbegin() == 127);
    }
}

namespace {
std::map<std::uint32_t, std::size_t> slot_ops(const AflowRecord& ar);   // below, with the version-7 tests
}  // namespace

TEST_CASE("aflow: a merge's fire waits on its staged partial, the slot gate (version 3)", "[cycle][aflow][dmm]") {
    // C += A.B (--init accumulate): each result merges into the partial its L2 slot holds, admitted by the Combiner's
    // staged token, not a credit. The Streamer keeps each staged partial as its arrival clock (CodeRabbit's local
    // review of #879: one record, so the count that admits a merge and the clock it reports cannot disagree).
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    dist::gen::DistributedGemm g;
    g.m = g.n = g.k = 32;
    g.tile = 16;
    g.init = "accumulate";
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, s.device(0));
    MachineRunOptions o;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.aflow);
    const AflowRecord& ar = *mr.records.aflow;
    const auto& n0 = ar.manifest["nodes"][0];
    const Decoded d = decode(ar, 0, n0["rows"].get<std::uint32_t>() + n0["cols"].get<std::uint32_t>());
    REQUIRE(d.fires.size() == n0["commands"].size());
    check_fires(d);
    std::size_t merges = 0;
    for (const FireR& f : d.fires) {
        const auto& r = n0["commands"][f.command]["result_tile"];
        if (r.is_null() || !r["merge"].get<bool>()) continue;
        CAPTURE(f.command, f.fired, f.slot);
        ++merges;
        CHECK((f.binding & aflow_gate::merge) != 0);
        CHECK(f.slot != kAflowNever);
        CHECK(f.slot > 0);   // a staged partial arrives in a clock the run executed: never the start's credit
        CHECK(f.slot <= f.fired);
    }
    CHECK(merges > 0);
    // Version 7: each merge reacquires its slot, READY -> OWNED with its tile kept, and signals it READY again.
    const std::map<std::uint32_t, std::size_t> ops = slot_ops(ar);
    const auto count = [&](L2::SlotOp op) { return ops.count(std::uint32_t(op)) ? ops.at(std::uint32_t(op)) : 0; };
    CHECK(count(L2::SlotOp::Reacquire) > 0);
    CHECK(count(L2::SlotOp::Signal) == count(L2::SlotOp::Acquire) + count(L2::SlotOp::Reacquire));
}

TEST_CASE("aflow: a vector row's words are its operand's, a rowsum's in_cols", "[cycle][aflow][dmm]") {
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_rowsum({16, 16, 16}, s.device(0));
    MachineRunOptions o;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.aflow);
    const AflowRecord& ar = *mr.records.aflow;
    const auto& n0 = ar.manifest["nodes"][0];
    const Decoded d = decode(ar, 0, n0["rows"].get<std::uint32_t>() + n0["cols"].get<std::uint32_t>());
    std::size_t vector_rows = 0;
    for (const RowR& w : d.rows) {
        if (w.side != 'V') continue;
        ++vector_rows;
        const auto& c = n0["commands"][w.command];
        CAPTURE(w.command, c.dump());
        CHECK(c["vector"] == true);
        CHECK(w.elements == 16);   // the operand row's 16 words, not the rowsum's one-word result row
        CHECK(w.words_at == kAflowNever);   // its bytes are the Combiner's: the record carries no words for it
    }
    CHECK(vector_rows > 0);
}

TEST_CASE("aflow: each command names its program step, its STREAM event's in the dflow", "[cycle][aflow][dmm]") {
    // The domain-flow debugger's STREAM event links to the PE-array view by its step (#836): the manifest's command c
    // names the step its dflow event carries, node 0's c-th call.
    namespace rec = sw::kpu::program::record;
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const dist::DistributedProgram p = bias_row_program();
    MachineRunOptions o;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.aflow);
    const auto& cmds = mr.records.aflow->manifest["nodes"][0]["commands"];
    REQUIRE(cmds.size() > 1);   // more than one, so a command off by one names another's step
    const rec::DflowMeshRecord& df = mr.records.dflow;
    const auto& kinds = rec::dflow7_event_kinds();
    const auto stream = static_cast<std::uint8_t>(std::find(kinds.begin(), kinds.end(), "STREAM") - kinds.begin());
    std::vector<std::uint64_t> stream_steps;   // node 0's STREAM events' steps, by start
    for (const auto& e : df.events)
        if (e.kind == stream && e.action != rec::DflowMeshRecord::kNone64 && df.steps.at(e.action).node == 0)
            stream_steps.push_back(e.action);
    std::vector<std::uint64_t> named;
    for (const auto& c : cmds) {
        CAPTURE(c.dump());
        REQUIRE(c["step"].is_number_unsigned());
        const std::uint64_t step = c["step"];
        REQUIRE(step < df.steps.size());
        CHECK(df.steps[step].kind == 5);   // a call (dflow7_step_kinds)
        CHECK(df.steps[step].node == 0);
        if (!named.empty()) CHECK(step > named.back());   // in the order the commands fire
        if (!c["vector"].get<bool>()) named.push_back(step);
    }
    std::sort(stream_steps.begin(), stream_steps.end());
    CHECK(named == stream_steps);   // one STREAM event a command, at the step its command names

    SECTION("a recorder told no steps names none") {
        Chain c(1);
        AflowRecorder r(AflowWindow{}, 1000, "test");
        r.attach(0, "array", c.rig.array, c.rig.st);
        REQUIRE(c.rig.sim.run_until_idle(kLimit));
        r.detach();
        const AflowRecord ar = r.finish(c.rig.kpu.cycle());
        CHECK(ar.manifest["nodes"][0]["commands"][0]["step"].is_null());
    }
}

TEST_CASE("aflow: a getrf takes no Streamer command's step", "[cycle][aflow]") {
    // CodeRabbit on #853: a getrf is the panel unit's, so the Streamer's command 0 after it is the call after it. On
    // node 0: a load, a getrf, a gemm, a sum; on node 1: a gemm. Steps are the places in the executed order.
    using A = dist::MeshAction;
    dist::DistributedProgram p;
    const auto act = [&](A::Kind k, const char* op) {
        A a;
        a.kind = k;
        a.op = op;
        p.actions.push_back(a);
        return p.actions.size() - 1;
    };
    dist::MeshProcess n0, n1;
    n0.id.role = dist::Role::Compute;
    n0.id.node = 0;
    n1.id.role = dist::Role::Compute;
    n1.id.node = 1;
    const std::size_t load = act(A::Kind::Load, ""), getrf = act(A::Kind::Call, "getrf"), gemm = act(A::Kind::Call, "gemm"),
                      sum = act(A::Kind::Call, "sum"), gemm1 = act(A::Kind::Call, "gemm");
    n0.actions = {load, getrf, gemm, sum};
    n1.actions = {gemm1};
    p.processes = {n0, n1};
    const auto steps = machine_command_steps(p, {load, gemm1, getrf, gemm, sum});
    CHECK(steps.at(0) == std::vector<std::uint64_t>{3, 4});   // the gemm and the sum, not the getrf at step 2
    CHECK(steps.at(1) == std::vector<std::uint64_t>{1});
}

TEST_CASE("aflow: the writer removes only its own temporary", "[cycle][aflow]") {
    namespace fs = std::filesystem;
    const std::string dir = std::string(KPU_BINARY_DIR) + "/aflow_writer";
    fs::remove_all(dir);
    fs::remove_all(dir + ".tmp");
    Chain c(1);
    AflowRecorder rec(AflowWindow{}, 1000, "test");
    rec.attach(0, "array", c.rig.array, c.rig.st);
    REQUIRE(c.rig.sim.run_until_idle(kLimit));
    rec.detach();
    const AflowRecord ar = rec.finish(c.rig.kpu.cycle());
    // A foreign temporary is refused and kept (CodeRabbit's local review of #836 PR 1: it was removed whole).
    fs::create_directories(dir + ".tmp");
    { std::ofstream(dir + ".tmp/notes.txt") << "mine"; }
    CHECK_THROWS_WITH(write_aflow(ar, dir), ContainsSubstring("is not a kpu-aflow bundle; it is not removed"));
    CHECK(fs::is_regular_file(dir + ".tmp/notes.txt"));
    CHECK_FALSE(fs::exists(dir));
    // One a failed write left (its manifest written first) is the writer's own, and goes.
    fs::remove_all(dir + ".tmp");
    fs::create_directories(dir + ".tmp");
    { std::ofstream(dir + ".tmp/manifest.json") << ar.manifest.dump(); }
    write_aflow(ar, dir);
    CHECK(fs::is_regular_file(dir + "/manifest.json"));
    CHECK_FALSE(fs::exists(dir + ".tmp"));
}

TEST_CASE("aflow: the run directory's records are written whole or not at all, and a stale temporary goes",
          "[cycle][aflow][dmm]") {
    namespace fs = std::filesystem;
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const dist::DistributedProgram p = bias_row_program();
    const MachineRun plain = run_machine(p, s, 0, dist::distributed_inputs(p, 1));
    REQUIRE(plain.run.ok);
    const std::string dir = std::string(KPU_BINARY_DIR) + "/aflow_records_whole";
    SECTION("a foreign aflow/ is refused before anything is written, and kept") {
        fs::remove_all(dir);
        fs::create_directories(dir + "/aflow");
        { std::ofstream(dir + "/aflow/notes.txt") << "mine"; }
        CHECK_THROWS_WITH(write_machine_records(plain.records, dir), ContainsSubstring("aflow is not a kpu-aflow bundle"));
        CHECK_FALSE(fs::exists(dir + "/structure.json"));
        CHECK_FALSE(fs::exists(dir + "/dflow"));
        CHECK(fs::is_regular_file(dir + "/aflow/notes.txt"));
    }
    SECTION("a run without the record removes a failed write's temporary") {
        fs::remove_all(dir);
        fs::create_directories(dir + "/aflow.tmp");
        { std::ofstream(dir + "/aflow.tmp/manifest.json") << R"({"format": "kpu-aflow", "version": 1})"; }
        write_machine_records(plain.records, dir);
        CHECK_FALSE(fs::exists(dir + "/aflow.tmp"));
        CHECK(fs::is_regular_file(dir + "/structure.json"));
    }
}

TEST_CASE("aflow: the receiving buffer's result rows, words and FIFOs, across both phases (version 4)", "[cycle][aflow][dmm]") {
    // Rung 2 merged in L2 (#891): its first tiles interleave their results on the north chain, so both phases' FIFOs
    // hold words, and rows wait for the L2's banks. The record is the Combiner's own steering: every word into a phase
    // FIFO, each row's first word, whole and write, and the FIFOs' occupancy. It ran on a 16 x 16 int8 array; since
    // #941 a 16 x 16 array is fp32, whose MAC keeps a reduction in the array, so it runs on the 64 x 64 int8 array,
    // its 16-column tiles' rows padded to the array's 64 columns.
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/csp2/matmul_int8_32x64x32_t16_pe16_l2acc.csp");
    std::stringstream text;
    text << in.rdbuf();
    const dist::DistributedProgram p = dist::lang::parse_distributed(text.str());
    MachineRunOptions o;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.aflow);
    const AflowRecord& ar = *mr.records.aflow;
    const auto& n0 = ar.manifest["nodes"][0];
    REQUIRE(ar.manifest["version"] == kAflowVersion);
    REQUIRE(n0["receiver"].is_object());
    const std::uint32_t depth = n0["receiver"]["fifo_depth"].get<std::uint32_t>(), C = n0["cols"].get<std::uint32_t>();
    CHECK(n0["receiver"]["phase_tiles"] == Combiner::kPhaseTiles);

    struct Res { std::uint32_t first_in, whole, written, command, row, slot, phase, flags; };
    std::vector<Res> res;
    Reader rr{ar.streams.at("node0.results")};
    REQUIRE(rr.b.size() % kAflowResultBytes == 0);
    while (!rr.done()) {
        Res x{};
        x.first_in = rr.u32();
        x.whole = rr.u32();
        x.written = rr.u32();
        x.command = rr.u16();
        x.row = rr.u16();
        x.slot = rr.u16();
        x.phase = rr.u8();
        x.flags = rr.u8();
        res.push_back(x);
    }
    struct Word { std::uint32_t clock, col, command, row, phase, flags; };
    std::vector<Word> words;
    Reader rw{ar.streams.at("node0.rwords")};
    REQUIRE(rw.b.size() % kAflowRwordBytes == 0);
    while (!rw.done()) {
        Word w{};
        w.clock = rw.u32();
        w.col = rw.u16();
        w.command = rw.u16();
        w.row = rw.u16();
        w.phase = rw.u8();
        w.flags = rw.u8();
        words.push_back(w);
    }
    // 16 tiles of 16 x 16: each row's array's C columns, its 16 the tile's and the rest padding.
    REQUIRE(res.size() == 256);
    CHECK(words.size() == 256 * std::size_t(C));
    CHECK(n0["counts"]["results"] == res.size());
    CHECK(n0["counts"]["rwords"] == words.size());
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::uint32_t>> clocks;
    std::set<std::uint32_t> phases;
    for (const Word& w : words) {
        CHECK(((w.flags & aflow_rword_flag::padded) != 0) == (w.col >= 16));
        if (w.flags & aflow_rword_flag::padded) continue;
        clocks[{w.command, w.row}].push_back(w.clock);
        phases.insert(w.phase);
    }
    CHECK(phases == std::set<std::uint32_t>{0, 1});
    std::uint32_t waited = 0, merges = 0;
    for (const Res& x : res) {
        CAPTURE(x.command, x.row, x.first_in, x.whole, x.written);
        const auto& cs = clocks.at({x.command, x.row});
        REQUIRE(cs.size() == 16);
        CHECK(x.first_in == *std::min_element(cs.begin(), cs.end()));
        CHECK(x.whole == *std::max_element(cs.begin(), cs.end()));
        REQUIRE(x.written != kAflowNever);
        CHECK(x.written >= x.whole);
        CHECK(x.slot == n0["commands"][x.command]["result_tile"]["slot"].get<std::uint32_t>());
        waited += x.written > x.whole;
        merges += (x.flags & aflow_result_flag::merge) != 0;
    }
    CHECK(waited > 0);    // the interleaved rows queue at the L2's banks (tests/program/csp2/README.md)
    CHECK(merges == 192);   // k = 1..3 merge into the partial: 12 of the 16 tiles
    // The FIFOs' frames: never past the depth, and holding words in both phases' FIFOs at some clock.
    const auto& f = ar.streams.at("node0.fifos");
    const std::size_t width = 4 + 4 * std::size_t(C);
    REQUIRE(f.size() % width == 0);
    CHECK(n0["counts"]["fifos_frames"] == f.size() / width);
    bool both = false;
    for (std::size_t at = 0; at < f.size(); at += width) {
        bool p0 = false, p1 = false;
        for (std::uint32_t j = 0; j < 2 * C; ++j) {
            const std::uint32_t v = f[at + 4 + 2 * j] | (std::uint32_t(f[at + 5 + 2 * j]) << 8);
            CHECK(v <= depth);
            (j % 2 ? p1 : p0) = (j % 2 ? p1 : p0) || v > 0;
        }
        both = both || (p0 && p1);
    }
    CHECK(both);
}

TEST_CASE("aflow: a Combiner whose FIFOs the record cannot count is refused at attach (version 4)", "[cycle][aflow]") {
    // A frame's occupancy is a u16: phase FIFOs deeper than 65535 words would write a record its readers refuse, so
    // the attach refuses them, and leaves nothing observed (CodeRabbit on #901).
    Chain c(1);
    ArrayRig& r = c.rig;
    Combiner deep("deep", r.kpu, Combiner::Config{r.array.config().cols, 0x10000, 64}, r.st.program());
    AflowRecorder rec(AflowWindow{}, r.kpu.period_ps(), "test");
    CHECK_THROWS_WITH(rec.attach(0, "array", r.array, r.st, &deep), ContainsSubstring("past the record's u16 occupancy"));
    Combiner ok("ok", r.kpu, Combiner::Config{r.array.config().cols, 0xFFFF, 64}, r.st.program());
    CHECK_NOTHROW(rec.attach(0, "array", r.array, r.st, &ok));
    rec.detach();
}

namespace {
// A bank access (version 6, #390).
struct BankR {
    std::uint32_t requested, served, stalls, last_stall, bank, kind, client, port, slot, row, request, matrix, flags, ti,
        tj, tk;
};
std::vector<BankR> decode_banks(const AflowRecord& r, std::uint32_t node) {
    std::vector<BankR> out;
    Reader b{r.streams.at("node" + std::to_string(node) + ".banks")};
    REQUIRE(b.b.size() % kAflowBankBytes == 0);
    while (!b.done()) {
        BankR a{};
        a.requested = b.u32();
        a.served = b.u32();
        a.stalls = b.u32();
        a.last_stall = b.u32();
        a.bank = b.u16();
        a.kind = b.u8();
        a.client = b.u8();
        a.port = b.u16();
        a.slot = b.u16();
        a.row = b.u16();
        a.request = b.u32();
        a.matrix = b.u8();
        a.flags = b.u8();
        a.ti = b.u16();
        a.tj = b.u16();
        a.tk = b.u16();
        out.push_back(a);
    }
    return out;
}
}  // namespace

TEST_CASE("aflow: every L2 bank access, as a port served it, sums to the L2's own counters (version 6)",
          "[cycle][aflow][dmm]") {
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const dist::DistributedProgram p = bias_row_program();
    MachineRunOptions o;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.aflow);
    const AflowRecord& ar = *mr.records.aflow;
    CHECK(ar.manifest["version"] == kAflowVersion);
    const auto& n0 = ar.manifest["nodes"][0];
    REQUIRE(n0["l2"].is_object());
    const auto& l2 = n0["l2"];
    const std::uint32_t banks = l2["banks"], rps = l2["rows_per_slot"], rports = l2["read_ports"],
                        wports = l2["write_ports"];
    const bool skew = l2["bank_skew"];
    CHECK(l2["period_ps"].get<double>() == 4 * ar.manifest["clock"]["period_ps"].get<double>());   // 250 MHz, 1 GHz
    CHECK(n0["streams"]["banks"] == "node0.banks");
    const std::vector<BankR> acc = decode_banks(ar, 0);
    REQUIRE(acc.size() == n0["counts"]["banks"].get<std::size_t>());
    REQUIRE(n0["bank_stats"].size() == banks);

    // A20-A22: each access in its row's bank, within its bank's ports, and the stream sums to the counters.
    std::vector<std::uint64_t> reads(banks), writes(banks), stalls(banks);
    std::vector<std::vector<std::uint64_t>> waited(banks, std::vector<std::uint64_t>(L2::kWaiters));
    std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, std::uint32_t> served;
    std::map<std::uint32_t, std::size_t> by_client;
    for (const BankR& a : acc) {
        CAPTURE(a.bank, a.served, a.kind, a.client, a.slot, a.row);
        REQUIRE(a.bank < banks);
        CHECK(a.bank == (a.slot * rps + a.row + (skew ? a.slot : 0)) % banks);
        CHECK(a.requested <= a.served);
        CHECK(a.stalls <= a.served - a.requested);
        CHECK((a.stalls == 0) == (a.last_stall == kAflowNever));
        CHECK(a.kind == (a.client >= std::uint32_t(L2::Waiter::ResultWrite) ? 1u : 0u));
        (a.kind ? writes : reads)[a.bank] += 1;
        stalls[a.bank] += a.stalls;
        waited[a.bank].at(a.client) += a.stalls;
        ++served[{a.bank, a.served, a.kind}];
        ++by_client[a.client];
    }
    for (std::uint32_t b = 0; b < banks; ++b) {
        CAPTURE(b);
        const auto& k = n0["bank_stats"][b];
        CHECK(k["bank"] == b);
        CHECK(k["reads"] == reads[b]);
        CHECK(k["writes"] == writes[b]);
        CHECK(k["stalls"] == stalls[b]);
        CHECK(k["waited"].get<std::vector<std::uint64_t>>() == waited[b]);
    }
    for (const auto& [key, n] : served) CHECK(n <= (std::get<2>(key) ? wports : rports));
    // The Streamer's reads, the Moves' writes and the Combiner's result rows are all there.
    CHECK(by_client[std::uint32_t(L2::Waiter::StreamerRead)] > 0);
    CHECK(by_client[std::uint32_t(L2::Waiter::MoverWrite)] > 0);
    CHECK(by_client[std::uint32_t(L2::Waiter::ResultWrite)] > 0);

    // A25's join: the Streamer's reads are its rows that read L2 (not copies), in order, row for row.
    const Decoded d = decode(ar, 0, n0["rows"].get<std::uint32_t>() + n0["cols"].get<std::uint32_t>());
    std::vector<const RowR*> read_rows;
    for (const RowR& w : d.rows)
        if (!(w.flags & aflow_row_flag::copy)) read_rows.push_back(&w);
    std::vector<const BankR*> st;
    for (const BankR& a : acc)
        if (a.client == std::uint32_t(L2::Waiter::StreamerRead)) st.push_back(&a);
    REQUIRE(st.size() == read_rows.size());
    for (std::size_t i = 0; i < st.size(); ++i) {
        CAPTURE(i);
        CHECK(st[i]->slot == read_rows[i]->slot);
        CHECK(st[i]->row == read_rows[i]->l2_row);
        if (i > 0) CHECK(st[i]->request > st[i - 1]->request);   // the Streamer's own ids, in its order
    }
}

TEST_CASE("aflow: a node recorded without its L2 says so: l2 null, no banks (version 6)", "[cycle][aflow]") {
    Chain c(1);
    ArrayRig& r = c.rig;
    AflowRecorder rec(AflowWindow{}, r.kpu.period_ps(), "test");
    rec.attach(0, "array", r.array, r.st);
    REQUIRE(r.sim.run_until_idle(kLimit));
    rec.detach();
    const AflowRecord ar = rec.finish(r.kpu.cycle());
    const auto& n0 = ar.manifest["nodes"][0];
    CHECK(n0["l2"].is_null());
    CHECK(n0["bank_stats"].is_null());
    CHECK(n0["counts"]["banks"] == 0);
    CHECK(ar.streams.at("node0.banks").empty());
    CHECK(n0["counts"]["slots"] == 0);
    CHECK(ar.streams.at("node0.slots").empty());
}

namespace {
// Node 0's slot-pool operations (version 7), each checked from the state its slot's last left it in, and counted by
// operation.
std::map<std::uint32_t, std::size_t> slot_ops(const AflowRecord& ar) {
    const auto& n0 = ar.manifest["nodes"][0];
    const auto& raw = ar.streams.at("node0.slots");
    REQUIRE(raw.size() % kAflowSlotBytes == 0);
    REQUIRE(raw.size() / kAflowSlotBytes == n0["counts"]["slots"].get<std::size_t>());
    Reader b{raw};
    std::map<std::uint32_t, std::uint32_t> state;   // FREE at the start
    std::map<std::uint32_t, std::size_t> ops;
    std::uint32_t prev = 0;
    while (!b.done()) {
        const std::uint32_t clock = b.u32(), slot = b.u16(), from = b.u8(), to = b.u8(), op = b.u8();
        b.u8();
        b.u16();
        b.u16();
        b.u16();
        CAPTURE(clock, slot, from, to, op);
        CHECK(clock >= prev);
        prev = clock;
        CHECK(from == (state.count(slot) ? state[slot] : 0u));
        CHECK(op <= std::uint32_t(L2::SlotOp::Reacquire));
        state[slot] = to;
        ++ops[op];
    }
    return ops;
}
}  // namespace

TEST_CASE("aflow: every L2 slot-pool operation, its state before and after (version 7)", "[cycle][aflow][dmm]") {
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const dist::DistributedProgram p = bias_row_program();
    MachineRunOptions o;
    o.aflow = AflowWindow{};
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.aflow);
    const AflowRecord& ar = *mr.records.aflow;
    const auto& n0 = ar.manifest["nodes"][0];
    CHECK(n0["streams"]["slots"] == "node0.slots");
    CHECK(n0["l2"]["phase_ps"] == 0);
    CHECK(n0["l2"]["kpu_phase_ps"] == 0);
    std::map<std::uint32_t, std::size_t> ops = slot_ops(ar);   // operator[]: an op not made counts 0
    // The fixture's tiles each move in, are read and are released; its results are acquired and signalled.
    CHECK(ops[std::uint32_t(L2::SlotOp::Acquire)] > 0);
    CHECK(ops[std::uint32_t(L2::SlotOp::Signal)] == ops[std::uint32_t(L2::SlotOp::Acquire)] +
                                                       ops[std::uint32_t(L2::SlotOp::Reacquire)]);
    CHECK(ops[std::uint32_t(L2::SlotOp::Take)] > 0);
    CHECK(ops[std::uint32_t(L2::SlotOp::Done)] == ops[std::uint32_t(L2::SlotOp::Take)]);
    CHECK(ops[std::uint32_t(L2::SlotOp::Release)] > 0);
    // The run names its tile keys (#390 step 3): every slot operation's tile (matrix A, ti the key) by its name, the
    // dflow's spelling ("A[0,1]"), so the occupancy page joins the two records.
    REQUIRE(ar.manifest.contains("tiles"));
    const auto& names = ar.manifest["tiles"];
    Reader b{ar.streams.at("node0.slots")};
    std::size_t named = 0;
    while (!b.done()) {
        b.u32();
        b.u16();
        b.u8();
        b.u8();
        b.u8();
        const std::uint32_t matrix = b.u8(), ti = b.u16(), tj = b.u16(), tk = b.u16();
        CAPTURE(matrix, ti, tj, tk);
        CHECK(matrix == 0u);
        CHECK(tj == 0u);
        CHECK(tk == 0u);
        REQUIRE(names.contains(std::to_string(ti)));
        const std::string name = names[std::to_string(ti)].get<std::string>();
        CHECK(name.find('[') != std::string::npos);
        CHECK(name.back() == ']');
        ++named;
    }
    CHECK(named > 0);
}
