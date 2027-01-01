// The result drain on the 1x1 int8 64 x 64 deck, measured on the machine itself (#1025, a follow-up of #953 and #1018).
//
// A 64 x 64 int32 result tile is 256 L2 rows, and kpu_dmm_1x1's L2 (4 banks at 250 MHz) takes one row an array clock,
// so a tile takes 256 clocks to leave the Combiner's north FIFOs. A program whose tiles end faster than that overflows
// a FIFO (an L1Fault: the fabric has no flow control), and run_distributed refuses it before it runs
// (receiver_refusal). Here the refusal is turned off (DmmOptions::refuse_receiver, test-only), so the machine shows
// the fault, or its absence, for itself, and each case reports the Combiner's write waits and the FIFOs' high-water
// marks.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <cstdint>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <span>
#include <utility>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
using sw::kpu::program::platform::DeviceSpecification;
using Catch::Matchers::ContainsSubstring;

namespace {

DeviceSpecification deck(const std::string& name) {
    return sw::kpu::program::platform::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + name)
        .device(0);
}

struct Case {
    Dim m, n, k, tile_k;
};

struct Outcome {
    bool refused = false;   // receiver_refusal's answer, before the run
    std::string why;
    bool ran = false;       // the machine finished, with L-B's values
    bool faulted = false;   // an L1Fault mid-run
    std::string failure;
    Cycle clocks = 0;
    std::uint64_t write_waits = 0;
    std::size_t high_water = 0, depth = 0;
};

// `preload`: every input tile in L3 at 0 (#1057), so the operands come at the L2's fill rate, not DRAM's.
Outcome measure(const Case& c, const DeviceSpecification& d, bool preload = false) {
    dist::gen::DistributedGemm g{c.m, c.n, c.k, 64};
    g.tile_k = c.tile_k;
    g.preload = preload;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    Outcome o;
    o.why = receiver_refusal(p, d);
    o.refused = !o.why.empty();
    DmmOptions opt;
    opt.refuse_receiver = false;
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 7), opt);
    o.ran = r.ok;
    o.failure = r.failure;
    o.faulted = r.failure.find("overflows") != std::string::npos;
    o.clocks = r.kpu_cycles;
    REQUIRE(r.receivers.size() == 1);
    o.write_waits = r.receivers[0].write_waits;
    o.high_water = r.receivers[0].max_fill();
    o.depth = r.receivers[0].fifo_depth;
    return o;
}

std::string line(const Case& c, const Outcome& o) {
    std::ostringstream s;
    s << c.m << " x " << c.n << " x " << c.k << ", K's tile " << c.tile_k << ": "
      << (o.refused ? "refused" : "accepted") << ", " << (o.ran ? "ran" : o.faulted ? "faulted" : "failed") << " at "
      << o.clocks << " clocks, write waits " << o.write_waits << ", high water " << o.high_water << " of " << o.depth;
    if (!o.ran) s << " (" << o.failure << ")";
    return s.str();
}

}   // namespace

TEST_CASE("result drain: kpu_dmm_1x1's Combiner, measured past the pre-run refusal (#1025)", "[cycle][dmm][drain]") {
    // 64 x 64 int32 result tiles in chains of 1, 2 and 4 C tiles (64 x 64, 64 x 128, 128 x 128), with K's tile 64, 128
    // and 256 (K at least 128, so K's tile 64 is #1018's 128 cubed). Each case runs on the machine with the refusal
    // off, and reports its write waits and the north FIFOs' high-water mark.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    std::vector<std::pair<Case, Outcome>> all;
    for (Dim tk : {64u, 128u, 256u})
        for (auto [m, n] : {std::pair<Dim, Dim>{64, 64}, {64, 128}, {128, 128}}) {
            const Case c{m, n, std::max<Dim>(128, tk), tk};
            all.emplace_back(c, measure(c, d));
            std::cout << line(c, all.back().second) << "\n";
        }
    std::size_t over_refused = 0, dram_fed = 0;
    const std::pair<Case, Outcome>* first_fault = nullptr;
    for (const auto& e : all) {
        const Case& c = e.first;
        const Outcome& o = e.second;
        CAPTURE(line(c, o));
        REQUIRE(o.depth == 64);
        if (!o.refused) {
            // Accepted: it runs, with L-B's values, and no FIFO went past its depth.
            CHECK(o.ran);
            CHECK(o.high_water <= o.depth);
        } else {
            // Refused: the machine faults on a FIFO, or it runs. The refusal bounds the fires by the L2's fill rate,
            // not DRAM's, so a refused program can run because DRAM feeds it slower than the L2 fills: preloaded, its
            // operands come at the fill rate, and it must fault. One that runs both ways is refused for nothing.
            CHECK((o.faulted || o.ran));
            if (o.ran) {
                const Outcome pre = measure(c, d, true);
                CAPTURE(line(c, pre));
                CHECK(pre.refused);
                if (pre.faulted) ++dram_fed;
                else ++over_refused;
            }
            CHECK((o.high_water > o.depth || o.ran));
        }
        CHECK_FALSE((o.faulted && !o.refused));   // nothing that faults is accepted
        if (o.faulted && !first_fault) first_fault = &e;
    }
    std::cout << over_refused << " refused case(s) would have run, " << dram_fed << " only for want of DRAM bandwidth\n";
    CHECK(over_refused == 0);   // on this deck, the refusal is exact for these cases, fed at the L2's fill rate
    // 64 x 128 x 128, K's tile 128: its two first calls can end 128 clocks apart with each mover filling a row a clock
    // (block_mover.hpp, mover_crossing_entries), less than the 256 a result tile takes to drain. DRAM feeds its B tiles
    // slower, and it runs; preloaded, column 0's north FIFO overflows.
    CHECK(dram_fed == 1);
    // The first sequence that faults: 64 x 128 x 128, K's tile 64, column 0's north FIFO at cycle 838. It was #1018's
    // 128 cubed at 1450 until the BlockMover's second tile buffer fed the array sooner: its two C tiles' first calls end
    // 160 clocks apart, an even gap past the drain rule's window, both in phase 0. The refusal's same-phase replay
    // refuses it (combiner.hpp). It was 898 until each mover's crossing carried a row a clock.
    REQUIRE(first_fault != nullptr);
    CHECK(first_fault->first.m == 64);
    CHECK(first_fault->first.n == 128);
    CHECK(first_fault->first.tile_k == 64);
    CHECK(first_fault->second.clocks == 838);
    CHECK_THAT(first_fault->second.failure, ContainsSubstring("column 0's north FIFO overflows its 64 results"));
}

TEST_CASE("result drain: the pre-run refusal stays on by default (#1025)", "[cycle][dmm][drain]") {
    // refuse_receiver is test-only: without it, #1018's program is refused before the machine runs.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    dist::gen::DistributedGemm g{128, 128, 128, 64};
    g.tile_k = 64;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    CHECK_THROWS_AS(run_distributed(p, d, dist::distributed_inputs(p, 7)), DistributedUnsupported);
}

TEST_CASE("result drain: the refusal replays each reduction in the phase of the one before it, not only the fastest",
          "[cycle][dmm][drain]") {
    // 64 x 128 x 128 with K's tile 64: at the fastest, the second C tile's first call would end 112 clocks after the
    // first's, an even gap in the drain rule's window, so it ends a clock later in the other phase and nothing
    // overflows. The machine ends it 160 clocks after, past the window and in the same phase, and column 0's phase-0
    // FIFO overflows (the case above). The same-phase replay refuses it; the fastest alone does not.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    dist::gen::DistributedGemm g{64, 128, 128, 64};
    g.tile_k = 64;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    const std::string why = receiver_refusal(p, d);
    CHECK_THAT(why, ContainsSubstring("column 0's phase-0 north FIFO"));
    CHECK_THAT(why, ContainsSubstring("with each tile in the phase of the one before it"));
}

TEST_CASE("result drain: the refusal replays the machine's own clocks, so a program that fills its FIFOs exactly is "
          "accepted", "[cycle][dmm][drain]") {
    // The aflow spec program: 4 x 4 int8 tiles on the 4 x 4 array, whose 4-byte L2 row makes a result row 4 L2 rows,
    // so its north FIFOs (4 deep) fill to the last word. The replay is accepted only at the machine's clocks: each
    // command's interval and first result in column 0's FIFO (Streamer::timing: its init lead, read spans, D + 4), a
    // merge's partial read back through the L2 and its crossings, and the operands' tile-ready tokens, which reach the
    // Streamer only at an L2 edge + 2 of its own. Without any of them it refuses this program, which runs.
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/csp2/matmul_int8_8x8x16_t4.csp");
    REQUIRE(in);
    std::stringstream text;
    text << in.rdbuf();
    const dist::DistributedProgram p = dist::lang::parse_distributed(text.str());
    const DeviceSpecification d = deck("kpu_dmm_1x1_pe4.json");
    CHECK(receiver_refusal(p, d).empty());
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 7));
    CHECK(r.ok);
    REQUIRE(r.receivers.size() == 1);
    CHECK(r.receivers[0].fifo_depth == 4);
    CHECK(r.receivers[0].max_fill() == 4);   // full: a replay of the drain any slower than the machine's is unsound
}

TEST_CASE("result drain: Streamer::timing is the machine's: each tile's first result reaches column 0's FIFO at its "
          "fire + first", "[cycle][dmm][drain]") {
    // The replay puts tile m's row i in column 0's FIFO at E_m + 2i, E_m its fire + Streamer::timing's `first`. A
    // `first` later than the machine's would let a merge staged behind the tiles before it fire too early in the replay
    // relative to them; one sooner, too late. So it is the machine's, to the clock, for every tile of the spec program.
    struct FirstWord : CombinerObserver {
        std::map<std::uint32_t, Cycle> at;   // each command's row 0 in column 0
        void on_word_in(Cycle now, std::uint32_t col, std::uint32_t, std::uint32_t command, std::uint32_t row, bool) override {
            if (col == 0 && row == 0) at.emplace(command, now);
        }
        void on_row_written(Cycle, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, bool) override {}
        void on_fifos(Cycle, std::span<const std::uint16_t>) override {}
        void on_east_in(Cycle, std::uint32_t, std::uint32_t, std::uint32_t) override {}
        void on_east_written(Cycle, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) override {}
    } first;
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/csp2/matmul_int8_8x8x16_t4.csp");
    REQUIRE(in);
    std::stringstream text;
    text << in.rdbuf();
    const dist::DistributedProgram p = dist::lang::parse_distributed(text.str());
    const DeviceSpecification d = deck("kpu_dmm_1x1_pe4.json");
    std::size_t checked = 0;
    DistributedHooks h;
    h.before = [&](DmmMachine& m) { m.node(0).combiner()->observe(&first); };
    h.after = [&](DmmMachine& m, const DistributedPlan& plan, const std::vector<std::size_t>&) {
        const Streamer& st = *m.node(0).streamer();
        const StreamerProgram& cmds = plan.program.nodes[0].commands;
        const std::vector<Streamer::Timing> tm = Streamer::timings(cmds, NodeConfig::from(d, 0).streamer_config());
        REQUIRE(tm.size() == st.records().size());
        for (std::size_t i = 0; i < cmds.size(); ++i) {
            if (!cmds[i].result || !cmds[i].last) continue;
            CAPTURE(i);
            REQUIRE(first.at.count(std::uint32_t(i)) == 1);
            CHECK(first.at.at(std::uint32_t(i)) == st.records()[i].accepted + Cycle(tm[i].first));
            if (i > 0) CHECK(st.records()[i].accepted - st.records()[i - 1].accepted >= Cycle(tm[i - 1].interval));
            ++checked;
        }
    };
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 7), DmmOptions{}, 10'000'000'000, &h);
    CHECK(r.ok);
    CHECK(checked == 16);   // not vacuous: every tile of the program
}

TEST_CASE("result drain: a run reports every node's Combiner (#1025)", "[cycle][dmm][drain]") {
    // One receiver a node, each with a column's two phases per array column, at most the FIFO's depth on a run that
    // finished.
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm({128, 128, 64, 64}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 3));
    INFO(r.failure);
    REQUIRE(r.ok);
    REQUIRE(r.receivers.size() == 4);
    for (std::uint32_t t = 0; t < 4; ++t) {
        const DistributedRun::Receiver& v = r.receivers[t];
        CHECK(v.node == t);
        CHECK(v.fifo_max.size() == 64);
        CHECK(v.max_fill() > 0);
        CHECK(v.max_fill() <= v.fifo_depth);
    }
}
