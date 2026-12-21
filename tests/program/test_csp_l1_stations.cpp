// ============================================================================
// tests/program/test_csp_l1_stations.cpp
// The Streamer's and the Combiner's own actions in csp 2, and the L1 stations they address (#962;
// docs/plans/streamer-combiner-instructions.md, step 2): `stream` (str[t]: one tile vector, one L2 row, into an L1
// lane), the identity `call pass` (cf[t]: lanes into the east or south receiver), a gemm into the north receiver, and
// `collect` (cmb[t]: a receiver's tile, through the Combiner's stages, into L2).
//   - the samples read, print and read back to the same program, and pass the checker on their deck;
//   - each structural rule refuses what it exists to refuse, by name;
//   - the checker's D2 (a Streamer names no channel) and D4 (a lane in the array, a vector one lane deep, the row
//     or column the BlockMover laid out).
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <fstream>
#include <sstream>
#include <string>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using sw::kpu::program::csp::lang::parse_distributed;
using sw::kpu::program::csp::lang::print_distributed;
using sw::kpu::program::csp::lang::SyntaxError;
using Catch::Matchers::ContainsSubstring;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}
std::string sample(const char* f) { return read_file(std::string("tests/program/csp/distributed/") + f); }
const char* kPass = "l1_stream_pass_collect.dcsp";
const char* kGemm = "l1_gemm_collect.dcsp";

// The sample with one piece of text replaced (it must be there).
std::string edit(std::string t, const std::string& from, const std::string& to) {
    const auto at = t.find(from);
    REQUIRE(at != std::string::npos);
    t.replace(at, from.size(), to);
    return t;
}
std::string with(const char* f, const std::string& from, const std::string& to) {
    std::string t = sample(f);
    const auto at = t.find(from);
    REQUIRE(at != std::string::npos);
    t.replace(at, from.size(), to);
    return t;
}
std::string refusal(const std::string& text) {
    try {
        parse_distributed(text);
    } catch (const SyntaxError& e) {
        return e.what();
    }
    return {};
}
std::string violations(const std::string& text) {
    const platform::DeviceSpecification d = platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1.json").device(0);
    std::string out;
    for (const auto& v : check_distributed(parse_distributed(text), d)) out += v.rule + " " + v.message + "\n";
    return out;
}

} // namespace

TEST_CASE("the L1 samples read, print and read back to the same program, and pass the checker",
          "[program][csp][distributed][l1]") {
    for (const char* f : {kPass, kGemm}) {
        INFO(f);
        const DistributedProgram p = parse_distributed(sample(f));
        CHECK(validate_structure(p).empty());
        const std::string once = print_distributed(p);
        const DistributedProgram q = parse_distributed(once);
        CHECK(print_distributed(q) == once);
        CHECK(q.actions.size() == p.actions.size());
        CHECK(violations(sample(f)).empty());
    }
    const std::string pass = print_distributed(parse_distributed(sample(kPass)));
    CHECK_THAT(pass, ContainsSubstring("process str[0] {\n    stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 1;\n"));
    CHECK_THAT(pass, ContainsSubstring("call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;"));   // a run, and no via
    CHECK_THAT(pass, ContainsSubstring("collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;"));
    const std::string gemm = print_distributed(parse_distributed(sample(kGemm)));
    CHECK_THAT(gemm, ContainsSubstring("call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;"));
    CHECK_THAT(gemm, ContainsSubstring("collect C[0,0] from l1[0].north to l2[0]:2 reads 1 via cc then relu;"));
}

TEST_CASE("the L1 actions are their own kinds, on the stations they name", "[program][csp][distributed][l1]") {
    const DistributedProgram p = parse_distributed(sample(kPass));
    const auto of = [&](MeshAction::Kind k) {
        for (const MeshAction& a : p.actions)
            if (a.kind == k) return a;
        FAIL("no such action");
        return MeshAction{};
    };
    const MeshAction s = of(MeshAction::Kind::Stream);
    REQUIRE(s.vector);
    CHECK(!s.vector->column);
    CHECK(s.vector->index == 3);
    CHECK(s.from->to_string() == "l2[0]:0");
    CHECK(s.to->pool == SlotRef::Pool::L1);
    CHECK(s.to->station == SlotRef::Station::A);
    CHECK(s.to->slot == 5);
    CHECK(s.channel == kNoChannel);
    const MeshAction c = of(MeshAction::Kind::Call);
    CHECK(c.op == "pass");
    REQUIRE(c.args.size() == 2);   // the run a:5..7: lanes 5 and 6
    CHECK(c.args[0].to_string() == "l1[0].a:5");
    CHECK(c.args[1].to_string() == "l1[0].a:6");
    CHECK(c.to->is_receiver());
    CHECK(c.to->to_string() == "l1[0].east");
    CHECK(c.channel == kNoChannel);
    const MeshAction k = of(MeshAction::Kind::Collect);
    CHECK(k.from->to_string() == "l1[0].east");
    CHECK(k.to->to_string() == "l2[0]:1");
    CHECK(p.channels.at(k.channel).name == "cy");
    // The processes' roles, by their names.
    CHECK(role_from("str") == Role::Streamer);
    CHECK(role_from("cmb") == Role::Combiner);
    CHECK(std::string(role_name(Role::Streamer)) == "str");
}

TEST_CASE("an L1 station is its own slot: its pool, side and lane name it", "[program][csp][distributed][l1]") {
    SlotRef a5{SlotRef::Pool::L1, 0, 5, SlotRef::Station::A};
    SlotRef b5{SlotRef::Pool::L1, 0, 5, SlotRef::Station::B};
    SlotRef l2{SlotRef::Pool::L2, 0, 5};
    SlotRef north{SlotRef::Pool::L1, 0, 0, SlotRef::Station::North};
    CHECK(a5.to_string() == "l1[0].a:5");
    CHECK(b5.to_string() == "l1[0].b:5");
    CHECK(north.to_string() == "l1[0].north");
    CHECK(l2.to_string() == "l2[0]:5");
    CHECK(!(a5 == b5));   // one lane index, two sides: two stations
    CHECK(!(a5 == l2));
    CHECK(((a5 < b5) != (b5 < a5)));
    CHECK(a5.is_lane());
    CHECK(!a5.is_receiver());
    CHECK(north.is_receiver());
    CHECK(!l2.is_lane());
}

TEST_CASE("each L1 action runs in its own process, on its own node's stations", "[program][csp][distributed][l1]") {
    // A stream runs in the Streamer, a collect in the Combiner, a pass in the compute tile.
    CHECK_THAT(refusal(with(kPass, "process str[0]", "process cmb[0]")), ContainsSubstring("a stream does not run in cmb"));
    CHECK_THAT(refusal(with(kGemm, "process cmb[0]", "process str[0]")), ContainsSubstring("a collect does not run in str"));
    CHECK_THAT(refusal(with(kPass, "process cf[0]", "process cmb[0]")), ContainsSubstring("a call does not run in cmb"));
    // A stream reads its own L2 and fills one of its own lanes.
    CHECK_THAT(refusal(with(kPass, "stream A[0,0] row 3 from l2[0]:0", "stream A[0,0] row 3 from l3[0]:1")),
               ContainsSubstring("a stream reads l3[0]:1, not its own node's L2"));
    CHECK_THAT(refusal(with(kPass, "row 3 from l2[0]:0 to l1[0].a:5", "row 3 from l2[0]:0 to l2[0]:1")),
               ContainsSubstring("a stream fills one of its own compute tile's L1 lanes (l1[0].a:m or .b:m), not l2[0]:1"));
    CHECK_THAT(refusal(with(kPass, "row 3 from l2[0]:0 to l1[0].a:5", "row 3 from l2[0]:0 to l1[0].east")),
               ContainsSubstring("not l1[0].east"));
    // A lane streams its vector once.
    CHECK_THAT(refusal(with(kPass, "to l1[0].a:5 reads 1;", "to l1[0].a:5 reads 2;")),
               ContainsSubstring("serves one read or none"));
    // The vector is the tile's.
    CHECK_THAT(refusal(with(kPass, "stream A[0,0] row 3", "stream A[0,0] row 16")),
               ContainsSubstring("a stream of A[0,0]'s row 16: the tile has 16 row(s)"));
    CHECK_THAT(refusal(with(kPass, "stream A[0,0] row 3", "stream A[0,0] lane 3")),
               ContainsSubstring("a stream names the tile's row or col"));
    // A stream fills a lane, whose credit is its own: it names no channel (the grammar has no place for one).
    CHECK_THAT(refusal(with(kPass, "to l1[0].a:5 reads 1;", "to l1[0].a:5 reads 1 via fa;")), ContainsSubstring("expected ';'"));
}

TEST_CASE("a pass is the identity: lanes of one side into the receiver on the edge they leave by",
          "[program][csp][distributed][l1]") {
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7)", "call pass(l1[0].a:5, l1[0].b:6)")),
               ContainsSubstring("a pass reads the lanes of one side, A or B"));
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7)", "call pass(l1[0].a:5, l1[0].a:5)")),
               ContainsSubstring("a pass reads lane l1[0].a:5 twice"));
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7)", "call pass(l2[0]:0, l2[0]:1)")),
               ContainsSubstring("a pass reads its own compute tile's L1 lanes"));
    CHECK_THAT(refusal(with(kPass, "Y[0,0] at l1[0].east", "Y[0,0] at l1[0].north")),
               ContainsSubstring("a pass of a lanes leaves the array by its east edge, into l1[0].east, not l1[0].north"));
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7)", "call pass(l1[0].a:5..8)")),
               ContainsSubstring("a pass of 3 lane(s) writes a tile of as many rows, and Y[0,0] has 2"));
    CHECK_THAT(refusal(with(kPass, "Y[0,0] at l1[0].east reads 1;", "Y[0,0] at l2[0]:1 reads 1 via cy;")),
               ContainsSubstring("a pass writes its lanes' vectors into the receiver on the edge they leave by, not l2[0]:1"));
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;",
                            "call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1 via cy;")),
               ContainsSubstring("an L1 station whose one writer holds its credit: it names no channel"));
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7)", "call pass(l1[0].a:5..5)")), ContainsSubstring("an empty run"));
    // A pass writes a fresh tile; its `acc` form would skip the receiver (CodeRabbit, local review of step 2).
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;", "call pass(l1[0].a:5..7) acc l2[0]:1;")),
               ContainsSubstring("a pass writes a fresh tile into the receiver on the edge its lanes leave by; it does not accumulate"));
    // A run's last lane is a 32-bit index: an end past it would wrap to lane 0 (CodeRabbit, local review of step 2).
    CHECK_THAT(refusal(with(kPass, "call pass(l1[0].a:5..7)", "call pass(l1[0].a:4294967295..4294967297)")),
               ContainsSubstring("its last lane is past the 32-bit lane index"));
    CHECK_THAT(refusal(with(kPass, "l1[0].east reads 1;", "l1[0].west reads 1;")),
               ContainsSubstring("'west' is not an L1 station"));
}

TEST_CASE("a run that ends at the last 32-bit lane prints and reads back (CodeRabbit, local review of step 2)",
          "[program][csp][distributed][l1]") {
    // The printer's end, excluded, is one past the last lane: 4294967296, not a wrapped 0.
    const DistributedProgram p =
        parse_distributed(with(kPass, "call pass(l1[0].a:5..7)", "call pass(l1[0].a:4294967294..4294967296)"));
    const std::string once = print_distributed(p);
    CHECK_THAT(once, ContainsSubstring("call pass(l1[0].a:4294967294..4294967296)"));
    CHECK(print_distributed(parse_distributed(once)) == once);
}

TEST_CASE("a gemm into the north receiver keeps its implicit Streamer; its stages are its collect's",
          "[program][csp][distributed][l1]") {
    CHECK_THAT(refusal(with(kGemm, "C[0,0] at l1[0].north reads 1;", "C[0,0] at l1[0].east reads 1;")),
               ContainsSubstring("only a gemm writes a receiver, the north one"));
    CHECK_THAT(refusal(with(kGemm, "call gemm(l2[0]:0, l2[0]:1)", "call gemm(l1[0].a:0, l2[0]:1)")),
               ContainsSubstring("only a pass reads L1 lanes (l1[0].a:0)"));
    CHECK_THAT(refusal(with(kGemm, "C[0,0] at l1[0].north reads 1;", "C[0,0] at l1[0].north reads 1 then relu;")),
               ContainsSubstring("a call into l1[0].north has no epilogue: the Combiner's stages are the collect's"));
    CHECK_THAT(refusal(with(kGemm, "C[0,0] at l1[0].north reads 1;", "C[0,0] at l1[0].north merges 1 reads 1;")),
               ContainsSubstring("writes one result, whole"));
    // A collect reads a receiver of its own node and writes its own L2, through its own channel, in the Combiner's order.
    CHECK_THAT(refusal(with(kGemm, "collect C[0,0] from l1[0].north", "collect C[0,0] from l2[0]:0")),
               ContainsSubstring("a collect reads one of its own compute tile's receivers (l1[0].north, .east or .south), not l2[0]:0"));
    CHECK_THAT(refusal(with(kGemm, "collect C[0,0] from l1[0].north", "collect C[0,0] from l1[0].a:0")),
               ContainsSubstring("not l1[0].a:0"));
    CHECK_THAT(refusal(with(kGemm, "to l2[0]:2 reads 1 via cc then relu", "to l1[0].a:0 reads 1 via cc then relu")),
               ContainsSubstring("a collect fills l1[0].a:0: only a stream fills an L1 lane and only a call a receiver"));
    CHECK_THAT(refusal(with(kGemm, "via cc then relu;", "via fa then relu;")),
               ContainsSubstring("channel fa is bm.a[0]'s, not this process's"));
    CHECK_THAT(refusal(with(kGemm, "via cc then relu;", "via cc then relu, gelu;")),
               ContainsSubstring("an epilogue's stages go in the Combiner's order"));
    // Only a stream or a call fills an L1 station.
    CHECK_THAT(refusal(with(kGemm, "feed A[0,0] from l3[0]:0 to l2[0]:0", "feed A[0,0] from l3[0]:0 to l1[0].a:0")),
               ContainsSubstring("a feed fills l1[0].a:0: only a stream fills an L1 lane"));
}

TEST_CASE("an acc result's collect scales it, as its gemm's epilogue would", "[program][csp][distributed][l1]") {
    const std::string acc = with(kGemm, "tensor C[16,16] int32 tile 16x16 out;", "tensor C[16,16] int8 acc int32 tile 16x16 out;");
    CHECK_THAT(refusal(acc), ContainsSubstring("a scale must requantize it into int8 first"));   // relu before any scale
    const std::string scaled = with(kGemm, "via cc then relu;", "via cc then scale(3, 4), relu;");
    std::string t = scaled;
    t.replace(t.find("tensor C[16,16] int32 tile 16x16 out;"), 37, "tensor C[16,16] int8 acc int32 tile 16x16 out;");
    CHECK(refusal(t).empty());
}

TEST_CASE("the checker's D2 and D4 on the L1 stations", "[program][csp][distributed][check][l1]") {
    // D2: the Streamer fills its own lanes, which name no channel.
    CHECK_THAT(violations(with(kPass, "  channel cy :", "  channel sx : str[0] -> l2[0] slots 3;\n  channel cy :")),
               ContainsSubstring("D2 channel sx (str[0] -> l2[0]): a Streamer fills its own compute tile's L1 lanes"));
    // D4: a lane the 64 x 64 array does not have.
    CHECK_THAT(violations(with(kPass, "to l1[0].a:6 reads 1;", "to l1[0].a:64 reads 1;")),
               ContainsSubstring("D4 str[0], line 24: lane l1[0].a:64 is outside the array's 64 A lanes (one a row)"));
    // D4: a vector longer than a lane is deep.
    std::string wide = sample(kPass);
    wide.replace(wide.find("tensor A[16,16] int8 tile 16x16 in;"), 35, "tensor A[16,128] int8 tile 16x128 in;");
    wide.replace(wide.find("tensor Y[2,16] int8 tile 2x16 out;"), 34, "tensor Y[2,128] int8 tile 2x128 out;");
    CHECK_THAT(violations(wide), ContainsSubstring("a stream of A[0,0]'s row 3 moves 128 elements into l1[0].a:5, which holds "
                                                   "one vector of 64"));
    // D4: the row or column the BlockMover laid out. bm.a lays A out by rows, so `col 3` is not one of its L2 rows.
    CHECK_THAT(violations(with(kPass, "stream A[0,0] row 3", "stream A[0,0] col 3")),
               ContainsSubstring("a stream of A[0,0]'s column 3 from l2[0]:0, where its BlockMover lays it out by rows: an L2 "
                                 "row there holds the tile's row, so the stream names `row 3`"));
    // bm.b lays B out by columns (B pre-arranged): a stream of its tile's columns passes, of its rows does not.
    std::string b = sample(kPass);
    for (const auto& [from, to] : std::initializer_list<std::pair<std::string, std::string>>{
             {"channel fa : bm.a[0]", "channel fa : bm.b[0]"}, {"process bm.a[0]", "process bm.b[0]"},
             {"stream A[0,0] row 3", "stream A[0,0] col 3"}, {"stream A[0,0] row 9", "stream A[0,0] col 9"}})
        b.replace(b.find(from), from.size(), to);
    CHECK(violations(b).empty());
    b.replace(b.find("stream A[0,0] col 9"), 19, "stream A[0,0] row 9");
    CHECK_THAT(violations(b), ContainsSubstring("lays it out by columns: an L2 row there holds the tile's column, so the "
                                                "stream names `col 9`"));
    // D4's residency counts cover the lanes: a lane streamed twice before its one read.
    CHECK_THAT(violations(with(kPass, "to l1[0].a:6 reads 1;", "to l1[0].a:5 reads 1;")),
               ContainsSubstring("D4 slot l1[0].a:5: its residencies declare 2 read(s), and the program makes 1"));
}

TEST_CASE("the levels refuse the L1 actions by name until they run them", "[program][csp][distributed][l1]") {
    // L-B (and L-T1 and L-T2, which share its values' reset) runs them from the plan's step 3 on.
    for (const char* f : {kPass, kGemm}) {
        INFO(f);
        const DistributedProgram p = parse_distributed(sample(f));
        DistributedBehavioral lb;
        CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)), ContainsSubstring("is not run yet: the levels run the L1 stations "
                                                                             "from #962's step 3 on"));
    }
}

TEST_CASE("a printed run of lanes is never longer than the reader takes (CodeRabbit on #964)", "[program][csp][distributed][l1]") {
    // 65537 consecutive lanes, read as a run of 65536 and one more: the printer writes two runs, which read back.
    std::string t = with(kPass, "call pass(l1[0].a:5..7)", "call pass(l1[0].a:0..65536, l1[0].a:65536)");
    t.replace(t.find("tensor Y[2,16] int8 tile 2x16 out;"), 34, "tensor Y[65537,16] int8 tile 65537x16 out;");
    const DistributedProgram p = parse_distributed(t);
    const std::string once = print_distributed(p);
    CHECK_THAT(once, ContainsSubstring("call pass(l1[0].a:0..65536, l1[0].a:65536)"));
    CHECK(print_distributed(parse_distributed(once)) == once);
}

TEST_CASE("an L1 station held to the end is read by no action: it is the backdoor's (CodeRabbit on #964)",
          "[program][csp][distributed][check][l1]") {
    // Lane a:5 held (reads 0), then read by the pass: refused, however many reads the program makes.
    CHECK_THAT(violations(with(kPass, "to l1[0].a:5 reads 1;", "to l1[0].a:5 reads 0;")),
               ContainsSubstring("D4 slot l1[0].a:5: an L1 station held to the end (reads 0) is read only through the "
                                 "harness's backdoor, and the program reads it 1 time(s)"));
    // Residency by residency (CodeRabbit on #964): C[0,0] read once, then Z[0,0] held, in one receiver, and the collect
    // reads Z. The totals match (one read declared, one made), but the read is the held residency's.
    std::string two = with(kGemm, "  tensor C[16,16] int32 tile 16x16 out;",
                           "  tensor C[16,16] int32 tile 16x16 out;\n  tensor Z[16,16] int32 tile 16x16 out;");
    two = edit(two, "call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;",
               "call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;\n"
               "    call gemm(l2[0]:0, l2[0]:1) to Z[0,0] at l1[0].north reads 0;");
    two = edit(two, "collect C[0,0] from l1[0].north", "collect Z[0,0] from l1[0].north");
    CHECK_THAT(violations(two), ContainsSubstring("D4 slot l1[0].north: an L1 station held to the end (reads 0) is read only "
                                                  "through the harness's backdoor, and the program reads Z[0,0] there 1 time(s)"));
    // An L2 slot held to the end may still be read any number of times, as before.
    CHECK_THAT(violations(with(kPass, "feed A[0,0] from l3[0]:1 to l2[0]:0 reads 2", "feed A[0,0] from l3[0]:1 to l2[0]:0 reads 0")),
               !ContainsSubstring("D4 slot l2[0]:0"));
}
