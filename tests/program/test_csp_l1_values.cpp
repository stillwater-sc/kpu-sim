// ============================================================================
// tests/program/test_csp_l1_values.cpp
// The L1 stations' values at L-B, and the backdoor's read of them (#962; docs/plans/streamer-combiner-instructions.md,
// step 3):
//   - M6, programmatically: a stream of a tile's rows into A lanes, the identity pass into the east receiver, and a
//     collect into L2 leave the rows in DRAM bit for bit;
//   - M6, through the backdoor (decision 2a): a lane held to the end holds its vector, a row or a column of its tile;
//   - M7: a gemm into the north receiver and its collect compute exactly what the one action `call gemm ... then
//     stages` computes, at L-B and in the tile-op trace, which replays to L-B's values;
//   - a lane holds one vector: a stream into a held lane waits, and the run deadlocks naming it;
//   - what is refused by name: a pass that changes the number system or the row's length, a slot read of an L1
//     station, the trace's stream, the timed levels (not timed until step 4), and L-B's record (step 4).
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/backdoor.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_record.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/record/dflow_mesh.hpp>

#include <nlohmann/json.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/tile_program_reference.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <filesystem>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using sw::kpu::program::csp::lang::parse_distributed;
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

std::string replaced(std::string t, const std::vector<std::pair<std::string, std::string>>& edits) {
    for (const auto& [from, to] : edits) {
        const auto at = t.find(from);
        INFO(from);
        REQUIRE(at != std::string::npos);
        t.replace(at, from.size(), to);
    }
    return t;
}

// Bit for bit: the same words, -0 told from +0 (CLAUDE.md: where the same data is repeated, bit equality is the bar).
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

std::vector<float> row_of(const TensorOperand& t, Dim r) {
    std::vector<float> v;
    for (Dim c = 0; c < t.cols; ++c) v.push_back(t.values[static_cast<std::size_t>(r) * t.cols + c]);
    return v;
}

// M7's two forms: the gemm into the north receiver and its collect (the sample, with `stages`), and the one action
// `call gemm ... to C at l2[0]:2 ... then stages` with no Combiner process, through the compute tile's channel.
std::string split_form(const std::string& stages) {
    return replaced(sample(kGemm), {{"via cc then relu;", "via cc then " + stages + ";"}});
}
std::string whole_form(const std::string& stages) {
    return replaced(sample(kGemm),
                    {{"channel cc : cmb[0] -> l2[0] slots 2;", "channel cc : cf[0] -> l2[0] slots 2;"},
                     {"call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;",
                      "call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc then " + stages + ";"},
                     {"  process cmb[0] {\n    collect C[0,0] from l1[0].north to l2[0]:2 reads 1 via cc then relu;\n  }\n", ""}});
}
// The fp32 form with a bias: b[0] fed by bm.x into l2[0]:3, read by the stage that adds it.
std::string with_bias(std::string t) {
    return replaced(std::move(t),
                    {{"tensor A[16,16] int8", "tensor A[16,16] fp32"},
                     {"tensor B[16,16] int8", "tensor B[16,16] fp32"},
                     {"tensor C[16,16] int32", "vector b[16] fp32 tile 16 in;\n  tensor C[16,16] fp32"},
                     {"channel ld : dma[0, 0] -> l3[0] slots 0, 1;", "channel ld : dma[0, 0] -> l3[0] slots 0, 1, 3;\n"
                                                                     "  channel fx : bm.x[0] -> l2[0] slots 3;"},
                     {"    store C[0,0] via st;", "    load b[0] to l3[0]:3 reads 1 via ld;\n    store C[0,0] via st;"},
                     {"  process bm.b[0] {", "  process bm.x[0] {\n    feed b[0] from l3[0]:3 to l2[0]:3 reads 1 via fx;\n  }\n"
                                             "  process bm.b[0] {"}});
}

TileProgram run_lb(const DistributedProgram& p, const TileProgram& in) {
    DistributedBehavioral lb;
    lb.run(p, in);
    return lb.result();
}

} // namespace

TEST_CASE("M6: two rows streamed into A lanes, passed east and collected, land in DRAM bit for bit",
          "[program][csp][distributed][l1][behavioral]") {
    const DistributedProgram p = parse_distributed(sample(kPass));
    const TileProgram in = distributed_inputs(p, 5);
    DistributedBehavioral lb;
    const auto sum = lb.run(p, in);
    CHECK(sum.actions == 9);
    const TensorOperand& A = in.operand("A");
    const TensorOperand& Y = lb.result().operand("Y");
    // Y[0,0]'s row 0 is lane 5's vector, A[0,0]'s row 3; its row 1 lane 6's, A's row 9.
    CHECK(same_bits(row_of(Y, 0), row_of(A, 3)));
    CHECK(same_bits(row_of(Y, 1), row_of(A, 9)));
    // A row that is not one of them would differ: the check can fail.
    CHECK_FALSE(same_bits(row_of(Y, 0), row_of(A, 4)));
    // The lanes and the receiver were read once each, so they are free; so is every slot.
    backdoor::Log log;
    for (const SlotRef& s : {SlotRef{SlotRef::Pool::L1, 0, 5, SlotRef::Station::A}, SlotRef{SlotRef::Pool::L1, 0, 6, SlotRef::Station::A},
                             SlotRef{SlotRef::Pool::L1, 0, 0, SlotRef::Station::East}})
        CHECK_FALSE(backdoor::l1(lb.values(), s, log).has_value());
    CHECK(log.uses.size() == 3);
    CHECK(lb.values().slots().empty());
}

TEST_CASE("M6 through the backdoor: a lane held to the end holds its tile's row, or its column",
          "[program][csp][distributed][l1][behavioral][backdoor]") {
    // Only the stream: A[0,0]'s row 3 into lane a:5, held to the end (reads 0), and no pass.
    const std::string held = replaced(sample(kPass), {
        {"    stream A[0,0] row 9 from l2[0]:0 to l1[0].a:6 reads 1;\n", ""},
        {"to l1[0].a:5 reads 1;", "to l1[0].a:5 reads 0;"},
        {"feed A[0,0] from l3[0]:1 to l2[0]:0 reads 2 via fa;", "feed A[0,0] from l3[0]:1 to l2[0]:0 reads 1 via fa;"},
        {"  channel cy : cmb[0] -> l2[0] slots 1;\n  channel dc : bm.c[0] -> l3[0] slots 2;\n  channel st : bm.N[0] -> dma[0, 0] credits 1;\n", ""},
        {"    store Y[0,0] via st;\n", ""},
        {"  process cf[0] {\n    call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;\n  }\n", ""},
        {"  process cmb[0] {\n    collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n  }\n", ""},
        {"  process bm.c[0] {\n    drain Y[0,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;\n  }\n", ""},
        {"  process bm.N[0] {\n    push Y[0,0] from l3[0]:2 to dma[0, 0] via st;\n  }\n", ""}});
    const DistributedProgram p = parse_distributed(held);
    const TileProgram in = distributed_inputs(p, 9);
    DistributedBehavioral lb;
    lb.run(p, in);
    backdoor::Log log;
    const SlotRef a5{SlotRef::Pool::L1, 0, 5, SlotRef::Station::A};
    const auto got = backdoor::l1(lb.values(), a5, log);
    REQUIRE(got.has_value());
    CHECK(got->name == "A[0,0] row 3");
    CHECK(got->tile.to_string() == "A[0,0]");
    CHECK(same_bits(got->value, row_of(in.operand("A"), 3)));
    REQUIRE(log.uses.size() == 1);
    CHECK(log.uses[0] == "L-B: read l1[0].a:5: A[0,0] row 3");   // every use recorded
    // The backdoor is its own interface: a slot read of a station is refused, and the backdoor reads no slot.
    CHECK_THROWS_WITH(lb.slot(a5), ContainsSubstring("is an L1 station: the harness reads it through the backdoor"));
    CHECK_THROWS_WITH(backdoor::l1(lb.values(), SlotRef{SlotRef::Pool::L2, 0, 0}, log),
                      ContainsSubstring("the backdoor reads an L1 station, and l2[0]:0 is a slot"));

    // A column, from a tile bm.b laid out by columns, into a B lane.
    const std::string col = replaced(held, {{"channel fa : bm.a[0]", "channel fa : bm.b[0]"},
                                            {"process bm.a[0]", "process bm.b[0]"},
                                            {"stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 0;",
                                             "stream A[0,0] col 11 from l2[0]:0 to l1[0].b:2 reads 0;"}});
    const DistributedProgram q = parse_distributed(col);
    DistributedBehavioral lc;
    lc.run(q, in);
    const auto c = backdoor::l1(lc.values(), SlotRef{SlotRef::Pool::L1, 0, 2, SlotRef::Station::B}, log);
    REQUIRE(c.has_value());
    CHECK(c->name == "A[0,0] col 11");
    std::vector<float> want;
    for (Dim r = 0; r < 16; ++r) want.push_back(in.operand("A").values[static_cast<std::size_t>(r) * 16 + 11]);
    CHECK(same_bits(c->value, want));
}

TEST_CASE("M7: a gemm into the north receiver and its collect compute what `call gemm ... then stages` computes",
          "[program][csp][distributed][l1][behavioral]") {
    // Bit for bit: the same kernel and the same stages, on the same whole result, at one level.
    struct Case {
        std::string name, split, whole;
    };
    std::vector<Case> cases;
    for (const char* stages : {"relu"}) cases.push_back({stages, split_form(stages), whole_form(stages)});
    // No stage: a direct write. The one-action form is the plain gemm.
    cases.push_back({"direct", replaced(sample(kGemm), {{" via cc then relu;", " via cc;"}}),
                     replaced(whole_form("relu"), {{" via cc then relu;", " via cc;"}})});
    // An acc result's scale, then an activation.
    const std::vector<std::pair<std::string, std::string>> acc = {
        {"tensor C[16,16] int32 tile 16x16 out;", "tensor C[16,16] int8 acc int32 tile 16x16 out;"}};
    cases.push_back({"acc", replaced(split_form("scale(3, 6), relu"), acc), replaced(whole_form("scale(3, 6), relu"), acc)});
    // fp32 with a bias, an epilogue operand the collect reads from L2.
    cases.push_back({"bias", with_bias(split_form("add(b[0] at l2[0]:3), relu")),
                     with_bias(whole_form("add(b[0] at l2[0]:3), relu"))});
    for (const Case& c : cases) {
        INFO(c.name);
        const DistributedProgram ps = parse_distributed(c.split);
        const DistributedProgram pw = parse_distributed(c.whole);
        const TileProgram in = distributed_inputs(pw, 11);
        const TileProgram s = run_lb(ps, in);
        const TileProgram w = run_lb(pw, in);
        CHECK(same_bits(s.operand("C").values, w.operand("C").values));
        // And the stages did something (relu clamps a negative product), so the equality is not two zeros.
        CHECK(std::any_of(w.operand("C").values.begin(), w.operand("C").values.end(), [](float v) { return v != 0.0f; }));
    }
    // A stage the whole form does not have is told apart: the comparison can fail.
    const DistributedProgram ps = parse_distributed(split_form("relu"));
    const DistributedProgram pw = parse_distributed(replaced(whole_form("relu"), {{" via cc then relu;", " via cc;"}}));
    const TileProgram in = distributed_inputs(pw, 11);
    CHECK_FALSE(same_bits(run_lb(ps, in).operand("C").values, run_lb(pw, in).operand("C").values));
}

TEST_CASE("M7 in the tile-op trace: the collect's form records the one action's ops, and replays to L-B's values",
          "[program][csp][distributed][l1][tileops]") {
    for (const std::string& stages : {std::string("relu"), std::string("scale(3, 6), relu")}) {
        INFO(stages);
        std::string split = split_form(stages), whole = whole_form(stages);
        if (stages != "relu") {
            split = replaced(split, {{"tensor C[16,16] int32 tile 16x16 out;", "tensor C[16,16] int8 acc int32 tile 16x16 out;"}});
            whole = replaced(whole, {{"tensor C[16,16] int32 tile 16x16 out;", "tensor C[16,16] int8 acc int32 tile 16x16 out;"}});
        }
        const DistributedProgram ps = parse_distributed(split), pw = parse_distributed(whole);
        const TileProgram in = distributed_inputs(pw, 13);
        std::map<std::string, TileProgram> traces;
        for (const auto& [name, p] : {std::pair<std::string, const DistributedProgram*>{"split", &ps}, {"whole", &pw}}) {
            DistributedBehavioral lb;
            lb.run(*p, in);
            TileProgram t = distributed_tileops(*p, in, lb.executed());
            TileProgramReference ref;
            REQUIRE_NOTHROW(ref.run(t));
            INFO(name << ": " << compare_trace(*p, t, lb.result()));
            CHECK(compare_trace(*p, t, lb.result()).empty());
            traces.emplace(name, std::move(t));
        }
        // The same ops, kind by kind, in order, apart from where the operands' releases fall (the split form frees A and
        // B as its gemm ends, before the collect's stages).
        const auto kinds = [](const TileProgram& t) {
            std::vector<int> v;
            for (const TileOp& op : t.ops())
                if (op.kind != TileOpKind::L2Release && op.kind != TileOpKind::L3Release) v.push_back(static_cast<int>(op.kind));
            return v;
        };
        CHECK(kinds(traces.at("split")) == kinds(traces.at("whole")));
        const auto count = [](const TileProgram& t, TileOpKind k) {
            return std::count_if(t.ops().begin(), t.ops().end(), [&](const TileOp& op) { return op.kind == k; });
        };
        for (TileOpKind k : {TileOpKind::L2Release, TileOpKind::L3Release})
            CHECK(count(traces.at("split"), k) == count(traces.at("whole"), k));
        CHECK(count(traces.at("split"), TileOpKind::Activation) == 1);
        CHECK(count(traces.at("split"), TileOpKind::Drain) == 1);
    }
    // A stream moves one vector, which the trace (whole tiles) has no op for.
    const DistributedProgram p = parse_distributed(sample(kPass));
    const TileProgram in = distributed_inputs(p, 3);
    DistributedBehavioral lb;
    lb.run(p, in);
    CHECK_THROWS_WITH(distributed_tileops(p, in, lb.executed()),
                      ContainsSubstring("a stream moves one vector of A[0,0] into l1[0].a:5: the tile-op trace moves whole tiles"));
}

TEST_CASE("a lane holds one vector: a stream into a held lane waits for it, and the run deadlocks naming it",
          "[program][csp][distributed][l1][behavioral]") {
    const std::string twice = replaced(sample(kPass), {{"to l1[0].a:5 reads 1;", "to l1[0].a:5 reads 0;"},
                                                       {"to l1[0].a:6 reads 1;", "to l1[0].a:5 reads 1;"}});
    const DistributedProgram p = parse_distributed(twice);
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)),
                      ContainsSubstring("str[0], line 24: its destination l1[0].a:5 still holds A[0,0] row 3 (held)"));
}

TEST_CASE("a pass carries its lanes' words unchanged: another number system or row length is refused",
          "[program][csp][distributed][l1][behavioral]") {
    const DistributedProgram wide = parse_distributed(
        replaced(sample(kPass), {{"tensor Y[2,16] int8 tile 2x16 out;", "tensor Y[2,16] int32 tile 2x16 out;"}}));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(wide, distributed_inputs(wide)),
                      ContainsSubstring("a pass carries its lanes' words unchanged, so Y is in A[0,0] row 3's number system, "
                                        "int8, not int32"));
    const DistributedProgram short_row = parse_distributed(
        replaced(sample(kPass), {{"tensor Y[2,16] int8 tile 2x16 out;", "tensor Y[2,8] int8 tile 2x8 out;"}}));
    DistributedBehavioral lc;
    CHECK_THROWS_WITH(lc.run(short_row, distributed_inputs(short_row)),
                      ContainsSubstring("lane l1[0].a:5 holds A[0,0] row 3, 16 element(s), and a row of Y[0,0] has 8"));
}

TEST_CASE("L-B's .dflow records the stream and collect steps, and no L1 station's snapshot",
          "[program][csp][distributed][l1][record]") {
    namespace rec = sw::kpu::program::record;
    using R = rec::DflowMeshRecord;
    for (const char* f : {kPass, kGemm}) {
        INFO(f);
        const DistributedProgram p = parse_distributed(sample(f));
        const TileProgram in = distributed_inputs(p, 3);
        const R r = behavioral_dflow(p, in, "test");
        DistributedBehavioral lb;
        lb.run(p, in);
        REQUIRE(r.steps.size() == lb.executed().size());
        std::set<std::uint64_t> snapped;
        for (const auto& s : r.snapshots)
            if (s.step != R::kNone64) snapped.insert(s.step);
        for (std::size_t k = 0; k < lb.executed().size(); ++k) {
            const MeshAction& a = p.actions[lb.executed()[k]];
            INFO(k);
            const std::string kind = rec::dflow7_step_kinds().at(r.steps[k].kind);
            const std::string proc = rec::dflow7_processes().at(r.steps[k].process);
            if (a.kind == MeshAction::Kind::Stream) CHECK((kind == "stream" && proc == "str"));
            if (a.kind == MeshAction::Kind::Collect) CHECK((kind == "collect" && proc == "cmb"));
            // An action into an L1 station leaves no snapshot; a collect's lands in its L2 slot.
            const bool into_l1 = a.to && a.to->pool == SlotRef::Pool::L1;
            if (into_l1) CHECK(snapped.count(k) == 0);
            if (a.kind == MeshAction::Kind::Collect) {
                REQUIRE(snapped.count(k) == 1);
                for (const auto& s : r.snapshots)
                    if (s.step == k) CHECK((rec::dflow7_layers().at(s.layer) == "l2" && s.slot == a.to->slot));
            }
        }
        // Written and read back; and a record written before #962's lists reads as version 7's.
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("kpu_l1_dflow_" + std::string(f));
        std::filesystem::remove_all(dir);
        rec::write_dflow_mesh(r, dir.string());
        const R back = rec::read_dflow_mesh(dir.string());
        CHECK(back.steps.size() == r.steps.size());
        for (std::size_t k = 0; k < r.steps.size(); ++k) CHECK(back.steps[k].kind == r.steps[k].kind);
        std::filesystem::remove_all(dir);
    }
}

TEST_CASE("a .dflow v7 record written before the stream and collect steps still reads", "[program][record][dflow7][l1]") {
    namespace rec = sw::kpu::program::record;
    // A record its lists set back to those before #962, by hand in its manifest. Its steps name only the first six
    // kinds and four processes, as such a record's do: a program with no L1 station.
    const DistributedProgram p = parse_distributed(R"(csp 2
program plain machine mesh(1x1) {
  tensor A[16,16] int8 tile 16x16 in;
  tensor B[16,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; }
  process bm.b[0] { feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; }
  process cf[0] { call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc; }
  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc; }
  process bm.N[0] { push C[0,0] from l3[0]:2 to dma[0, 0] via st; }
}
)");
    const TileProgram in = distributed_inputs(p, 3);
    const auto r = behavioral_dflow(p, in, "test");
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kpu_l1_dflow_before";
    std::filesystem::remove_all(dir);
    rec::write_dflow_mesh(r, dir.string());
    // Its manifest's lists, as JSON.
    const auto set_list = [&](const char* key, std::vector<std::string> v) {
        nlohmann::json m = nlohmann::json::parse(read_file((dir / "manifest.json").string()));
        m[key] = std::move(v);
        std::ofstream((dir / "manifest.json").string(), std::ios::binary | std::ios::trunc) << m.dump(2);
    };
    set_list("processes", {"dma", "bm", "str", "cf"});
    // A record with no stream or collect step: back to the six kinds.
    set_list("step_kinds", {"load", "push", "feed", "drain", "store", "call"});
    CHECK_NOTHROW(rec::read_dflow_mesh(dir.string()));
    // A list that is neither is refused.
    set_list("step_kinds", {"load", "push", "feed", "drain", "store"});
    CHECK_THROWS_WITH(rec::read_dflow_mesh(dir.string()), ContainsSubstring("its step_kinds are not version 7's"));
    std::filesystem::remove_all(dir);
    // A record that declares the lists before #962 and names a collect step by the Combiner: its own lists bound its
    // steps, so it is refused (CodeRabbit, local review of 4c).
    const DistributedProgram g = parse_distributed(sample(kGemm));
    rec::write_dflow_mesh(behavioral_dflow(g, distributed_inputs(g, 3), "test"), dir.string());
    set_list("processes", {"dma", "bm", "str", "cf"});
    set_list("step_kinds", {"load", "push", "feed", "drain", "store", "call"});
    CHECK_THROWS_WITH(rec::read_dflow_mesh(dir.string()), ContainsSubstring("a step's kind or process"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("an L1 station held to the end is read by no action at L-B either (CodeRabbit on #964)",
          "[program][csp][distributed][l1][behavioral]") {
    const DistributedProgram p = parse_distributed(replaced(sample(kPass), {{"to l1[0].a:5 reads 1;", "to l1[0].a:5 reads 0;"}}));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)),
                      ContainsSubstring("reads l1[0].a:5, which is held to the end (reads 0): an L1 station held so is read "
                                        "only through the harness's backdoor"));
}
