// ============================================================================
// tests/program/test_csp_distributed.cpp
// The CSP program bound to a mesh, and its text form, `csp 2` (#605; docs/plans/distributed-csp-programs.md
// §3.2): the samples read, print and read back to the same program; a program built in C++ prints
// as its text; and a program whose names or roles do not fit is refused, naming the action.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>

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

const char* kDir = "tests/program/csp/distributed/";

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

// The gemm sample with one line replaced, for the refusals.
std::string gemm_with(const std::string& from, const std::string& to) {
    std::string t = read_file(std::string(kDir) + "gemm_one_tile_node1.dcsp");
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

} // namespace

TEST_CASE("the samples read, and print and read back to the same program", "[program][csp][distributed]") {
    for (const char* f : {"vector_to_node3.dcsp", "gemm_one_tile_node1.dcsp"}) {
        INFO(f);
        const DistributedProgram p = parse_distributed(read_file(std::string(kDir) + f));
        CHECK(validate_structure(p).empty());
        const std::string once = print_distributed(p);
        const DistributedProgram q = parse_distributed(once);
        CHECK(print_distributed(q) == once);
        CHECK(q.actions.size() == p.actions.size());
        CHECK(q.channels.size() == p.channels.size());
    }
}

TEST_CASE("the vector sample: one load, two one-hop pushes, each in its own process", "[program][csp][distributed]") {
    const DistributedProgram p = parse_distributed(read_file(std::string(kDir) + "vector_to_node3.dcsp"));
    CHECK(p.rows == 2);
    CHECK(p.cols == 2);
    REQUIRE(p.processes.size() == 3);
    CHECK(p.processes[0].id.to_string() == "dma[0, 0]");
    CHECK(p.processes[1].id.to_string() == "bm.E[0]");
    CHECK(p.processes[2].id.to_string() == "bm.S[1]");
    const MeshAction& last = p.actions.at(p.processes[2].actions.at(0));
    CHECK(last.kind == MeshAction::Kind::Push);
    CHECK(last.from->to_string() == "l3[1]:0");
    CHECK(last.to->to_string() == "l3[3]:0");
    CHECK(last.reads == 0);                                // held at node 3 to the end
    CHECK(last.opens());
    CHECK(p.channels[last.channel].name == "s13");
}

TEST_CASE("the gemm sample: a residency per write, an edge push to a store", "[program][csp][distributed]") {
    const DistributedProgram p = parse_distributed(read_file(std::string(kDir) + "gemm_one_tile_node1.dcsp"));
    std::size_t opens = 0;
    for (const MeshAction& a : p.actions) opens += a.opens();
    CHECK(opens == 6);                                     // two loads, two feeds, the call, the drain
    const MeshChannel& st = p.channels.at(p.channel_index("st"));
    CHECK(st.to == MeshChannel::To::Dma);
    CHECK(st.credit_count() == 2);
    CHECK(p.channels.at(p.channel_index("ld")).credit_count() == 2);
}

TEST_CASE("a program built in C++ prints as its text", "[program][csp][distributed]") {
    DistributedProgram p;
    p.name = "built";
    p.rows = 1;
    p.cols = 2;
    p.operands.push_back(MeshOperand{"x", true, 8, 1, 8, 1, "int8", "in"});
    p.channels.push_back(MeshChannel{"in0", ProcessId{Role::Dma, 0, 0, 1}, MeshChannel::To::L3, 0, 0, 0, {3}, 0});
    p.channels.push_back(MeshChannel{"e", ProcessId{Role::SendE, 0, 0, 0}, MeshChannel::To::L3, 1, 0, 0, {0}, 0});
    MeshAction load;
    load.kind = MeshAction::Kind::Load;
    load.tile = TileCoord{"x", 0, 0};
    load.to = SlotRef{SlotRef::Pool::L3, 0, 3};
    load.reads = 1;
    load.channel = 0;
    MeshAction push;
    push.kind = MeshAction::Kind::Push;
    push.tile = TileCoord{"x", 0, 0};
    push.from = SlotRef{SlotRef::Pool::L3, 0, 3};
    push.to = SlotRef{SlotRef::Pool::L3, 1, 0};
    push.channel = 1;
    p.actions = {load, push};
    p.processes = {MeshProcess{ProcessId{Role::Dma, 0, 0, 1}, {0}}, MeshProcess{ProcessId{Role::SendE, 0, 0, 0}, {1}}};
    REQUIRE(validate_structure(p).empty());
    CHECK(print_distributed(p) ==
          "csp 2\n"
          "program built machine mesh(1x2) {\n"
          "  vector x[8] int8 tile 8 in;\n"
          "\n"
          "  channel in0 : dma[0, 1] -> l3[0] slots 3;\n"
          "  channel e : bm.E[0] -> l3[1] slots 0;\n"
          "\n"
          "  process dma[0, 1] {\n"
          "    load x[0] to l3[0]:3 reads 1 via in0;\n"
          "  }\n"
          "\n"
          "  process bm.E[0] {\n"
          "    push x[0] from l3[0]:3 to l3[1]:0 reads 0 via e;\n"
          "  }\n"
          "}\n");
}

TEST_CASE("a program whose names, roles or slots do not fit is refused, naming the action",
          "[program][csp][distributed]") {
    // An action in a process of another role.
    CHECK_THAT(refusal(gemm_with("feed A[0,0] from l3[1]:0", "drain A[0,0] from l3[1]:0")),
               ContainsSubstring("a drain does not run in bm.a"));
    // A channel another process sends on.
    CHECK_THAT(refusal(gemm_with("to l2[1]:1 reads 1 via fb", "to l2[1]:1 reads 1 via fa")),
               ContainsSubstring("channel fa is bm.a[1]'s, not this process's"));
    // A slot its channel does not own.
    CHECK_THAT(refusal(gemm_with("load B[0,0] to l3[1]:1", "load B[0,0] to l3[1]:5")),
               ContainsSubstring("slot l3[1]:5 is not one of channel ld's"));
    // Two channels owning one slot.
    CHECK_THAT(refusal(gemm_with("channel fb : bm.b[1] -> l2[1] slots 1;", "channel fb : bm.b[1] -> l2[1] slots 0;")),
               ContainsSubstring("slot l2[1]:0 belongs to channel fa already"));
    // A feed into another node's compute tile.
    CHECK_THAT(refusal(gemm_with("channel fa : bm.a[1] -> l2[1] slots 0;", "channel fa : bm.a[1] -> l2[0] slots 0;")),
               ContainsSubstring("which goes to l2[0]"));
    // A mover reading another node's L3.
    CHECK_THAT(refusal(gemm_with("drain C[0,0] from l2[1]:2", "drain C[0,0] from l2[0]:2")),
               ContainsSubstring("reads l2[0]:2, not its own node's L2"));
    // A tile outside its operand.
    CHECK_THAT(refusal(gemm_with("load B[0,0]", "load B[1,0]")), ContainsSubstring("tile B[1,0] is outside B's tiles"));
    CHECK_THAT(refusal(gemm_with("load B[0,0]", "load Q[0,0]")), ContainsSubstring("tile Q[0,0] is not a declared operand's"));
    // A channel that is not declared, and one declared twice.
    CHECK_THAT(refusal(gemm_with("reads 1 via fb;", "reads 1 via nope;")), ContainsSubstring("channel 'nope' is not declared"));
    CHECK_THAT(refusal(gemm_with("channel fb :", "channel fa :")), ContainsSubstring("channel fa is declared twice"));
    // A store through a channel into another engine, and a push naming the wrong engine.
    CHECK_THAT(refusal(gemm_with("store C[0,0] via st;", "store C[0,0] via ld;")),
               ContainsSubstring("a store receives from a channel into its own engine"));
    CHECK_THAT(refusal(gemm_with("to dma[0, 0] via st;", "to dma[1, 0] via st;")),
               ContainsSubstring("the push names dma[1, 0], but channel st goes to dma[0, 0]"));
    // Off the mesh.
    CHECK_THAT(refusal(gemm_with("channel dc : bm.c[1] -> l3[1] slots 2;", "channel dc : bm.c[1] -> l3[9] slots 2;")),
               ContainsSubstring("l3[9] is off the mesh"));
    // A store buffer with no credits, and syntax.
    CHECK_THAT(refusal(gemm_with("credits 2", "credits 0")), ContainsSubstring("needs credits, its store buffer"));
    CHECK_THAT(refusal(gemm_with("call gemm", "kall gemm")), ContainsSubstring("'kall' is not an action"));
    CHECK_THAT(refusal(gemm_with("process bm.N[1]", "process bm.Q[1]")), ContainsSubstring("'bm.Q' is not a process"));
    CHECK_THAT(refusal("csp 3\nprogram x machine mesh(1x1) { }"), ContainsSubstring("reads csp 2, the bound format, not csp 3"));
    // The mesh form's old header names the one change to make; a structured program's header is named too.
    CHECK_THAT(refusal("dcsp 1\nprogram x machine mesh(1x1) { }"), ContainsSubstring("'dcsp 1' is now 'csp 2'"));
    CHECK_THAT(refusal("csp 1.1\nprogram x machine mesh(1x1) { }"), ContainsSubstring("a structured program"));
    // The refusal names the action's line.
    CHECK_THAT(refusal(gemm_with("load B[0,0] to l3[1]:1", "load B[0,0] to l3[1]:5")), ContainsSubstring("line 19"));
}

TEST_CASE("an accumulating call merges into a live result and names no channel", "[program][csp][distributed]") {
    const std::string acc = gemm_with("    call gemm(l2[1]:0, l2[1]:1) to C[0,0] at l2[1]:2 reads 1 via cc;\n",
                                      "    call gemm(l2[1]:0, l2[1]:1) to C[0,0] at l2[1]:2 reads 1 via cc;\n"
                                      "    call gemm(l2[1]:0, l2[1]:1) acc l2[1]:2;\n");
    const DistributedProgram p = parse_distributed(acc);
    const MeshAction& a = p.actions.at(p.processes.at(3).actions.at(1));
    CHECK(a.accumulate);
    CHECK_FALSE(a.opens());
    CHECK(print_distributed(parse_distributed(print_distributed(p))) == print_distributed(p));
    CHECK_THAT(refusal(gemm_with("    call gemm(l2[1]:0, l2[1]:1) to C[0,0] at l2[1]:2 reads 1 via cc;\n",
                                 "    call gemm(l2[1]:0, l2[1]:1) acc l2[0]:2;\n")),
               ContainsSubstring("a call accumulates into its own compute tile's L2"));
}

TEST_CASE("a program with CRLF line endings reads as the same program", "[program][csp][distributed]") {
    const std::string lf = read_file(std::string(kDir) + "gemm_one_tile_node1.dcsp");
    std::string crlf;
    for (char c : lf) {
        if (c == '\n') crlf += '\r';
        crlf += c;
    }
    CHECK(print_distributed(parse_distributed(crlf)) == print_distributed(parse_distributed(lf)));
}

// ---- regressions from the review of #631

TEST_CASE("an operand's I/O mode is in, out, inout or temp", "[program][csp][distributed]") {
    DistributedProgram p = parse_distributed(read_file(std::string(kDir) + "vector_to_node3.dcsp"));
    for (const char* io : {"in", "out", "inout"}) {
        p.operands[0].io = io;
        CHECK(validate_structure(p).empty());
    }
    p.operands[0].io = "";                                 // would print `... tile 16x16 ;`, which no reader reads
    CHECK_THAT(validate_structure(p), ContainsSubstring("operand A is '', not in, out, inout or temp"));
}

TEST_CASE("each action kind fills its own pool", "[program][csp][distributed]") {
    // A feed into an L3 slot its channel owns: the channel and node checks alone let it through.
    std::string t = gemm_with("channel fa : bm.a[1] -> l2[1] slots 0;", "channel fa : bm.a[1] -> l3[1] slots 3;");
    const std::string from = "feed A[0,0] from l3[1]:0 to l2[1]:0 reads 1 via fa;";
    t.replace(t.find(from), from.size(), "feed A[0,0] from l3[1]:0 to l3[1]:3 reads 1 via fa;");
    CHECK_THAT(refusal(t), ContainsSubstring("a feed fills an L2 slot, not l3[1]:3"));
    // A drain into an L2 slot.
    std::string d = gemm_with("channel dc : bm.c[1] -> l3[1] slots 2;", "channel dc : bm.c[1] -> l2[1] slots 7;");
    const std::string dfrom = "drain C[0,0] from l2[1]:2 to l3[1]:2 reads 1 via dc;";
    d.replace(d.find(dfrom), dfrom.size(), "drain C[0,0] from l2[1]:2 to l2[1]:7 reads 1 via dc;");
    CHECK_THAT(refusal(d), ContainsSubstring("a drain fills an L3 slot, not l2[1]:7"));
}

TEST_CASE("any 32-bit count prints and reads back; a larger one is refused", "[program][csp][distributed]") {
    DistributedProgram p = parse_distributed(read_file(std::string(kDir) + "vector_to_node3.dcsp"));
    p.actions[0].reads = 4000000000u;                      // ten digits, within uint32
    const DistributedProgram q = parse_distributed(print_distributed(p));
    CHECK(q.actions[0].reads == 4000000000u);
    CHECK_THAT(refusal(gemm_with("load A[0,0] to l3[1]:0 reads 1", "load A[0,0] to l3[1]:0 reads 4294967296")),
               ContainsSubstring("out of range (0 to 4294967295)"));
}

TEST_CASE("an operand near the 32-bit maximum still has its tiles", "[program][csp][distributed]") {
    std::string t = read_file(std::string(kDir) + "vector_to_node3.dcsp");
    const std::string from = "tensor A[16,16] int8 tile 16x16 in;";
    t.replace(t.find(from), from.size(), "tensor A[4294967295,16] int8 tile 16x16 in;");
    const DistributedProgram p = parse_distributed(t);     // A[0,0] is inside A's tiles
    CHECK(p.operands[0].tile_grid_rows() == 268435456u);   // ceil(4294967295 / 16)
    CHECK(p.operands[0].tile_grid_cols() == 1u);
}

TEST_CASE("every action has exactly one place, in one process", "[program][csp][distributed]") {
    DistributedProgram p = parse_distributed(read_file(std::string(kDir) + "gemm_one_tile_node1.dcsp"));
    DistributedProgram twice = p;
    twice.processes.back().actions.push_back(twice.processes.back().actions.front());   // the push, listed again
    CHECK_THAT(validate_structure(twice), ContainsSubstring("is listed twice; an action has one place, in one process"));
    DistributedProgram orphan = p;
    orphan.processes.back().actions.clear();
    CHECK_THAT(validate_structure(orphan), ContainsSubstring("is in no process, so it never runs"));
    DistributedProgram ghost = p;
    ghost.processes.back().actions.push_back(99);
    CHECK_THAT(validate_structure(ghost), ContainsSubstring("lists action 99, which does not exist"));
}

TEST_CASE("a call with two results reads, prints and reads back (getrf's pivot, lu-at-lca step 3)", "[program][csp][distributed]") {
    for (const char* f : {"lu_2x2_64_cyclic.dcsp", "lu_4x4_64.dcsp"}) {
        INFO(f);
        const DistributedProgram p = parse_distributed(read_file(std::string(kDir) + f));
        const std::string once = print_distributed(p);
        CHECK(print_distributed(parse_distributed(once)) == once);
        std::size_t two = 0;
        for (const MeshAction& a : p.actions)
            if (a.to2) {
                ++two;
                CHECK(a.op == "getrf");
                CHECK(a.tile2->operand == "P");
                CHECK(a.reads2 == 1);
            }
        CHECK(two == 4);                                        // one getrf a step, 4 x 4 tiles
    }
    CHECK_THAT(print_distributed(parse_distributed(read_file(std::string(kDir) + "lu_2x2_64_cyclic.dcsp"))),
               ContainsSubstring("call getrf(A[0,0] at l2[0]:0) to LU[0,0] at l2[0]:2 reads 1, P[0] at l2[0]:3 reads 1 via cc0;"));
}

TEST_CASE("a call's second result is an operand's tile, in a slot of its own channel, not the first's",
          "[program][csp][distributed]") {
    const std::string t = read_file(std::string(kDir) + "lu_2x2_64_cyclic.dcsp");
    const auto with = [&](const std::string& to) {
        std::string s = t;
        const std::string from = "P[0] at l2[0]:3 reads 1 via cc0;";
        const auto at = s.find(from);
        REQUIRE(at != std::string::npos);
        return s.replace(at, from.size(), to);
    };
    CHECK_THAT(refusal(with("P[0] at l2[0]:2 reads 1 via cc0;")), ContainsSubstring("a call's two results fill one slot"));
    CHECK_THAT(refusal(with("P[0] at l2[0]:4 reads 1 via cc0;")), ContainsSubstring("slot l2[0]:4 is not one of channel cc0's"));
    CHECK_THAT(refusal(with("P[0] at l2[1]:3 reads 1 via cc0;")),
               ContainsSubstring("a call's second result fills its own compute tile's L2"));
    CHECK_THAT(refusal(with("Q[0] at l2[0]:3 reads 1 via cc0;")), ContainsSubstring("tile Q[0,0] is not a declared operand's"));
    CHECK_THAT(refusal(with("P[9] at l2[0]:3 reads 1 via cc0;")), ContainsSubstring("tile P[9,0] is outside P's tiles"));
}

TEST_CASE("only a call that writes a fresh result has a second result, however the program is built",
          "[program][csp][distributed]") {
    // Built in C++, past the parser: an accumulating call, and a store, given a second result.
    DistributedProgram p = parse_distributed(read_file(std::string(kDir) + "lu_2x2_64_cyclic.dcsp"));
    REQUIRE(validate_structure(p).empty());
    const auto first = [&](MeshAction::Kind k) {
        for (MeshAction& a : p.actions)
            if (a.kind == k) return &a;
        FAIL("no such action");
        return static_cast<MeshAction*>(nullptr);
    };
    MeshAction* store = first(MeshAction::Kind::Store);
    store->tile2 = TileCoord{"P", 0, 0};
    store->to2 = SlotRef{SlotRef::Pool::L2, 0, 3};
    CHECK_THAT(validate_structure(p), ContainsSubstring("only a call that writes a fresh result opens a second result"));
    store->tile2.reset();
    store->to2.reset();
    MeshAction* call = first(MeshAction::Kind::Call);
    call->accumulate = true;
    call->tile2 = TileCoord{"Q", 0, 0};
    CHECK_THAT(validate_structure(p), ContainsSubstring("only a call that writes a fresh result opens a second result"));
}

TEST_CASE("a call's operand may name the tile its slot must hold, and prints and reads back", "[program][csp][distributed]") {
    const std::string t = read_file(std::string(kDir) + "lu_2x2_64_cyclic.dcsp");
    const DistributedProgram p = parse_distributed(t);
    std::size_t named = 0;
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Call) {
            REQUIRE(a.arg_tiles.size() == a.args.size());
            for (std::size_t i = 0; i < a.args.size(); ++i) named += a.arg_tile(i) != nullptr;
        }
    CHECK(named > 0);
    const std::string once = print_distributed(p);
    CHECK(print_distributed(parse_distributed(once)) == once);
    CHECK_THAT(once, ContainsSubstring("call trsm_ur(LU[0,0] at l2[0]:4, A[2,0] at l2[0]:0) to A1[2,0]"));
    // Named and bare operands mix in one call; a call with no named operand keeps an empty list.
    const auto with = [&](const std::string& from, const std::string& to) {
        std::string s = t;
        const auto at = s.find(from);
        REQUIRE(at != std::string::npos);
        return s.replace(at, from.size(), to);
    };
    const DistributedProgram mixed = parse_distributed(with("call trsm_ur(LU[0,0] at l2[0]:4, A[2,0] at l2[0]:0)", "call trsm_ur(l2[0]:4, A[2,0] at l2[0]:0)"));
    const DistributedProgram bare = parse_distributed(with("call trsm_ur(LU[0,0] at l2[0]:4, A[2,0] at l2[0]:0)", "call trsm_ur(l2[0]:4, l2[0]:0)"));
    for (const MeshAction& a : mixed.actions)
        if (a.kind == MeshAction::Kind::Call && a.op == "trsm_ur" && a.tile.to_string() == "A1[2,0]") {
            CHECK(a.arg_tile(0) == nullptr);
            REQUIRE(a.arg_tile(1) != nullptr);
            CHECK(a.arg_tile(1)->to_string() == "A[2,0]");
        }
    for (const MeshAction& a : bare.actions)
        if (a.kind == MeshAction::Kind::Call && a.op == "trsm_ur" && a.tile.to_string() == "A1[2,0]") CHECK(a.arg_tiles.empty());
    CHECK_THAT(print_distributed(mixed), ContainsSubstring("call trsm_ur(l2[0]:4, A[2,0] at l2[0]:0) to A1[2,0]"));
    // The tile must be a declared operand's; a list built in C++ names a tile for each operand or for none.
    CHECK_THAT(refusal(with("A[2,0] at l2[0]:0) to A1[2,0]", "Q[2,0] at l2[0]:0) to A1[2,0]")), ContainsSubstring("tile Q[2,0] is not a declared operand's"));
    DistributedProgram short_list = p;
    for (MeshAction& a : short_list.actions)
        if (a.kind == MeshAction::Kind::Call && a.args.size() > 1) {   // one name short, not none
            a.arg_tiles.pop_back();
            break;
        }
    CHECK_THAT(validate_structure(short_list), ContainsSubstring("a call names a tile for each operand or for none of its list"));
}

TEST_CASE("a permuted feed reads its pivot from its own L3 and names the tile it writes (lu-at-lca step 4)",
          "[program][csp][distributed]") {
    const std::string t = read_file(std::string(kDir) + "lu_2x2_64_cyclic.dcsp");
    const std::string line = "feed A[0,2] from l3[0]:1 to l2[0]:1 permute P[0] from l3[0]:3 as S[0,2] reads 1 via fx0;";
    const DistributedProgram p = parse_distributed(t);
    const std::string once = print_distributed(p);
    CHECK(print_distributed(parse_distributed(once)) == once);
    CHECK_THAT(once, ContainsSubstring(line));
    std::size_t permuted = 0;
    for (const MeshAction& a : p.actions)
        if (a.permute) {
            ++permuted;
            CHECK(a.kind == MeshAction::Kind::Feed);
            CHECK(a.permute->operand == "P");
            CHECK(a.written().to_string() == a.as->to_string());
        }
    CHECK(permuted == 12);   // row k's tiles but the diagonal one, 3 a step over 4 steps: laswp's and trsm_ll's
    const auto with = [&](const std::string& to) {
        std::string s = t;
        const auto at = s.find(line);
        REQUIRE(at != std::string::npos);
        return s.replace(at, line.size(), to);
    };
    CHECK_THAT(refusal(with("feed A[0,2] from l3[0]:1 to l2[0]:1 permute P[0] from l3[0]:3 reads 1 via fx0;")), ContainsSubstring("expected 'as'"));
    CHECK_THAT(refusal(with("feed A[0,2] from l3[0]:1 to l2[0]:1 permute P[0] from l3[1]:3 as S[0,2] reads 1 via fx0;")),
               ContainsSubstring("a permuted feed reads its pivot from its own node's L3, not l3[1]:3"));
    CHECK_THAT(refusal(with("feed A[0,2] from l3[0]:1 to l2[0]:1 permute P[0] from l3[0]:1 as S[0,2] reads 1 via fx0;")),
               ContainsSubstring("a permuted feed reads its tile and its pivot from one slot"));
    CHECK_THAT(refusal(with("feed A[0,2] from l3[0]:1 to l2[0]:1 permute P[0] from l3[0]:3 as Q[0,2] reads 1 via fx0;")),
               ContainsSubstring("tile Q[0,2] is not a declared operand's"));
    // Built in C++: only a feed permutes.
    DistributedProgram drain = p;
    for (MeshAction& a : drain.actions)
        if (a.kind == MeshAction::Kind::Drain) {
            a.permute = TileCoord{"P", 0, 0};
            a.permute_from = SlotRef{SlotRef::Pool::L3, a.from->node, 3};
            a.as = TileCoord{"S", 0, 2};
            break;
        }
    CHECK_THAT(validate_structure(drain), ContainsSubstring("only a feed permutes"));
}

// ---- csp 2's compact bodies (#758; docs/plans/parametric-domain-flow-program.md §3.8, A1) ----------------

namespace {

// One output tile, its K split four ways, on a 1x1 mesh: written with loops, and written out flat.
const char* kKsplitHead = R"(csp 2
program ksplit4 machine mesh(1x1) {
  tensor A[16,64] int8 tile 16x16 in;
  tensor B[64,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
)";
const char* kKsplitTail = R"(
  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc; }
  process bm.N[0] { push C[0,0] from l3[0]:2 to dma[0, 0] via st; }
}
)";

std::string ksplit_compact() {
    return std::string(kKsplitHead) + R"(
  process dma[0, 0] {
    for k in 0..4 {
      load A[0,k] to l3[0]:0 reads 1 via ld;
      load B[k,0] to l3[0]:1 reads 1 via ld;
    }
    store C[0,0] via st;
  }
  process bm.a[0] { for k in 0..4 { feed A[0,k] from l3[0]:0 to l2[0]:0 reads 1 via fa; } }
  process bm.b[0] { for k in 0..4 { feed B[k,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; } }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges 3 reads 1 via cc;
    for k in 1..4 { call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2; }
  }
)" + kKsplitTail;
}

std::string ksplit_flat() {
    std::string s = std::string(kKsplitHead) + "\n  process dma[0, 0] {\n";
    for (int k = 0; k < 4; ++k)
        s += "    load A[0," + std::to_string(k) + "] to l3[0]:0 reads 1 via ld;\n    load B[" + std::to_string(k) +
             ",0] to l3[0]:1 reads 1 via ld;\n";
    s += "    store C[0,0] via st;\n  }\n  process bm.a[0] {\n";
    for (int k = 0; k < 4; ++k) s += "    feed A[0," + std::to_string(k) + "] from l3[0]:0 to l2[0]:0 reads 1 via fa;\n";
    s += "  }\n  process bm.b[0] {\n";
    for (int k = 0; k < 4; ++k) s += "    feed B[" + std::to_string(k) + ",0] from l3[0]:1 to l2[0]:1 reads 1 via fb;\n";
    s += "  }\n  process cf[0] {\n    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges 3 reads 1 via cc;\n";
    for (int k = 1; k < 4; ++k) s += "    call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;\n";
    s += "  }\n";
    return s + kKsplitTail;
}

// The program's actions, printed flat (its compact bodies set aside).
std::string flat_text(DistributedProgram p) {
    for (MeshProcess& pr : p.processes) pr.body.clear();
    return print_distributed(p);
}

std::string with_dma_body(const std::string& body) {
    return R"(csp 2
program loops machine mesh(1x1) {
  tensor X[32,32] fp32 tile 16x16 in;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2, 3, 4, 5, 6, 7;
  process dma[0, 0] {
)" + body + "\n  }\n}\n";
}

} // namespace

TEST_CASE("csp 2: a body with loops expands to the actions written out flat", "[program][csp][distributed][csp2]") {
    const DistributedProgram compact = parse_distributed(ksplit_compact());
    const DistributedProgram flat = parse_distributed(ksplit_flat());
    REQUIRE(compact.actions.size() == flat.actions.size());
    CHECK(compact.actions.size() == 23);   // 8 loads and a store, 4 + 4 feeds, 4 calls, a drain, a push
    CHECK(flat_text(compact) == flat_text(flat));
    CHECK(validate_structure(compact).empty());
    // The flat program keeps no body; the compact one keeps its loops.
    for (const MeshProcess& pr : flat.processes) CHECK(pr.body.empty());
    CHECK(compact.processes.at(0).body.size() == 2);   // the dma's loop, then its store
    CHECK(compact.processes.at(0).body.at(0).loop);
}

TEST_CASE("csp 2: the printer writes the loops back, and they read to the same program", "[program][csp][distributed][csp2]") {
    const DistributedProgram p = parse_distributed(ksplit_compact());
    const std::string once = print_distributed(p);
    CHECK_THAT(once, ContainsSubstring("for k in 0..4 {"));
    CHECK_THAT(once, ContainsSubstring("feed A[0, k] from l3[0]:0 to l2[0]:0 reads 1 via fa;"));
    CHECK_THAT(once, ContainsSubstring("for k in 1..4 {"));
    const DistributedProgram q = parse_distributed(once);
    CHECK(print_distributed(q) == once);
    CHECK(flat_text(q) == flat_text(p));
}

TEST_CASE("csp 2: nested loops, expressions in indices and slots, and an empty range", "[program][csp][distributed][csp2]") {
    const DistributedProgram p = parse_distributed(with_dma_body(
        "    for i in 0..2 { for j in 0..2 { load X[i, j] to l3[0]:(2*i + j) reads 0 via ld; } }\n"
        "    for i in 0..2 { load X[1 - i, (i + 1) * 1 - 1] to l3[0]:4 + i * 2 reads 0 via ld; }\n"
        "    for i in 3..3 { load X[9, 9] to l3[0]:7 reads 0 via ld; }"));
    REQUIRE(p.actions.size() == 6);   // 4, then 2, then none: the empty range's body is never executed
    const std::vector<std::pair<Dim, Dim>> tiles{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {1, 0}, {0, 1}};
    const std::vector<std::uint32_t> slots{0, 1, 2, 3, 4, 6};
    for (std::size_t i = 0; i < p.actions.size(); ++i) {
        CAPTURE(i);
        CHECK(p.actions[i].tile.ti == tiles[i].first);
        CHECK(p.actions[i].tile.tj == tiles[i].second);
        CHECK(p.actions[i].to->slot == slots[i]);
    }
    CHECK(print_distributed(parse_distributed(print_distributed(p))) == print_distributed(p));
}

TEST_CASE("csp 2: a call's operand slot may be an expression", "[program][csp][distributed][csp2]") {
    std::string t = ksplit_compact();
    const std::string from = "for k in 1..4 { call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2; }";
    t.replace(t.find(from), from.size(), "for k in 1..4 { call gemm(l2[k - k]:0, l2[0]:(k - k + 1)) acc l2[0]:2; }");
    CHECK(flat_text(parse_distributed(t)) == flat_text(parse_distributed(ksplit_compact())));
}

TEST_CASE("csp 2: loops refuse an unknown variable, a reused one, and a negative value", "[program][csp][distributed][csp2]") {
    CHECK_THAT(refusal(with_dma_body("    load X[i, 0] to l3[0]:0 reads 0 via ld;")),
               ContainsSubstring("'i' (not a loop variable here)"));
    CHECK_THAT(refusal(with_dma_body("    for i in 0..2 { for i in 0..2 { load X[0, 0] to l3[0]:0 reads 0 via ld; } }")),
               ContainsSubstring("loop variable 'i' is already an enclosing loop's"));
    CHECK_THAT(refusal(with_dma_body("    for i in 0..2 { load X[i - 1, 0] to l3[0]:0 reads 0 via ld; }")),
               ContainsSubstring("is -1: out of range"));
    CHECK_THAT(refusal(with_dma_body("    for i in 0..2 { load X[0, 0] to l3[0]:0 reads 0 via ld; ")),
               ContainsSubstring("expected"));
    // A loop variable is local to its loop.
    CHECK_THAT(refusal(with_dma_body("    for i in 0..1 { load X[i, 0] to l3[0]:0 reads 0 via ld; }\n    load X[i, 0] to l3[0]:1 reads 0 via ld;")),
               ContainsSubstring("'i' (not a loop variable here)"));
}

TEST_CASE("csp 2: a product too large is refused before it overflows", "[program][csp][distributed][csp2]") {
    CHECK_THAT(refusal(with_dma_body("    load X[0, 0] to l3[0]:0 reads 4294967296 * 4294967296 via ld;")),
               ContainsSubstring("an expression past"));
    CHECK_THAT(refusal(with_dma_body("    load X[0, 0] to l3[0]:0 reads 2 * 3 via ld;")), Catch::Matchers::Equals(""));
}

TEST_CASE("csp 2: a tile named l2 is a named operand, not a slot", "[program][csp][distributed][csp2]") {
    std::string t = ksplit_compact();
    for (std::size_t at = t.find("A["); at != std::string::npos; at = t.find("A[", at)) t.replace(at, 2, "l2[");
    const std::string from = "call gemm(l2[0]:0, l2[0]:1) to C[0,0]";
    t.replace(t.find(from), from.size(), "call gemm(l2[0,0] at l2[0]:0, l2[0]:1) to C[0,0]");
    const DistributedProgram p = parse_distributed(t);
    const MeshAction* call = nullptr;
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Call) { call = &a; break; }
    REQUIRE(call);
    REQUIRE(call->arg_tile(0));
    CHECK(call->arg_tile(0)->operand == "l2");
    CHECK(call->args.at(0).to_string() == "l2[0]:0");
}

TEST_CASE("csp 2: the loops' expansion has a budget", "[program][csp][distributed][csp2]") {
    // Empty bodies count too: a loop of loops over nothing would otherwise spin.
    CHECK_THAT(refusal(with_dma_body("    for i in 0..4000000000 { for j in 0..1 { } }")),
               ContainsSubstring("iterations: a bound program is expanded in full"));
    CHECK_THAT(refusal(with_dma_body("    for i in 0..100000 { for j in 0..101 { } }")),
               ContainsSubstring("iterations"));
    CHECK(refusal(with_dma_body("    for i in 0..1000 { for j in 0..2 { } }")).empty());
}

TEST_CASE("csp 2: a loop that runs no times still has its body's syntax checked", "[program][csp][distributed][csp2]") {
    // An unterminated action in a zero-trip body is refused, not captured with the braces after it.
    CHECK_THAT(refusal(with_dma_body("    for i in 0..0 { load X[0, 0] to l3[0]:0 reads 0 via ld }")), ContainsSubstring("expected ';'"));
    CHECK_THAT(refusal(with_dma_body("    for i in 0..0 { lode X[0, 0] to l3[0]:0 reads 0 via ld; }")),
               ContainsSubstring("'lode' is not an action"));
    CHECK_THAT(refusal(with_dma_body("    for i in 0..0 { load X[0, 0] to l3[0]:0 reads 0 via nochannel; }")),
               ContainsSubstring("channel 'nochannel' is not declared"));
    // Its values are not evaluated: an index that would be out of range at i = 0 is not refused.
    const DistributedProgram p = parse_distributed(with_dma_body(
        "    for i in 0..0 { load X[i - 1, 0] to l3[0]:0 reads 0 via ld; }\n    load X[0, 0] to l3[0]:0 reads 0 via ld;"));
    CHECK(p.actions.size() == 1);
    CHECK(print_distributed(parse_distributed(print_distributed(p))) == print_distributed(p));
}

TEST_CASE("csp 2: a body whose actions were changed after reading is printed flat", "[program][csp][distributed][csp2]") {
    DistributedProgram p = parse_distributed(ksplit_compact());
    CHECK_THAT(print_distributed(p), ContainsSubstring("for k in 0..4 {"));
    // bm.a's first feed now serves two reads: the loop's text no longer says it, so bm.a prints flat.
    const std::size_t feed = p.processes.at(1).actions.at(0);
    p.actions.at(feed).reads = 2;
    const std::string text = print_distributed(p);
    CHECK_THAT(text, ContainsSubstring("feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;"));
    CHECK_THAT(text, ContainsSubstring("for k in 0..4 {"));   // the other processes keep their loops
    CHECK(parse_distributed(text).actions.at(feed).reads == 2);
}

TEST_CASE("csp 2: a zero-trip push to a DMA engine is not refused for its unevaluated engine", "[program][csp][distributed][csp2]") {
    std::string t = ksplit_compact();
    const std::string from = "process bm.N[0] { push C[0,0] from l3[0]:2 to dma[0, 0] via st; }";
    t.replace(t.find(from), from.size(),
              "process bm.N[0] {\n    for i in 1..1 { push C[0,0] from l3[0]:2 to dma[i - 1, i] via st1; }\n"
              "    push C[0,0] from l3[0]:2 to dma[0, 0] via st;\n  }");
    // A channel to dma[0, 1]: the zero-trip body names it with an engine never evaluated (0 in a dry parse).
    const std::string decl = "  channel st : bm.N[0] -> dma[0, 0] credits 1;\n";
    t.replace(t.find(decl), decl.size(), decl + "  channel st1 : bm.N[0] -> dma[0, 1] credits 1;\n");
    const std::string err = refusal(t);
    INFO(err);
    CHECK(err.empty());   // it reads: the unevaluated engine is not compared
}

TEST_CASE("csp 2: a body whose names were changed after reading is printed flat", "[program][csp][distributed][csp2]") {
    DistributedProgram p = parse_distributed(with_dma_body("    for i in 0..0 { load X[0, 0] to l3[0]:0 reads 0 via ld; }"));
    CHECK_THAT(print_distributed(p), ContainsSubstring("via ld"));
    p.channels.at(0).name = "renamed";   // the zero-trip body's text still says ld
    const std::string text = print_distributed(p);
    CHECK_THAT(text, !ContainsSubstring("via ld"));
    CHECK_NOTHROW(parse_distributed(text));
}

TEST_CASE("csp 2: a gemm's init reads, prints and reads back", "[program][csp][distributed][csp2]") {
    std::string t = ksplit_compact();
    // A tile-shaped init on the call that opens C: read through the same named-operand form as the others.
    const std::string decl = "  tensor C[16,16] int32 tile 16x16 out;\n";
    t.replace(t.find(decl), decl.size(), decl + "  tensor D[16,16] int32 tile 16x16 in;\n");
    const std::string from = "call gemm(l2[0]:0, l2[0]:1) to C[0,0]";
    t.replace(t.find(from), from.size(), "call gemm(l2[0]:0, l2[0]:1) init D[0,0] at l2[0]:3 to C[0,0]");
    const std::string head = "  channel cc : cf[0] -> l2[0] slots 2;\n";
    t.replace(t.find(head), head.size(), head + "  channel fx : bm.x[0] -> l2[0] slots 3;\n");
    const std::string tail = "  process bm.c[0]";
    t.replace(t.find(tail), tail.size(), "  process bm.x[0] { feed D[0,0] from l3[0]:3 to l2[0]:3 reads 1 via fx; }\n" + tail);
    const std::string dma = "    store C[0,0] via st;";
    t.replace(t.find(dma), dma.size(), "    load D[0,0] to l3[0]:3 reads 1 via ld;\n" + dma);
    const std::string ld = "  channel ld : dma[0, 0] -> l3[0] slots 0, 1;";
    t.replace(t.find(ld), ld.size(), "  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 3;");
    const DistributedProgram p = parse_distributed(t);
    const MeshAction* call = nullptr;
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Call && !a.accumulate) call = &a;
    REQUIRE(call);
    CHECK(call->init);
    REQUIRE(call->args.size() == 3);
    CHECK(call->args[2].to_string() == "l2[0]:3");
    const std::string flat = flat_text(p);
    CHECK_THAT(flat, ContainsSubstring("call gemm(l2[0]:0, l2[0]:1) init D[0,0] at l2[0]:3 to C[0,0] at l2[0]:2"));
    CHECK(flat_text(parse_distributed(flat)) == flat);
    // On an accumulating call, refused.
    std::string acc = t;
    const std::string accum = "call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;";
    acc.replace(acc.find(accum), accum.size(), "call gemm(l2[0]:0, l2[0]:1) init l2[0]:3 acc l2[0]:2;");
    CHECK_THAT(refusal(acc), ContainsSubstring("only a gemm that opens its result starts from an init"));
}
