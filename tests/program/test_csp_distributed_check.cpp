// ============================================================================
// tests/program/test_csp_distributed_check.cpp
// The distributed checker, D0-D4 (#607; docs/plans/distributed-csp-programs.md §3.3): the samples
// pass on their meshes, and each rule refuses what it exists to refuse, by name.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <fstream>
#include <regex>
#include <sstream>
#include <string>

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
platform::DeviceSpecification device(const char* f) {
    return platform::read_spec_file(std::string("tests/program/deploy/") + f).device(0);
}
std::string with(std::string t, const std::string& from, const std::string& to) {
    const auto at = t.find(from);
    REQUIRE(at != std::string::npos);
    t.replace(at, from.size(), to);
    return t;
}
// The program with every call operand read by its slot alone: `X[i,j] at l2[t]:s` becomes `l2[t]:s` inside a call's
// parentheses (its results keep their names).
std::string bare_calls(const std::string& text) {
    static const std::regex named(R"([A-Za-z_]\w*\[\d+(,\d+)?\] at (l[23]\[))");
    std::string out;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        const auto open = line.find("call "), lp = line.find('('), rp = line.find(')');
        if (open != std::string::npos && lp != std::string::npos && rp != std::string::npos)
            line = line.substr(0, lp) + std::regex_replace(line.substr(lp, rp - lp), named, "$2") + line.substr(rp);
        out += line + "\n";
    }
    return out;
}
// Every violation's text, one per line, prefixed with its rule.
std::string violations(const std::string& text, const char* deploy) {
    std::string out;
    for (const auto& v : check_distributed(parse_distributed(text), device(deploy))) out += v.rule + " " + v.message + "\n";
    return out;
}

} // namespace

TEST_CASE("the samples pass D0-D4 on their meshes", "[program][csp][distributed][check]") {
    CHECK(violations(sample("vector_to_node3.dcsp"), "kpu_dmm_2x2.json").empty());
    CHECK(violations(sample("gemm_one_tile_node1.dcsp"), "kpu_dmm_2x2.json").empty());
    CHECK(violations(sample("gemm_ksplit_node0.dcsp"), "kpu_dmm_1x1.json").empty());
    CHECK(violations(sample("lu_2x2_64_cyclic.dcsp"), "kpu_dmm_2x2.json").empty());
    CHECK(violations(sample("lu_4x4_64.dcsp"), "kpu_dmm_4x4.json").empty());
}

TEST_CASE("D0: the program's mesh is the device's", "[program][csp][distributed][check]") {
    CHECK_THAT(violations(sample("vector_to_node3.dcsp"), "kpu_dmm_4x4.json"),
               ContainsSubstring("D0 the program is written for a 2x2 mesh; device \"dmm4x4\" is 4x4"));
    CHECK_THAT(violations(sample("vector_to_node3.dcsp"), "kpu_t4.json"), ContainsSubstring("is not a dmm_mesh"));
}

TEST_CASE("D1: every process exists, and a mover carries one flow", "[program][csp][distributed][check]") {
    // The 2x2 has two controllers with two engines each: dma[0, 2] is not there.
    const std::string engine = with(with(sample("vector_to_node3.dcsp"), "channel ld0 : dma[0, 0]", "channel ld0 : dma[0, 2]"),
                                    "process dma[0, 0]", "process dma[0, 2]");
    CHECK_THAT(violations(engine, "kpu_dmm_2x2.json"), ContainsSubstring("D1 dma[0, 2] does not exist on device \"dmm2x2\""));
    // One mover on two channels.
    // (built directly: a second channel from bm.S[1], with a push on it)
    DistributedProgram p = parse_distributed(sample("vector_to_node3.dcsp"));
    p.channels.push_back(MeshChannel{"s13b", p.channels[2].from, MeshChannel::To::L3, 3, 0, 0, {1}, 0});
    MeshAction a = p.actions[2];
    a.from = SlotRef{SlotRef::Pool::L3, 1, 0};
    a.to = SlotRef{SlotRef::Pool::L3, 3, 1};
    a.channel = 3;
    a.line = 0;
    p.actions.push_back(a);
    p.processes[2].actions.push_back(p.actions.size() - 1);
    std::string got;
    for (const auto& v : check_distributed(p, device("kpu_dmm_2x2.json"))) got += v.rule + " " + v.message + "\n";
    CHECK_THAT(got, ContainsSubstring("D1 bm.S[1] sends on 2 channels (s13, s13b): one CSP carries one flow"));
}

TEST_CASE("D2: one hop, to the neighbour on the mover's side, or out of an edge port to a DMA engine",
          "[program][csp][distributed][check]") {
    // East from node 0 is node 1; node 3 is two hops away.
    std::string two_hops = sample("vector_to_node3.dcsp");
    two_hops = with(two_hops, "channel e01 : bm.E[0] -> l3[1] slots 0;", "channel e01 : bm.E[0] -> l3[3] slots 5;");
    two_hops = with(two_hops, "push A[0,0] from l3[0]:0 to l3[1]:0 reads 1 via e01;", "push A[0,0] from l3[0]:0 to l3[3]:5 reads 0 via e01;");
    two_hops = with(two_hops, "  channel s13 : bm.S[1] -> l3[3] slots 0;\n", "");
    two_hops = with(two_hops, "  process bm.S[1] {\n    push A[0,0] from l3[1]:0 to l3[3]:0 reads 0 via s13;     // held at node 3 to the end\n  }\n", "");
    CHECK_THAT(violations(two_hops, "kpu_dmm_2x2.json"),
               ContainsSubstring("D2 channel e01 (bm.E[0] -> l3[3]): node 0's E link goes one hop, to l3[1]"));
    // Node 1's north side is an edge port: it carries DMA flows only, not a push into an L3 tile.
    std::string out = sample("gemm_one_tile_node1.dcsp");
    out = with(out, "channel st : bm.N[1] -> dma[0, 0] credits 2;", "channel st : bm.N[1] -> l3[0] slots 7;");
    out = with(out, "push C[0,0] from l3[1]:2 to dma[0, 0] via st;", "push C[0,0] from l3[1]:2 to l3[0]:7 reads 0 via st;");
    out = with(out, "    store C[0,0] via st;\n", "");
    CHECK_THAT(violations(out, "kpu_dmm_2x2.json"),
               ContainsSubstring("node 1's N side is an edge port, onto the periphery, which carries DMA flows only"));
    // An interior node of the 4x4 has no edge port: no DMA engine reaches it directly.
    std::string far = with(sample("vector_to_node3.dcsp"), "machine mesh(2x2)", "machine mesh(4x4)");
    far = with(far, "channel ld0 : dma[0, 0] -> l3[0] slots 0;", "channel ld0 : dma[0, 0] -> l3[5] slots 0;");
    far = with(far, "load A[0,0] to l3[0]:0 reads 1 via ld0;", "load A[0,0] to l3[5]:0 reads 0 via ld0;");
    CHECK_THAT(violations(far, "kpu_dmm_4x4.json"),
               ContainsSubstring("node 5 has no edge port; a DMA engine reaches the mesh only at an edge node"));
}

TEST_CASE("D3: a channel nothing sends on is refused", "[program][csp][distributed][check]") {
    CHECK_THAT(violations(with(sample("vector_to_node3.dcsp"), "  channel s13 : bm.S[1] -> l3[3] slots 0;\n",
                               "  channel s13 : bm.S[1] -> l3[3] slots 0;\n  channel idle : bm.W[1] -> l3[0] slots 4;\n"),
                          "kpu_dmm_2x2.json"),
               ContainsSubstring("D3 channel idle is never used: its 1 credit(s) would be held by a flow that never sends"));
}

TEST_CASE("D4: slots fit, and each slot's reads and merges are the ones its residencies declare",
          "[program][csp][distributed][check]") {
    // A slot beyond the tile's L3: 64 slots over 4 tiles is 16 per tile.
    CHECK_THAT(violations(with(with(sample("vector_to_node3.dcsp"), "channel s13 : bm.S[1] -> l3[3] slots 0;",
                                    "channel s13 : bm.S[1] -> l3[3] slots 16;"),
                               "to l3[3]:0 reads 0", "to l3[3]:16 reads 0"),
                          "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 channel s13: slot 16 of l3[3] is outside its 16 slot(s)"));
    // Declared reads that the program does not make (L-B would end with the credit outstanding).
    CHECK_THAT(violations(with(sample("vector_to_node3.dcsp"), "load A[0,0] to l3[0]:0 reads 1", "load A[0,0] to l3[0]:0 reads 2"),
                          "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 slot l3[0]:0: its residencies declare 2 read(s), and the program makes 1"));
    // A call naming one slot twice makes two reads: a residency declaring one is caught before any run.
    CHECK_THAT(violations(with(sample("gemm_ksplit_node0.dcsp"), "call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;",
                               "call gemm(l2[0]:0, l2[0]:0) acc l2[0]:2;"),
                          "kpu_dmm_1x1.json"),
               ContainsSubstring("D4 slot l2[0]:0: its residencies declare 2 read(s), and the program makes 3"));
    // A result expecting a merge that never comes.
    CHECK_THAT(violations(with(sample("gemm_ksplit_node0.dcsp"), "    call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;\n", ""),
                          "kpu_dmm_1x1.json"),
               ContainsSubstring("D4 slot l2[0]:2: its results expect 1 merge(s), and the program makes 0"));
    // A held residency followed by another write.
    CHECK_THAT(violations(with(sample("gemm_ksplit_node0.dcsp"), "load A[0,0] to l3[0]:0 reads 1", "load A[0,0] to l3[0]:0 reads 0"),
                          "kpu_dmm_1x1.json"),
               ContainsSubstring("a residency held to the end (reads 0) is followed by another write"));
    // A tile read from a slot no write places it in.
    std::string wrong = sample("vector_to_node3.dcsp");
    wrong = with(wrong, "tensor A[16,16] int8 tile 16x16 in;", "tensor A[32,16] int8 tile 16x16 in;");
    wrong = with(wrong, "push A[0,0] from l3[1]:0 to l3[3]:0", "push A[1,0] from l3[1]:0 to l3[3]:0");
    CHECK_THAT(violations(wrong, "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 slot l3[1]:0: A[1,0] is read from it, but no write places A[1,0] there"));
}

// ---- regressions from the review of #634

TEST_CASE("D3: a store receives from its channel, and does not make it used", "[program][csp][distributed][check]") {
    // The push out of the edge port removed: only the DMA engine's store names `st`.
    std::string t = sample("gemm_one_tile_node1.dcsp");
    t = with(t, "  process bm.N[1] {\n    push C[0,0] from l3[1]:2 to dma[0, 0] via st;\n  }\n", "");
    t = with(t, "drain C[0,0] from l2[1]:2 to l3[1]:2 reads 1 via dc;", "drain C[0,0] from l2[1]:2 to l3[1]:2 reads 0 via dc;");
    const std::string v = violations(t, "kpu_dmm_2x2.json");
    CHECK_THAT(v, ContainsSubstring("D3 channel st is never used"));
    // A push without its store, and a store without its push, are unmatched.
    const std::string extra = with(sample("gemm_one_tile_node1.dcsp"), "    store C[0,0] via st;\n", "    store C[0,0] via st;\n    store C[0,0] via st;\n");
    CHECK_THAT(violations(extra, "kpu_dmm_2x2.json"),
               ContainsSubstring("D3 channel st delivers 1 tile(s) to dma[0, 0], which stores 2"));
    CHECK(violations(sample("gemm_one_tile_node1.dcsp"), "kpu_dmm_2x2.json").empty());
}

TEST_CASE("D4: the residencies before a held one must have all their reads", "[program][csp][distributed][check]") {
    // Two loads into one slot: the first declares a read nobody makes, the second is held.
    std::string t = sample("vector_to_node3.dcsp");
    t = with(t, "tensor A[16,16] int8 tile 16x16 in;", "tensor A[32,16] int8 tile 16x16 in;");
    t = with(t, "  channel e01 : bm.E[0] -> l3[1] slots 0;\n", "");
    t = with(t, "  channel s13 : bm.S[1] -> l3[3] slots 0;\n", "");
    t = with(t, "    load A[0,0] to l3[0]:0 reads 1 via ld0;\n", "    load A[0,0] to l3[0]:0 reads 1 via ld0;\n    load A[1,0] to l3[0]:0 reads 0 via ld0;\n");
    t = with(t, "  process bm.E[0] {\n    push A[0,0] from l3[0]:0 to l3[1]:0 reads 1 via e01;\n  }\n\n", "");
    t = with(t, "  process bm.S[1] {\n    push A[0,0] from l3[1]:0 to l3[3]:0 reads 0 via s13;     // held at node 3 to the end\n  }\n", "");
    CHECK_THAT(violations(t, "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 slot l3[0]:0: its residencies before the held one declare 1 read(s), and the program makes 0"));
}

TEST_CASE("D1: a DMA engine carries one flow too", "[program][csp][distributed][check]") {
    // dma[0, 0] loading into two edge nodes through two channels: one CSP, two flows.
    std::string t = sample("vector_to_node3.dcsp");
    t = with(t, "tensor A[16,16] int8 tile 16x16 in;", "tensor A[32,16] int8 tile 16x16 in;");
    t = with(t, "  channel ld0 : dma[0, 0] -> l3[0] slots 0;\n",
             "  channel ld0 : dma[0, 0] -> l3[0] slots 0;\n  channel ld2 : dma[0, 0] -> l3[2] slots 4;\n");
    t = with(t, "    load A[0,0] to l3[0]:0 reads 1 via ld0;\n",
             "    load A[0,0] to l3[0]:0 reads 1 via ld0;\n    load A[1,0] to l3[2]:4 reads 0 via ld2;\n");
    CHECK_THAT(violations(t, "kpu_dmm_2x2.json"),
               ContainsSubstring("D1 dma[0, 0] sends on 2 channels (ld0, ld2): one CSP carries one flow"));
    // One channel owning both slots is one flow.
    std::string one = sample("gemm_one_tile_node1.dcsp");
    CHECK(violations(one, "kpu_dmm_2x2.json").empty());
}

TEST_CASE("D4: the L3 tile's own capacity bounds its slots", "[program][csp][distributed][check]") {
    // The cluster states each tile's slots (#635): with 2, the K-split's drain slot 2 is outside.
    platform::DeviceSpecification d = device("kpu_dmm_1x1.json");
    d.cluster->l3_tile.capacity_tiles = 2;
    platform::derive_mesh_views(d);
    std::string got;
    for (const auto& v : check_distributed(parse_distributed(sample("gemm_ksplit_node0.dcsp")), d)) got += v.rule + " " + v.message + "\n";
    CHECK_THAT(got, ContainsSubstring("D4 channel dc: slot 2 of l3[0] is outside its 2 slot(s)"));
    d.cluster->compute_tile.l2.slots = 2;                  // and the compute tile's L2: slot 2 is the call's
    platform::derive_mesh_views(d);
    got.clear();
    for (const auto& v : check_distributed(parse_distributed(sample("gemm_ksplit_node0.dcsp")), d)) got += v.rule + " " + v.message + "\n";
    CHECK_THAT(got, ContainsSubstring("D4 channel cc: slot 2 of l2[0] is outside its 2 slot(s)"));
}

namespace {
// One slot receives A[0,0] twice. Read by two processes, a read names a tile, so either copy matches it.
const char* kTwiceTwoReaders = R"(dcsp 1
program twice machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 inout;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via in0;
    load A[0,0] to l3[0]:0 reads 1 via in0;
    store A[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 0 via fa;
  }
  process bm.N[0] {
    push A[0,0] from l3[0]:0 to dma[0, 0] via st;
  }
}
)";
// The same, both copies read by one process: each read takes the copy that process's order gives it.
const char* kTwiceOneReader = R"(dcsp 1
program twice machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 inout;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via in0;
    load A[0,0] to l3[0]:0 reads 1 via in0;
    store A[0,0] via st;
    store A[0,0] via st;
  }
  process bm.N[0] {
    push A[0,0] from l3[0]:0 to dma[0, 0] via st;
    push A[0,0] from l3[0]:0 to dma[0, 0] via st;
  }
}
)";
// The compute tile writes A[0,0] into an L2 slot twice and reads the slot by slot alone; the drain reads A[0,0]
// by name. If the drain takes the first copy's second read, the call finds the slot empty, and the compute
// tile, blocked on it, never writes the second copy: whether the program finishes depends on the interleaving.
const char* kOwnCallAndNamedRead = R"(dcsp 1
program own machine mesh(1x1) {
  tensor X[16,16] fp32 tile 16x16 in;
  tensor A[16,16] fp32 tile 16x16 inout;
  tensor B[16,16] fp32 tile 16x16 temp;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel cc : cf[0] -> l2[0] slots 1, 2, 3;
  channel dc : bm.c[0] -> l3[0] slots 1, 2;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    store A[0,0] via st;
    store A[0,0] via st;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 0 via fa;
  }
  process cf[0] {
    call sum(l2[0]:0) to A[0,0] at l2[0]:1 reads 2 via cc;
    call sum(l2[0]:1) to B[0,0] at l2[0]:2 reads 0 via cc;
    call sum(l2[0]:0) to A[0,0] at l2[0]:1 reads 2 via cc;
    call sum(l2[0]:1) to B[0,0] at l2[0]:3 reads 0 via cc;
  }
  process bm.c[0] {
    drain A[0,0] from l2[0]:1 to l3[0]:1 reads 1 via dc;
    drain A[0,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;
  }
  process bm.N[0] {
    push A[0,0] from l3[0]:1 to dma[0, 0] via st;
    push A[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)";
} // namespace

TEST_CASE("D4: a read has one residency to take, or one process reads the slot", "[program][csp][distributed][check]") {
    // A tile received twice into a slot that two processes read: the interleaving picks which copy each takes.
    CHECK_THAT(violations(kTwiceTwoReaders, "kpu_dmm_1x1.json"),
               ContainsSubstring("D4 slot l3[0]:0 receives A[0,0] 2 times, and 2 processes read it (bm.N[0], bm.a[0])"));
    // One reader: deterministic, accepted.
    CHECK(violations(kTwiceOneReader, "kpu_dmm_1x1.json").empty());
    // A call reads a slot by its slot alone, the slot receives more than one residency, and a second process
    // reads it: the call's residency is ambiguous. (One residency, read by a call and drained, is not: P2's.)
    const auto drained = [](const std::string& text) {
        return with(text, "    drain LU[0,0] from l2[0]:2 to l3[0]:2 reads 4 via dc0;\n",
                    "    drain LU[0,0] from l2[0]:2 to l3[0]:2 reads 4 via dc0;\n"
                    "    drain A[0,2] from l2[0]:1 to l3[0]:3 reads 1 via dc0;\n");
    };
    const std::string slot_alone = "l2[0]:1 receives 3 residencies, is read by a call by its slot alone, and by 2 processes";
    CHECK_THAT(violations(drained(bare_calls(sample("lu_2x2_64_cyclic.dcsp"))), "kpu_dmm_2x2.json"), ContainsSubstring(slot_alone));
    // A call that names each operand's tile reads by name, as a feed does: the same mix is not that ambiguity.
    CHECK_THAT(violations(drained(sample("lu_2x2_64_cyclic.dcsp")), "kpu_dmm_2x2.json"), !ContainsSubstring("by its slot alone"));
    // A writer's own call competes with a named read of a repeated tile: the call takes any residency.
    CHECK_THAT(violations(kOwnCallAndNamedRead, "kpu_dmm_1x1.json"),
               ContainsSubstring("D4 slot l2[0]:1 receives A[0,0] 2 times, and 2 processes read it (bm.c[0], cf[0])"));
}

TEST_CASE("D4: a call's second result is a residency, and its reads are counted (lu-at-lca step 3)",
          "[program][csp][distributed][check]") {
    // Slot l2[0]:3 holds getrf's pivot P[0] (read once, by its drain) and other results: a pivot declaring a read
    // more than the program makes is caught, as any residency's would be.
    const std::string t = sample("lu_2x2_64_cyclic.dcsp");
    CHECK(violations(t, "kpu_dmm_2x2.json").empty());
    CHECK_THAT(violations(with(t, "P[0] at l2[0]:3 reads 1 via cc0;", "P[0] at l2[0]:3 reads 2 via cc0;"), "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 slot l2[0]:3: its residencies declare"));
}

TEST_CASE("D4: a call's named operand is a read by name, of a tile written to that slot", "[program][csp][distributed][check]") {
    const std::string t = sample("lu_2x2_64_cyclic.dcsp");
    // Naming a tile the slot never receives is caught, as a feed's would be.
    CHECK_THAT(violations(with(t, "call trsm_ur(LU[0,0] at l2[0]:4, A[2,0] at l2[0]:0)", "call trsm_ur(LU[0,0] at l2[0]:4, A[3,0] at l2[0]:0)"),
                          "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 slot l2[0]:0: A[3,0] is read from it, but no write places A[3,0] there"));
}

TEST_CASE("D4: a permuted feed reads its pivot by name, and writes the tile it names (lu-at-lca step 4)",
          "[program][csp][distributed][check]") {
    const std::string t = sample("lu_2x2_64_cyclic.dcsp");
    REQUIRE(violations(t, "kpu_dmm_2x2.json").empty());
    // The feed names a pivot its slot never receives: a read by name of a tile nothing places there.
    CHECK_THAT(violations(with(t, "permute P[0] from l3[0]:3 as S[0,2]", "permute P[1] from l3[0]:3 as S[0,2]"), "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 slot l3[0]:3: P[1,0] is read from it, but no write places P[1,0] there"));
    // The slot it writes holds the renamed tile: the call that reads S[0,2] there names what the feed wrote.
    CHECK_THAT(violations(with(t, "permute P[0] from l3[0]:3 as S[0,2]", "permute P[0] from l3[0]:3 as S[0,3]"), "kpu_dmm_2x2.json"),
               ContainsSubstring("D4 slot l2[0]:1: S[0,2] is read from it, but no write places S[0,2] there"));
}
