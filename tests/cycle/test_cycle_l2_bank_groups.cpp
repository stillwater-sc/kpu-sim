// ============================================================================
// tests/cycle/test_cycle_l2_bank_groups.cpp
// The L2's bank groups (docs/plans/l2-bank-architecture.md, Design B, decided 2027-01-01; steps 2 and 3): the deck's
// compute_tile.l2.sram, the L2's map from it, the pre-run refusal of a program whose operands share a group, and the
// rungs on the 16-bank deck (kpu_dmm_1x1_l2b.json: 16 two-port banks, groups A, B, C0 and C1 of 4, two slots each).
//   - the map: slot s's row k in bank g·4 + k mod 4, at index p·(rows / 4) + k / 4, every (bank, index) once;
//   - the deck: read, validated, written back the same; the node's L2 has one read and one write port a bank;
//   - the refusal: A and B in one group, whose 4 ports serve 1 read an array clock of the 2 the Streamer needs;
//   - the rungs whose operands are in different groups keep L-B's values, and their clocks are reported.
// The ports themselves (two fills in different groups never meet) are in test_cycle_l2_ports.cpp.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/cycle/system/schedule_rates.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;
using Catch::Matchers::ContainsSubstring;
using pf::DeviceSpecification;

namespace {

std::string source(const std::string& path) {
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/" + path);
    REQUIRE(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

DeviceSpecification deck(const std::string& name) {
    return pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + name).device(0);
}

// The 16-bank deck's JSON, with `edit` applied to its compute_tile.l2 text.
std::string l2b_with(const std::string& from, const std::string& to) {
    std::string s = source("tests/program/deploy/kpu_dmm_1x1_l2b.json");
    const auto at = s.find(from);
    REQUIRE(at != std::string::npos);
    return s.replace(at, from.size(), to);
}

DistributedRun run(const std::string& program, const std::string& deck_name) {
    const dist::DistributedProgram p = dist::lang::parse_distributed(source("tests/program/csp2/" + program));
    return run_distributed(p, deck(deck_name), dist::distributed_inputs(p, 5), DmmOptions{}, 10'000'000'000);
}

// A program's run on a deck: its clocks, every bank's conflicts by who waited, and the conflicts where one stream
// waited for another's access: an access that stalled, and the access its bank's port served in its last stalled
// clock was of another client or slot. A stream's own rows queued at its group's banks (a partial's 16 rows
// requested at once, 4 a clock) are not one.
struct Measured {
    DistributedRun run;
    std::array<std::uint64_t, L2::kWaiters> waited{};
    std::uint64_t stalls = 0;
    std::uint64_t crossed = 0;
};

struct Accesses : L2::Observer {
    std::vector<L2::Access> all;
    void on_access(const L2::Access& a) override { all.push_back(a); }
};

Measured measure(const dist::DistributedProgram& p, const std::string& deck_name) {
    Measured m;
    Accesses seen;
    DistributedHooks hooks;
    hooks.before = [&](DmmMachine& machine) { machine.node(0).l2().observe(&seen); };
    hooks.after = [&](DmmMachine& machine, const DistributedPlan&, const std::vector<std::size_t>&) {
        machine.node(0).l2().observe(nullptr);
        for (const L2::BankStats& b : machine.node(0).l2().banks()) {
            m.stalls += b.stalls;
            for (std::size_t w = 0; w < L2::kWaiters; ++w) m.waited[w] += b.waited[w];
        }
    };
    m.run = run_distributed(p, deck(deck_name), dist::distributed_inputs(p, 5), DmmOptions{}, 10'000'000'000, &hooks);
    std::map<std::tuple<std::uint32_t, bool, Cycle>, const L2::Access*> at;   // (bank, write, served) -> the access
    for (const L2::Access& a : seen.all) at[{a.bank, a.write, a.served}] = &a;   // 1R1W: one of each a bank a clock
    for (const L2::Access& a : seen.all) {
        if (a.stalls == 0) continue;
        const auto o = at.find({a.bank, a.write, a.last_stall});
        if (o != at.end() && (o->second->client != a.client || o->second->slot != a.slot)) ++m.crossed;
    }
    return m;
}

std::string conflicts(const Measured& m) {
    std::ostringstream o;
    o << m.stalls << " (";
    const char* sep = "";
    for (std::size_t w = 0; w < L2::kWaiters; ++w)
        if (m.waited[w]) {
            o << sep << L2::to_string(static_cast<L2::Waiter>(w)) << " " << m.waited[w];
            sep = ", ";
        }
    o << "), " << m.crossed << " of them on another stream's access";
    return o.str();
}

}  // namespace

TEST_CASE("L2 bank groups: each slot's rows in its group's banks, each (bank, index) once", "[cycle][l2][groups]") {
    // The deck's map, two slots a group; and an uneven one, three slots in group 0 and one in group 2, whose banks hold
    // more rows than the L2's rows over its banks.
    for (const std::vector<std::uint32_t>& map :
         {std::vector<std::uint32_t>{0, 0, 1, 1, 2, 2, 3, 3}, std::vector<std::uint32_t>{0, 0, 0, 1, 1, 2, 3, 3}}) {
        Simulator sim;
        Domain& d = sim.add_domain(Domain::from_ghz("l2", 0.25));
        L2::Config c;
        c.slots = 8;
        c.rows_per_slot = 256;
        c.banks = 16;
        c.read_ports = c.write_ports = 1;
        c.group = 4;
        c.slot_groups = map;
        const L2& l2 = sim.add<L2>("l2", d, c, L2Program{});
        std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
        std::vector<std::uint32_t> before(4, 0);   // each group's slots so far: the slot's place among them
        for (std::uint32_t s = 0; s < c.slots; ++s) {
            const std::uint32_t g = map[s], p = before[g]++;
            for (std::uint32_t k = 0; k < c.rows_per_slot; ++k) {
                CAPTURE(s, k);
                CHECK(l2.bank(s, k) == g * 4 + k % 4);
                CHECK(l2.index(s, k) == p * 64 + k / 4);
                CHECK(seen.insert({l2.bank(s, k), l2.index(s, k)}).second);
                CHECK(l2.bank_row(l2.bank(s, k), l2.index(s, k)).size() == c.row_bytes);   // in the bank's storage
            }
        }
        CHECK(seen.size() == std::size_t(c.slots) * c.rows_per_slot);
    }
    std::vector<std::uint32_t> map{0, 0, 1, 1, 2, 2, 3, 3};
    // The free function is the map the drain's replay and the record's checker use.
    CHECK(l2_bank_of(5, 7, 256, 16, false, 4, map) == 2 * 4 + 3);
    CHECK(l2_bank_of(5, 7, 256, 16, false, 0, {}) == (5 * 256 + 7) % 16);
    CHECK(l2_bank_of(5, 7, 256, 16, true, 0, {}) == (5 * 256 + 7 + 5) % 16);
}

TEST_CASE("L2 bank groups: the deck's sram, read, validated and written back", "[cycle][l2][groups][deck]") {
    const pf::DeploymentSpec spec = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1_l2b.json");
    const auto& l2 = spec.device(0).cluster->compute_tile.l2;
    REQUIRE(l2.sram);
    CHECK(l2.banks == 16);
    CHECK(l2.sram->macro == "1r1w");
    CHECK(l2.sram->group == 4);
    CHECK(l2.sram->slot_groups == std::vector<std::uint32_t>{0, 0, 1, 1, 2, 2, 3, 3});
    CHECK(pf::to_json(pf::from_json(pf::to_json(spec))) == pf::to_json(spec));   // written as it was read
    CHECK(pf::to_json(spec).find("\"sram\"") != std::string::npos);
    // A deck without it writes no sram, and its L2 keeps the default ports and the interleave.
    const DeviceSpecification plain = deck("kpu_dmm_1x1.json");
    CHECK_FALSE(plain.cluster->compute_tile.l2.sram);
    CHECK(pf::to_json(pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json"))
              .find("\"sram\"") == std::string::npos);
    const NodeConfig pc = NodeConfig::from(plain, 0);
    CHECK(pc.l2.group == 0);
    CHECK(pc.l2.read_ports == 2);
    CHECK(pc.l2.write_ports == 1);
    // The node's L2 is the deck's: two-port banks in its groups.
    const NodeConfig c = NodeConfig::from(spec.device(0), 0);
    CHECK(c.l2.banks == 16);
    CHECK(c.l2.read_ports == 1);
    CHECK(c.l2.write_ports == 1);
    CHECK(c.l2.group == 4);
    CHECK(c.l2.slot_groups == std::vector<std::uint32_t>{0, 0, 1, 1, 2, 2, 3, 3});
    // The drain's replay takes the same map.
    const ResultDrain rd = result_drain(spec.device(0), 0, DmmOptions{});
    CHECK(rd.group == 4);
    CHECK(rd.slot_groups == c.l2.slot_groups);
}

TEST_CASE("L2 bank groups: a deck whose map the L2 cannot build is refused", "[cycle][l2][groups][deck]") {
    const std::string sg = "\"slot_groups\": [\n            0,\n            0,\n            1,\n            1,\n            2,\n"
                           "            2,\n            3,\n            3\n          ]";
    REQUIRE(source("tests/program/deploy/kpu_dmm_1x1_l2b.json").find(sg) != std::string::npos);
    const auto refused = [](const std::string& text) {
        try {
            (void)pf::from_json(text);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string{};
    };
    CHECK(refused(source("tests/program/deploy/kpu_dmm_1x1_l2b.json")).empty());
    CHECK_THAT(refused(l2b_with("\"1r1w\"", "\"1rw\"")), ContainsSubstring("must be 1r1w"));
    CHECK_THAT(refused(l2b_with("\"group\": 4", "\"group\": 3")), ContainsSubstring("must divide the 16 banks"));
    CHECK_THAT(refused(l2b_with("\"group\": 4", "\"group\": 0")), ContainsSubstring("must divide the 16 banks"));
    CHECK_THAT(refused(l2b_with(sg, "\"slot_groups\": [0, 0, 1, 1, 2, 2, 3]")),
               ContainsSubstring("names 7 slots' groups, of 8"));
    CHECK_THAT(refused(l2b_with(sg, "\"slot_groups\": [0, 0, 1, 1, 2, 2, 3, 4]")),
               ContainsSubstring("puts slot 7 in group 4, of 4"));
    CHECK_THAT(refused(l2b_with(sg, "\"slot_groups\": [0, 0, 1, 1, 2, 2, 3, -1]")),
               ContainsSubstring("slot_groups[7] must be a non-negative integer"));
    CHECK_THAT(refused(l2b_with(sg, "\"slot_groups\": 3")), ContainsSubstring("must be an array"));
    CHECK_THAT(refused(l2b_with("\"macro\": \"1r1w\"", "\"ports\": 2")), ContainsSubstring("ports"));   // an unknown key
    CHECK_THAT(refused(l2b_with("\"rows_per_slot\": 256", "\"rows_per_slot\": 250")),
               ContainsSubstring("must divide a slot's 250 rows"));
}

TEST_CASE("L2 bank groups: the drain's replay writes a result tile into its group's banks", "[cycle][l2][groups]") {
    // Back-to-back 64 x 64 int32 tiles (a tile every 64 clocks) need a result row a clock, 4 L2 rows: 16 banks of one
    // write port take 4 an L2 clock when a slot's rows cycle over all of them, and only 1 when they cycle over its
    // group's 4 (docs/plans/l2-bank-architecture.md §3.5: the result path's own group). The replay takes the group's.
    StreamerProgram cmds;
    for (std::uint32_t n = 0; n < 4; ++n)
        cmds.push_back({{0, {}, 0, 64}, {2, {}, 0, 64}, 64, true, true, StreamerCommand::Result{4 + n % 2, {}, {}}});
    ResultDrain d{64, 64, 16, 16, 1, 256, 0.25};
    CHECK(receiver_drain_refusal(cmds, d).empty());   // the interleave over 16 banks: a result row a clock
    d.group = 4;
    d.slot_groups = {0, 0, 1, 1, 2, 2, 3, 3};
    const std::string why = receiver_drain_refusal(cmds, d);
    CHECK_THAT(why, ContainsSubstring("north FIFO, which holds 64"));
    CHECK_THAT(why, ContainsSubstring("the L2 takes 4 rows an L2 clock, 1 a clock"));
}

TEST_CASE("L2 bank groups: the rates are a group's, an operand in each of two", "[cycle][l2][groups][rates]") {
    const ScheduleRates grouped = schedule_rates(deck("kpu_dmm_1x1_l2b.json"));
    CHECK(grouped.reads_provided == 2.0);    // A's group and B's, 4 banks x 1 read x 0.25 each
    CHECK(grouped.fill_provided == 1.0);     // an operand's group: 4 x 1 write x 0.25, and the mover's row a clock
    CHECK(grouped.writes_provided == 2.0);   // both fills, in their two groups
    CHECK(grouped.bounds.empty());           // not fill-bound: each fill has a group's write ports of its own
    // Groups of 2: an operand's group writes 2 x 1 x 0.25 = 0.5 rows a clock, below the mover's row, and it binds.
    const ScheduleRates pairs = schedule_rates(pf::from_json(l2b_with("\"group\": 4", "\"group\": 2")).device(0));
    CHECK(pairs.fill_provided == 0.5);
    CHECK(pairs.reads_provided == 1.0);
    CHECK_THAT(pairs.fill_limit, ContainsSubstring("2 banks of its group x 1"));
    CHECK_FALSE(pairs.bounds.empty());
    // One group of 4 banks, every slot in it: only its 4 banks serve, not two groups' 8 (CodeRabbit's local review).
    std::string text = l2b_with("\"banks\": 16", "\"banks\": 4");
    const std::string sg = "\"slot_groups\": [\n            0,\n            0,\n            1,\n            1,\n"
                           "            2,\n            2,\n            3,\n            3\n          ]";
    REQUIRE(text.find(sg) != std::string::npos);
    text.replace(text.find(sg), sg.size(), "\"slot_groups\": [0, 0, 0, 0, 0, 0, 0, 0]");
    const ScheduleRates one = schedule_rates(pf::from_json(text).device(0));
    CHECK(one.reads_provided == 1.0);    // 4 banks x 1 read x 0.25
    CHECK(one.writes_provided == 1.0);
    const ScheduleRates plain = schedule_rates(deck("kpu_dmm_1x1.json"));
    CHECK(plain.writes_provided == 1.0);     // the 2R1W default: 4 banks x 1 write x 0.25, shared by both fills
    CHECK_FALSE(plain.bounds.empty());
}

TEST_CASE("L2 bank groups: a program whose A and B share a group is refused before it runs", "[cycle][l2][groups]") {
    // matmul_int8_4 puts A in slot 0 and B in slot 1, both in group A: their rows r meet in one bank every clock.
    // Without the refusal, the machine's Streamer faults mid-run (its B row not back by its read delay).
    const dist::DistributedProgram p = dist::lang::parse_distributed(source("tests/program/csp2/matmul_int8_4.csp"));
    CHECK_THROWS_WITH(run_distributed(p, deck("kpu_dmm_1x1_l2b.json"), dist::distributed_inputs(p, 5)),
                      ContainsSubstring("reads A from L2 slot 0 and B from slot 1, both in bank group 0"));
    CHECK_THAT(receiver_refusal(p, deck("kpu_dmm_1x1_l2b.json")), ContainsSubstring("both in bank group 0"));
    // The 2R1W deck has no groups: the program runs there.
    const DistributedRun plain = run("matmul_int8_4.csp", "kpu_dmm_1x1.json");
    CHECK(plain.ok);
    CHECK(plain.mismatches.empty());
    // Any command whose A and B share a group, whatever the group's ports add up to: A's row r and B's meet in one bank,
    // and the in-order reader waits there (CodeRabbit's local review: at 0.5, 4 banks add up to 2 reads a clock).
    StreamerProgram cmds(1);
    cmds[0].a = {0, {}, 0, 4};
    cmds[0].b = {1, {}, 0, 4};
    cmds[0].k = 4;
    L2::Config c;
    c.slots = 8;
    c.banks = 16;
    c.read_ports = c.write_ports = 1;
    c.group = 4;
    c.slot_groups = {0, 0, 1, 1, 2, 2, 3, 3};
    CHECK_THAT(l2_bank_refusal(cmds, c), ContainsSubstring("both in bank group 0"));
    cmds[0].b.slot = 2;                              // B in group B
    CHECK(l2_bank_refusal(cmds, c).empty());
    cmds[0].b.slot = 8;                              // past the L2's 8 slots: a refusal, not an exception
    CHECK_THAT(l2_bank_refusal(cmds, c), ContainsSubstring("outside the L2's 8 slots"));
    cmds[0].b.slot = 2;
    cmds[0].b.slot = 1;
    cmds[0].pass = StreamerCommand::Pass{};                          // a pass reads no operand rows at the array's rate
    CHECK(l2_bank_refusal(cmds, c).empty());
    c.group = 0;
    c.slot_groups.clear();
    cmds[0].pass.reset();
    CHECK(l2_bank_refusal(cmds, c).empty());   // no groups: nothing to refuse
}

TEST_CASE("L2 bank groups: the rungs with A and B in different groups keep L-B's values", "[cycle][l2][groups][rungs]") {
    // A in slots 0-1 (group A), B in 2-3 (group B), C in 4-7 (groups C0 and C1): Design B's placement. The clocks on
    // the 2R1W default deck are beside them, for the comparison (tests/program/csp2/README.md).
    struct Rung {
        const char* file;
        Cycle l2b, plain;
    };
    for (const Rung& g : {Rung{"matmul_int8_8x8x16_t4.csp", 1065, 1057}, Rung{"matmul_int8_32_t16_l2b2.csp", 591, 667},
                          Rung{"matmul_int8_32x64x32_k64_pe16.csp", 624, 624},
                          Rung{"matmul_int8_32x64x32_t16_pe16_l2acc.csp", 1944, 1896}}) {
        CAPTURE(g.file);
        const DistributedRun b = run(g.file, "kpu_dmm_1x1_l2b.json");
        REQUIRE(b.ok);
        CHECK(b.mismatches.empty());
        const DistributedRun a = run(g.file, "kpu_dmm_1x1.json");
        REQUIRE(a.ok);
        CHECK(a.mismatches.empty());
        std::cout << g.file << ": " << b.kpu_cycles << " clocks on 16 x 1R1W in groups, " << a.kpu_cycles
                  << " on 4 x 2R1W\n";
        CHECK(b.kpu_cycles == g.l2b);
        CHECK(a.kpu_cycles == g.plain);
    }
}

TEST_CASE("L2 bank groups: the generator places A, B and the results in their groups", "[cycle][l2][groups][gen]") {
    // Plan step 4 (§3.2): on the grouped deck, A's slots are group A's (0-1), B's group B's (2-3), and the
    // accumulators alternate C0 (4-5) and C1 (6-7), so consecutive chains' C tiles are in different groups.
    namespace gen = dist::gen;
    struct Case {
        const char* name;
        gen::DistributedGemm g;
        Cycle clocks, plain;                  // in groups; on the 2R1W deck, written for it
        std::uint64_t writeback, partial;     // the conflicts in groups, by who waited (all of them)
    };
    const auto gemm = [](std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t tile, std::uint32_t tile_k, int bufs) {
        gen::DistributedGemm g;
        g.m = m;
        g.n = n;
        g.k = k;
        g.tile = tile;
        g.tile_k = tile_k;
        g.l2_buffers = bufs;
        return g;
    };
    for (const Case& c : {Case{"4 t4", gemm(4, 4, 4, 4, 0, 1), 144, 148, 0, 0}, Case{"32 t16 l2b1", gemm(32, 32, 32, 16, 0, 1), 824, 867, 4, 12},
                          Case{"32 t16 l2b2", gemm(32, 32, 32, 16, 0, 2), 591, 667, 4, 0},
                          Case{"k64", gemm(32, 32, 64, 16, 64, 1), 624, 624, 4, 0}, Case{"l2acc", gemm(32, 32, 64, 16, 0, 1), 1911, 1896, 4, 36}}) {
        CAPTURE(c.name);
        const dist::DistributedProgram p = gen::generate_distributed_gemm(c.g, deck("kpu_dmm_1x1_l2b.json"));
        CHECK(receiver_refusal(p, deck("kpu_dmm_1x1_l2b.json")).empty());
        const Measured b = measure(p, "kpu_dmm_1x1_l2b.json");
        REQUIRE(b.run.ok);
        CHECK(b.run.mismatches.empty());
        std::cout << c.name << ": " << b.run.kpu_cycles << " clocks in groups, bank conflicts " << conflicts(b) << "\n";
        CHECK(b.run.kpu_cycles == c.clocks);
        CHECK(b.waited[static_cast<std::size_t>(L2::Waiter::StreamerRead)] == 0);
        CHECK(b.waited[static_cast<std::size_t>(L2::Waiter::MoverWrite)] == 0);
        CHECK(b.crossed == 0);   // no stream waits for another's access: each is in a group of its own
        CHECK(b.waited[static_cast<std::size_t>(L2::Waiter::WritebackRead)] == c.writeback);
        CHECK(b.waited[static_cast<std::size_t>(L2::Waiter::PartialRead)] == c.partial);
        CHECK(b.stalls == c.writeback + c.partial);   // no other client waited
        const DistributedRun a = measure(gen::generate_distributed_gemm(c.g, deck("kpu_dmm_1x1.json")), "kpu_dmm_1x1.json").run;
        REQUIRE(a.ok);
        CHECK(a.mismatches.empty());
        CHECK(a.kpu_cycles == c.plain);
        // Each L2 channel's slots in its operand's group; the accumulators alternating C0 and C1.
        const DeviceSpecification l2b = deck("kpu_dmm_1x1_l2b.json");
        const std::vector<std::uint32_t>& groups = l2b.cluster->compute_tile.l2.sram->slot_groups;
        for (const dist::MeshChannel& ch : p.channels) {
            if (ch.to != dist::MeshChannel::To::L2) continue;
            CAPTURE(ch.name);
            for (std::size_t q = 0; q < ch.slots.size(); ++q) {
                const std::uint32_t in = groups.at(ch.slots[q]);
                if (ch.name == "fa0") CHECK(in == 0);
                if (ch.name == "fb0") CHECK(in == 1);
                if (ch.name == "cc0") CHECK(in == 2 + q % 2);   // C0, C1, C0, ...
            }
        }
    }
    // The contrast: rung 2's l2acc file, C in slots 4-7 in order (4 and 5 both in C0), meets itself across chains.
    const Measured old = measure(dist::lang::parse_distributed(source("tests/program/csp2/matmul_int8_32x64x32_t16_pe16_l2acc.csp")),
                                 "kpu_dmm_1x1_l2b.json");
    REQUIRE(old.run.ok);
    std::cout << "l2acc, C in slots 4-7 in order: " << old.run.kpu_cycles << " clocks, bank conflicts " << conflicts(old) << "\n";
    CHECK(old.crossed == 12);
    CHECK(old.stalls == 61);
    CHECK(old.run.kpu_cycles == 1944);
}

TEST_CASE("L2 bank groups: the generator refuses what the deck's groups cannot hold", "[cycle][l2][groups][gen]") {
    namespace gen = dist::gen;
    gen::DistributedGemm g;
    g.m = 32;
    g.n = 32;
    g.k = 48;
    g.tile = 16;
    // A staged panel of 3 k tiles needs 3 of A's slots. The 8 slots hold it in all (3 + 1 + 1), group A's 2 do not.
    g.stage_a = true;
    CHECK_NOTHROW(gen::generate_distributed_gemm(g, deck("kpu_dmm_1x1.json")));
    CHECK_THROWS_WITH(gen::generate_distributed_gemm(g, deck("kpu_dmm_1x1_l2b.json")),
                      ContainsSubstring("needs 3 of A's group's L2 slots, 1 of B's and 1 of the result groups' for even a 1x1 "
                                        "sub-block, and it has 2, 2 and 4"));
    // The sub-block the generator picks fits each role's groups: 2 x 2 C tiles need 4 result slots, C0's and C1's.
    g.stage_a = false;
    g.k = 32;
    const dist::DistributedProgram p = gen::generate_distributed_gemm(g, deck("kpu_dmm_1x1_l2b.json"));
    for (const dist::MeshChannel& ch : p.channels)
        if (ch.name == "cc0") CHECK(ch.slots == std::vector<std::uint32_t>{4, 6, 5, 7});
    // Fewer than three groups: A, B and the results cannot each have one.
    DeviceSpecification two = deck("kpu_dmm_1x1_l2b.json");
    two.cluster->compute_tile.l2.sram->slot_groups = {0, 0, 0, 0, 1, 1, 1, 1};
    CHECK_THROWS_WITH(gen::generate_distributed_gemm(g, two), ContainsSubstring("in 2 bank groups: A, B and the results"));
}

TEST_CASE("L2 bank groups: rungs 1 and 2, each written for its deck, on both", "[cycle][l2][groups][rungs]") {
    // The plan's step 6 (tests/program/csp2/README.md): the rung files written for the 2R1W deck (_pe16) and for the
    // grouped one (_l2b). On the grouped deck no Streamer read and no fill waits for a bank, and no stream waits for
    // another's access.
    struct Rung {
        const char* plain;   // written for the 2R1W banks
        const char* l2b;     // written for the groups
        Cycle plain_clocks, l2b_clocks;
    };
    for (const Rung& g : {Rung{"matmul_int8_32x16x32_t16_pe16.csp", "matmul_int8_32x16x32_t16_l2b.csp", 491, 462},
                          Rung{"matmul_int8_32x64x32_k64_pe16.csp", "matmul_int8_32x64x32_k64_l2b.csp", 624, 624},
                          Rung{"matmul_int8_32x64x32_t16_pe16_l2acc.csp", "matmul_int8_32x64x32_t16_l2acc_l2b.csp", 1896, 1911}}) {
        CAPTURE(g.l2b);
        const Measured b = measure(dist::lang::parse_distributed(source(std::string("tests/program/csp2/") + g.l2b)),
                                   "kpu_dmm_1x1_l2b.json");
        REQUIRE(b.run.ok);
        CHECK(b.run.mismatches.empty());
        CHECK(b.waited[static_cast<std::size_t>(L2::Waiter::StreamerRead)] == 0);
        CHECK(b.waited[static_cast<std::size_t>(L2::Waiter::MoverWrite)] == 0);
        CHECK(b.crossed == 0);
        CHECK(b.run.kpu_cycles == g.l2b_clocks);
        const DistributedRun a = run(g.plain, "kpu_dmm_1x1.json");
        REQUIRE(a.ok);
        CHECK(a.mismatches.empty());
        CHECK(a.kpu_cycles == g.plain_clocks);
        std::cout << g.l2b << ": " << b.run.kpu_cycles << " clocks in groups (bank conflicts " << conflicts(b) << "); "
                  << g.plain << ": " << a.kpu_cycles << " on 4 x 2R1W\n";
    }
}
