// ============================================================================
// tests/cycle/test_cycle_l2_bank_placement.cpp
// The L2's bank placement measured (#891 step 4; docs/plans/result-path.md §3.4). Every slot starts at bank 0 today,
// so slot s's row k is in bank k mod 4 whatever s is, and two tiles' rows k meet in one bank. The measurement runs
// the tile-pipelining rungs at L-CA with the base bank at 0 and at s mod 4 (L2::Config::bank_skew), the values
// checked against L-B both ways, and reports each bank's conflicts by who waited, the Combiner's write waits and the
// clocks. tests/program/csp2/README.md has the numbers.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <utility>
#include <sstream>
#include <string>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
using sw::kpu::program::platform::DeviceSpecification;

namespace {

struct Measured {
    bool ok = false;
    std::string failure;
    Cycle clocks = 0;
    std::uint64_t write_waits = 0;                       // the Combiner's: rows whole in the FIFOs, the crossing full
    std::array<std::uint64_t, L2::kWaiters> waited{};    // every bank's conflicts, by who waited
    std::vector<std::uint64_t> per_bank;                 // each bank's conflicts
    std::uint64_t stalls = 0;
};

Measured measure(const std::string& file, bool skew) {
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/csp2/" + file);
    REQUIRE(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const dist::DistributedProgram p = dist::lang::parse_distributed(ss.str());
    const DeviceSpecification d =
        sw::kpu::program::platform::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1_pe16.json").device(0);
    DmmOptions o;
    o.l2_bank_skew = skew;
    Measured m;
    DistributedHooks hooks;
    hooks.after = [&](DmmMachine& machine, const DistributedPlan&, const std::vector<std::size_t>&) {
        const L3Node& n = machine.node(0);
        for (const L2::BankStats& b : n.l2().banks()) {
            m.per_bank.push_back(b.stalls);
            m.stalls += b.stalls;
            std::uint64_t sum = 0;
            for (std::size_t w = 0; w < L2::kWaiters; ++w) {
                m.waited[w] += b.waited[w];
                sum += b.waited[w];
            }
            CHECK(sum == b.stalls);   // every conflict is someone's
        }
        if (n.combiner()) m.write_waits = n.combiner()->write_waits();
    };
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 5), o, 10'000'000'000, &hooks);
    m.ok = r.ok && r.mismatches.empty();
    m.failure = r.failure;
    m.clocks = r.kpu_cycles;
    return m;
}

std::string line(const std::string& file, bool skew, const Measured& m) {
    std::ostringstream o;
    o << file << (skew ? "  base s mod 4" : "  base 0      ") << ": " << m.clocks << " clocks, " << m.stalls
      << " bank conflicts [";
    for (std::size_t b = 0; b < m.per_bank.size(); ++b) o << (b ? " " : "") << m.per_bank[b];
    o << "]";
    for (std::size_t w = 0; w < L2::kWaiters; ++w)
        if (m.waited[w]) o << ", " << L2::to_string(static_cast<L2::Waiter>(w)) << " " << m.waited[w];
    o << "; Combiner write waits " << m.write_waits;
    return o.str();
}

}   // namespace

TEST_CASE("L2 bank placement: the rungs at L-CA with the base bank at 0 and at s mod 4", "[cycle][dmm][l2][banks]") {
    // The numbers tests/program/csp2/README.md reports, pinned so the README cannot go stale: per program and base,
    // the KPU clocks, the bank conflicts (L2 clocks), the Combiner's result-row conflicts and its write waits.
    struct Want {
        const char* file;
        bool skew;
        Cycle clocks;
        std::uint64_t stalls, result, write_waits;
    };
    for (const Want& w : {Want{"matmul_int8_32x16x32_t16_pe16.csp", false, 499, 19, 16, 15},
                          Want{"matmul_int8_32x16x32_t16_pe16.csp", true, 496, 19, 15, 10},
                          // 4 tiles a command, a vector a tile into each lane (block-algebra-programs.md step 1a), and
                          // one vector an L2 row (step 1b): a 16 x 64 tile is 64 rows, filled at about 2 clocks a row
                          // through today's L2 (a mover's crossing, 4 banks of one write port for both fills), so the
                          // second command waits for its tiles; the bank plan's groups size the fill
                          Want{"matmul_int8_32x64x32_k64_pe16.csp", false, 931, 54, 0, 0},
                          Want{"matmul_int8_32x64x32_k64_pe16.csp", true, 931, 84, 0, 0},
                          Want{"matmul_int8_32x64x32_t16_pe16_l2acc.csp", false, 1936, 117, 16, 15},
                          Want{"matmul_int8_32x64x32_t16_pe16_l2acc.csp", true, 1927, 119, 15, 10}}) {
        CAPTURE(w.file, w.skew);
        const Measured m = measure(w.file, w.skew);
        std::cout << line(w.file, w.skew, m) << "\n";
        INFO(m.failure);
        CHECK(m.ok);   // a placement moves rows between banks: the values stay L-B's
        CHECK(m.clocks == w.clocks);
        CHECK(m.stalls == w.stalls);
        CHECK(m.waited[static_cast<std::size_t>(L2::Waiter::ResultWrite)] == w.result);
        CHECK(m.write_waits == w.write_waits);
    }
}

TEST_CASE("L2 bank placement: a skewed slot's rows start at bank s mod 4, and stay apart", "[cycle][l2][banks]") {
    // 4 slots of 16 rows over 4 banks: base 0 puts every slot's row k in bank k mod 4; the skew in (k + s) mod 4. Either
    // way no two rows share a bank row.
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("l2", 0.25));
    const L2Program none;
    for (const bool skew : {false, true}) {
        L2 l2("l2", d, L2::Config{4, 16, 4, 16, 4, 2, 1, 1, skew}, none);
        std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
        for (std::uint32_t s = 0; s < 4; ++s)
            for (std::uint32_t k = 0; k < 16; ++k) {
                CHECK(l2.bank(s, k) == (k + (skew ? s : 0)) % 4);
                CHECK(seen.insert({l2.bank(s, k), l2.index(s, k)}).second);
            }
    }
    // A slot of rows not a multiple of the banks would put two slots' rows in one bank row: refused.
    CHECK_THROWS_WITH(L2("l2", d, L2::Config{4, 6, 4, 16, 4, 2, 1, 1, true}, none), Catch::Matchers::ContainsSubstring("a multiple of the"));
}
