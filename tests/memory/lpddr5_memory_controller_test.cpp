// ============================================================================
// tests/memory/lpddr5_memory_controller_test.cpp
// Progressive test suite for LPDDR5 Memory Controller
//
// Tests are organized in levels of increasing complexity:
// Level 1: Single bank operations
// Level 2: Two bank operations
// Level 3: Three bank operations
// Level 4: Four banks (full bank group)
// Level 5: Read sequences
// Level 6: Write sequences
// Level 7: Mixed read/write with turnaround
// Level 8: Multi-bank-group concurrency
// Level 9: Full state space exploration
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <sw/kpu/models/temporal/memory/controllers/lpddr5_controller.hpp>
#include <sw/trace/resource_tracker.hpp>
#include <sw/trace/trace_exporter.hpp>
#include <filesystem>
#include <vector>
#include <random>
#include <iostream>
#include <iomanip>
#include <fstream>

using namespace sw::kpu::lpddr5;

// ============================================================================
// Test Fixture Helpers
// ============================================================================

struct TestContext {
    LPDDR5MemoryController::Config config;
    std::unique_ptr<LPDDR5MemoryController> mc;

    TestContext(uint8_t num_channels = 1, BurstLength bl = BurstLength::BL16) {
        config.num_channels = num_channels;
        config.burst_length = bl;
        config.queue_depth = 64;
        mc = std::make_unique<LPDDR5MemoryController>(config);
    }

    // Run until completion or timeout
    bool run_until_complete(uint64_t max_cycles = 10000) {
        uint64_t start = mc->current_cycle();
        while (mc->has_pending() && (mc->current_cycle() - start) < max_cycles) {
            mc->tick();
            if (mc->has_violations()) {
                return false;
            }
        }
        return !mc->has_pending();
    }

    // Run a specific number of cycles
    void run_cycles(uint64_t cycles) {
        for (uint64_t i = 0; i < cycles; ++i) {
            mc->tick();
        }
    }

    // Generate address for specific bank/row
    uint64_t make_address(uint8_t bank, uint32_t row, uint32_t col = 0) {
        // Address format: [row | bank | col | byte_offset]
        uint64_t addr = 0;
        addr |= static_cast<uint64_t>(row) << (6 + 10 + 4);  // row at top
        addr |= static_cast<uint64_t>(bank) << (6 + 10);      // bank
        addr |= static_cast<uint64_t>(col) << 6;              // column
        return addr;
    }

    // Generate address for dual channel
    uint64_t make_address_dc(uint8_t channel, uint8_t bank, uint32_t row) {
        // [row | bank | col | channel | byte_offset]
        uint64_t addr = 0;
        addr |= static_cast<uint64_t>(row) << (6 + 1 + 10 + 4);
        addr |= static_cast<uint64_t>(bank) << (6 + 1 + 10);
        addr |= static_cast<uint64_t>(channel) << 6;
        return addr;
    }

    // Check for violations and print them
    void check_violations() {
        if (mc->has_violations()) {
            std::cerr << "\n=== INVARIANT VIOLATIONS DETECTED ===" << std::endl;
            for (const auto& v : mc->violations()) {
                std::cerr << "  Cycle " << v.cycle
                          << ": [" << v.invariant_id << "] "
                          << v.message
                          << " (channel=" << (int)v.channel
                          << ", bank=" << (int)v.bank << ")"
                          << std::endl;
            }
            std::cerr << "======================================\n" << std::endl;
        }
        REQUIRE_FALSE(mc->has_violations());
    }

    // Print statistics
    void print_stats() {
        const auto& s = mc->stats();
        std::cout << "\n=== Memory Controller Statistics ===" << std::endl;
        std::cout << "  Reads:          " << s.reads << std::endl;
        std::cout << "  Writes:         " << s.writes << std::endl;
        std::cout << "  Page hits:      " << s.page_hits << std::endl;
        std::cout << "  Page empty:     " << s.page_empty << std::endl;
        std::cout << "  Page conflicts: " << s.page_conflicts << std::endl;
        std::cout << "  Refreshes:      " << s.refreshes << std::endl;
        std::cout << "  Avg latency:    " << std::fixed << std::setprecision(2)
                  << s.avg_latency() << " cycles" << std::endl;
        std::cout << "  Stall cycles:   " << s.stall_cycles << std::endl;
        std::cout << "  R->W turnarounds: " << s.read_to_write_turnarounds << std::endl;
        std::cout << "  W->R turnarounds: " << s.write_to_read_turnarounds << std::endl;
        std::cout << "  Total cycles:   " << mc->current_cycle() << std::endl;
        std::cout << "====================================\n" << std::endl;
    }
};

// ============================================================================
// Level 1: Single Bank Operations
// ============================================================================

TEST_CASE("Level1: Single bank operations", "[lpddr5][level1]") {
    TestContext ctx;

    SECTION("Single read") {
        uint64_t addr = ctx.make_address(0, 100, 0);
        auto id = ctx.mc->submit_read(addr, 64);
        REQUIRE(id.has_value());

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 1);
        CHECK(s.page_empty == 1);  // First access is always page empty
    }

    SECTION("Single write") {
        uint64_t addr = ctx.make_address(0, 100, 0);
        std::vector<uint8_t> data(64, 0xAB);
        auto id = ctx.mc->submit_write(addr, data.data(), 64);
        REQUIRE(id.has_value());

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.writes == 1);
        CHECK(s.page_empty == 1);
    }

    SECTION("Page hit - same row") {
        uint64_t addr1 = ctx.make_address(0, 100, 0);
        uint64_t addr2 = ctx.make_address(0, 100, 64);  // Same row, different column

        ctx.mc->submit_read(addr1, 64);
        REQUIRE(ctx.run_until_complete());

        ctx.mc->submit_read(addr2, 64);
        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 2);
        CHECK(s.page_empty == 1);
        CHECK(s.page_hits == 1);
    }

    SECTION("Page conflict - different row") {
        uint64_t addr1 = ctx.make_address(0, 100, 0);
        uint64_t addr2 = ctx.make_address(0, 200, 0);  // Different row

        ctx.mc->submit_read(addr1, 64);
        REQUIRE(ctx.run_until_complete());

        ctx.mc->submit_read(addr2, 64);
        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 2);
        CHECK(s.page_empty == 1);
        CHECK(s.page_conflicts == 1);
    }

    SECTION("Multiple page hits") {
        uint64_t base = ctx.make_address(0, 100, 0);

        for (int i = 0; i < 10; ++i) {
            ctx.mc->submit_read(base + i * 64, 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 10);
        CHECK(s.page_empty == 1);
        CHECK(s.page_hits == 9);
    }
}

// ============================================================================
// Level 2: Two Bank Operations
// ============================================================================

TEST_CASE("Level2: Two bank operations", "[lpddr5][level2]") {
    TestContext ctx;

    SECTION("Sequential access to two banks") {
        uint64_t addr0 = ctx.make_address(0, 100, 0);
        uint64_t addr1 = ctx.make_address(1, 100, 0);

        ctx.mc->submit_read(addr0, 64);
        ctx.mc->submit_read(addr1, 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 2);
        CHECK(s.page_empty == 2);
    }

    SECTION("Two banks same group (tRRD_L)") {
        // Banks 0 and 1 are in the same bank group
        uint64_t addr0 = ctx.make_address(0, 100, 0);
        uint64_t addr1 = ctx.make_address(1, 100, 0);

        ctx.mc->submit_read(addr0, 64);
        ctx.mc->submit_read(addr1, 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();  // Should respect tRRD_L
    }

    SECTION("Two banks different groups (tRRD_S)") {
        // Banks 0 and 4 are in different bank groups
        uint64_t addr0 = ctx.make_address(0, 100, 0);
        uint64_t addr4 = ctx.make_address(4, 100, 0);

        ctx.mc->submit_read(addr0, 64);
        ctx.mc->submit_read(addr4, 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();  // Should use shorter tRRD_S
    }

    SECTION("Interleaved accesses") {
        for (int i = 0; i < 5; ++i) {
            ctx.mc->submit_read(ctx.make_address(0, 100, i * 64), 64);
            ctx.mc->submit_read(ctx.make_address(1, 100, i * 64), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 10);
    }
}

// ============================================================================
// Level 3: Three Bank Operations
// ============================================================================

TEST_CASE("Level3: Three bank operations", "[lpddr5][level3]") {
    TestContext ctx;

    SECTION("Three banks sequential") {
        ctx.mc->submit_read(ctx.make_address(0, 100, 0), 64);
        ctx.mc->submit_read(ctx.make_address(1, 100, 0), 64);
        ctx.mc->submit_read(ctx.make_address(2, 100, 0), 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 3);
        CHECK(s.page_empty == 3);
    }

    SECTION("Three banks mixed groups") {
        // Banks 0, 4, 8 are in different bank groups
        ctx.mc->submit_read(ctx.make_address(0, 100, 0), 64);
        ctx.mc->submit_read(ctx.make_address(4, 100, 0), 64);
        ctx.mc->submit_read(ctx.make_address(8, 100, 0), 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
    }
}

// ============================================================================
// Level 4: Four Bank Operations (Full Bank Group)
// ============================================================================

TEST_CASE("Level4: Four bank operations", "[lpddr5][level4]") {
    TestContext ctx;

    SECTION("Full bank group") {
        // Banks 0, 1, 2, 3 are all in bank group 0
        for (int b = 0; b < 4; ++b) {
            ctx.mc->submit_read(ctx.make_address(static_cast<uint8_t>(b), 100, 0), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 4);
    }

    SECTION("tFAW constraint") {
        // Issue 4 activates, then 5th should wait for tFAW -- measured, not assumed: the first
        // ACT issues at controller cycle 0, which the activate window once read as "empty" and
        // so let a fifth ACT through 24 cycles later against a tFAW of 32.
        std::vector<uint64_t> acts;
        ctx.mc->set_command_observer([&](const LPDDR5MemoryController::CommandRecord& r) {
            if (r.kind == LPDDR5MemoryController::CommandRecord::Kind::Activate && r.channel == 0)
                acts.push_back(r.issue);
        });
        for (int b = 0; b < 5; ++b) {
            ctx.mc->submit_read(ctx.make_address(static_cast<uint8_t>(b), 100, 0), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 5);
        REQUIRE(acts.size() == 5);
        CAPTURE(acts);
        CHECK(acts[4] - acts[0] >= ctx.mc->lpddr5_config().timing.tFAW);
    }

    SECTION("All bank groups") {
        // One bank from each group
        ctx.mc->submit_read(ctx.make_address(0, 100, 0), 64);   // BG0
        ctx.mc->submit_read(ctx.make_address(4, 100, 0), 64);   // BG1
        ctx.mc->submit_read(ctx.make_address(8, 100, 0), 64);   // BG2
        ctx.mc->submit_read(ctx.make_address(12, 100, 0), 64);  // BG3

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
    }
}

// ============================================================================
// Level 5: Read Sequences
// ============================================================================

TEST_CASE("Level5: Read sequences", "[lpddr5][level5]") {
    TestContext ctx;

    SECTION("Read burst to same row") {
        for (int i = 0; i < 16; ++i) {
            ctx.mc->submit_read(ctx.make_address(0, 100, i * 64), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 16);
        CHECK(s.page_empty == 1);
        CHECK(s.page_hits == 15);
    }

    SECTION("Read strided - different rows") {
        for (int i = 0; i < 8; ++i) {
            ctx.mc->submit_read(ctx.make_address(0, i * 10, 0), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 8);
        CHECK(s.page_empty == 1);
        CHECK(s.page_conflicts == 7);
    }

    SECTION("Read multi-bank burst") {
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < 4; ++i) {
                ctx.mc->submit_read(ctx.make_address(static_cast<uint8_t>(b), 100, i * 64), 64);
            }
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 16);
    }
}

// ============================================================================
// Level 6: Write Sequences
// ============================================================================

TEST_CASE("Level6: Write sequences", "[lpddr5][level6]") {
    TestContext ctx;
    std::vector<uint8_t> data(64, 0xCD);

    SECTION("Write burst to same row") {
        for (int i = 0; i < 16; ++i) {
            ctx.mc->submit_write(ctx.make_address(0, 100, i * 64), data.data(), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.writes == 16);
        CHECK(s.page_empty == 1);
        CHECK(s.page_hits == 15);
    }

    SECTION("Write strided - different rows") {
        for (int i = 0; i < 8; ++i) {
            ctx.mc->submit_write(ctx.make_address(0, i * 10, 0), data.data(), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.writes == 8);
    }
}

// ============================================================================
// Level 7: Mixed Read/Write with Turnaround
// ============================================================================

TEST_CASE("Level7: Mixed read/write with turnaround", "[lpddr5][level7]") {
    TestContext ctx;
    std::vector<uint8_t> data(64, 0x12);

    SECTION("Read then write (tRTW)") {
        ctx.mc->submit_read(ctx.make_address(0, 100, 0), 64);
        ctx.mc->submit_write(ctx.make_address(0, 100, 64), data.data(), 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 1);
        CHECK(s.writes == 1);
        CHECK(s.read_to_write_turnarounds == 1);
    }

    SECTION("Write then read (tWTR)") {
        ctx.mc->submit_write(ctx.make_address(0, 100, 0), data.data(), 64);
        ctx.mc->submit_read(ctx.make_address(0, 100, 64), 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 1);
        CHECK(s.writes == 1);
        CHECK(s.write_to_read_turnarounds == 1);
    }

    SECTION("Alternating read/write") {
        for (int i = 0; i < 8; ++i) {
            if (i % 2 == 0) {
                ctx.mc->submit_read(ctx.make_address(0, 100, i * 64), 64);
            } else {
                ctx.mc->submit_write(ctx.make_address(0, 100, i * 64), data.data(), 64);
            }
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 4);
        CHECK(s.writes == 4);
        CHECK(s.read_to_write_turnarounds + s.write_to_read_turnarounds > 0);
    }

    SECTION("Mixed across banks") {
        // Reads to bank 0, writes to bank 1
        for (int i = 0; i < 4; ++i) {
            ctx.mc->submit_read(ctx.make_address(0, 100, i * 64), 64);
            ctx.mc->submit_write(ctx.make_address(1, 100, i * 64), data.data(), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 4);
        CHECK(s.writes == 4);
    }
}

// ============================================================================
// Level 8: Multi-Bank-Group Concurrency
// ============================================================================

TEST_CASE("Level8: Multi-bank-group concurrency", "[lpddr5][level8]") {
    TestContext ctx;

    SECTION("All bank groups concurrent") {
        for (int bg = 0; bg < 4; ++bg) {
            uint8_t bank = static_cast<uint8_t>(bg * 4);  // First bank of each group
            ctx.mc->submit_read(ctx.make_address(bank, 100, 0), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
    }

    SECTION("High concurrency - all 16 banks") {
        for (int b = 0; b < 16; ++b) {
            ctx.mc->submit_read(ctx.make_address(static_cast<uint8_t>(b), 100, 0), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 16);
        CHECK(s.page_empty == 16);
    }

    SECTION("Sustained throughput") {
        for (int round = 0; round < 4; ++round) {
            for (int b = 0; b < 16; ++b) {
                ctx.mc->submit_read(ctx.make_address(static_cast<uint8_t>(b), 100 + round, 0), 64);
            }
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 64);

        INFO("Avg latency: " << s.avg_latency() << " cycles");
        INFO("Total cycles: " << ctx.mc->current_cycle());
    }
}

// ============================================================================
// Level 9: Full State Space Exploration
// ============================================================================

TEST_CASE("Level9: State space exploration", "[lpddr5][level9]") {
    TestContext ctx;

    SECTION("Random access pattern") {
        std::mt19937 rng(42);  // Fixed seed for reproducibility
        std::uniform_int_distribution<unsigned int> bank_dist(0, 15);
        std::uniform_int_distribution<uint32_t> row_dist(0, 1000);
        std::uniform_int_distribution<int> type_dist(0, 1);

        std::vector<uint8_t> data(64, 0x99);

        for (int i = 0; i < 100; ++i) {
            uint8_t bank = static_cast<uint8_t>(bank_dist(rng));
            uint32_t row = row_dist(rng);
            uint64_t addr = ctx.make_address(bank, row, 0);

            if (type_dist(rng) == 0) {
                ctx.mc->submit_read(addr, 64);
            } else {
                ctx.mc->submit_write(addr, data.data(), 64);
            }
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
        ctx.print_stats();
    }

    SECTION("Stress test - 500 random requests") {
        std::mt19937 rng(123);
        std::uniform_int_distribution<unsigned int> bank_dist(0, 15);
        std::uniform_int_distribution<uint32_t> row_dist(0, 100);  // Limited for conflicts
        std::uniform_int_distribution<int> type_dist(0, 1);

        std::vector<uint8_t> data(64, 0xAA);

        for (int i = 0; i < 500; ++i) {
            uint8_t bank = static_cast<uint8_t>(bank_dist(rng));
            uint32_t row = row_dist(rng);
            uint64_t addr = ctx.make_address(bank, row, 0);

            if (type_dist(rng) == 0) {
                ctx.mc->submit_read(addr, 64);
            } else {
                ctx.mc->submit_write(addr, data.data(), 64);
            }
        }

        REQUIRE(ctx.run_until_complete(50000));
        ctx.check_violations();
        ctx.print_stats();
    }

    SECTION("Worst case page conflicts") {
        // Every access is to a different row - maximum conflicts
        for (int i = 0; i < 32; ++i) {
            ctx.mc->submit_read(ctx.make_address(0, i, 0), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.page_conflicts == 31);  // All but first are conflicts
        ctx.print_stats();
    }

    SECTION("Bank group timing stress") {
        // Rapid activates within same bank group
        for (int round = 0; round < 10; ++round) {
            for (int b = 0; b < 4; ++b) {  // All in BG0
                ctx.mc->submit_read(ctx.make_address(static_cast<uint8_t>(b), round * 10, 0), 64);
            }
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
        ctx.print_stats();
    }

    SECTION("Turnaround stress") {
        std::vector<uint8_t> data(64, 0xBB);

        // Rapid read-write-read-write pattern
        for (int i = 0; i < 50; ++i) {
            uint8_t bank = i % 16;
            if (i % 2 == 0) {
                ctx.mc->submit_read(ctx.make_address(bank, 100, 0), 64);
            } else {
                ctx.mc->submit_write(ctx.make_address(bank, 100, 0), data.data(), 64);
            }
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
        ctx.print_stats();
    }
}

// ============================================================================
// Dual Channel Tests
// ============================================================================

TEST_CASE("Dual channel operations", "[lpddr5][dualchannel]") {
    TestContext ctx(2);  // 2 channels

    SECTION("Both channels") {
        ctx.mc->submit_read(ctx.make_address_dc(0, 0, 100), 64);
        ctx.mc->submit_read(ctx.make_address_dc(1, 0, 100), 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 2);
    }

    SECTION("Channel interleaved") {
        for (int i = 0; i < 16; ++i) {
            uint8_t ch = i % 2;
            ctx.mc->submit_read(ctx.make_address_dc(ch, static_cast<uint8_t>(i / 2), 100), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 16);
    }
}

// ============================================================================
// BL32 Tests
// ============================================================================

TEST_CASE("BL32 operations", "[lpddr5][bl32]") {
    TestContext ctx(1, BurstLength::BL32);

    SECTION("Single BL32 read") {
        ctx.mc->submit_read(ctx.make_address(0, 100, 0), 128);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 1);
    }

    SECTION("BL32 burst sequence") {
        for (int i = 0; i < 8; ++i) {
            ctx.mc->submit_read(ctx.make_address(0, 100, i * 128), 128);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        const auto& s = ctx.mc->stats();
        CHECK(s.reads == 8);
    }
}

// ============================================================================
// Tracing and Chrome Trace Export Tests
// ============================================================================

TEST_CASE("Tracing: Resource tracking and Chrome Trace export", "[lpddr5][trace]") {
    TestContext ctx;

    // Create a resource tracker
    sw::trace::ResourceTracker tracker;

    // Enable tracing and set the tracker
    ctx.mc->enable_tracing(true);
    ctx.mc->set_resource_tracker(&tracker);

    SECTION("Basic trace collection") {
        // Submit a few requests to generate trace data
        ctx.mc->submit_read(ctx.make_address(0, 100, 0), 64);
        ctx.mc->submit_read(ctx.make_address(0, 100, 64), 64);  // Page hit
        ctx.mc->submit_read(ctx.make_address(1, 200, 0), 64);   // Different bank

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        // Check that trace entries were collected
        const auto& entries = ctx.mc->trace_entries();
        CHECK(!entries.empty());
        INFO("Collected " << entries.size() << " trace entries");

        // Check that resource tracker has data
        auto tracks = tracker.get_all_tracks();
        CHECK(!tracks.empty());
        INFO("Tracked " << tracks.size() << " resources");

        // Verify we have bank tracks
        bool has_bank_track = false;
        for (const auto& [res_id, track] : tracks) {
            if (res_id.type == sw::trace::ComponentType::LPDDR5_BANK) {
                has_bank_track = true;
                break;
            }
        }
        CHECK(has_bank_track);
    }

    SECTION("Chrome Trace export") {
        // Submit a workload that exercises multiple operations
        std::vector<uint8_t> data(64, 0xAB);

        // Page empty (activate + read)
        ctx.mc->submit_read(ctx.make_address(0, 100, 0), 64);

        // Page hit (just read)
        ctx.mc->submit_read(ctx.make_address(0, 100, 64), 64);

        // Page conflict (precharge + activate + read)
        ctx.mc->submit_read(ctx.make_address(0, 200, 0), 64);

        // Write to same row
        ctx.mc->submit_write(ctx.make_address(0, 200, 64), data.data(), 64);

        // Read from different bank
        ctx.mc->submit_read(ctx.make_address(4, 300, 0), 64);

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        // Finalize the tracker
        tracker.finalize(ctx.mc->current_cycle());

        // Export trace entries to Chrome Trace format
        auto temp_dir = std::filesystem::temp_directory_path();
        const std::string trace_file = (temp_dir / "lpddr5_trace_entries.json").string();
        bool exported = sw::trace::ChromeTraceExporter::export_traces(
            trace_file,
            ctx.mc->trace_entries(),
            3.2  // 3.2 GHz clock
        );
        CHECK(exported);

        // Export resource tracker data
        const std::string resource_file = (temp_dir / "lpddr5_resources.json").string();
        auto tracks = tracker.get_all_tracks();
        bool resource_exported = sw::trace::ResourceTrackerExporter::export_to_chrome_trace(
            resource_file,
            tracks,
            3.2  // 3.2 GHz clock
        );
        CHECK(resource_exported);

        // Verify files exist and have content
        std::ifstream trace_in(trace_file);
        REQUIRE(trace_in.good());
        std::string content((std::istreambuf_iterator<char>(trace_in)),
                            std::istreambuf_iterator<char>());
        CHECK(content.size() > 100);  // Non-trivial content
        INFO("Trace file size: " << content.size() << " bytes");

        std::ifstream resource_in(resource_file);
        REQUIRE(resource_in.good());
        std::string resource_content((std::istreambuf_iterator<char>(resource_in)),
                                      std::istreambuf_iterator<char>());
        CHECK(resource_content.size() > 100);
        INFO("Resource file size: " << resource_content.size() << " bytes");

        // Print summary
        std::cout << "\n=== Chrome Trace Export ===" << std::endl;
        std::cout << "  Trace entries: " << ctx.mc->trace_entries().size() << std::endl;
        std::cout << "  Resources tracked: " << tracks.size() << std::endl;
        std::cout << "  Trace file: " << trace_file << std::endl;
        std::cout << "  Resource file: " << resource_file << std::endl;
        std::cout << "  Open with: chrome://tracing or https://ui.perfetto.dev" << std::endl;
        std::cout << "===========================\n" << std::endl;
    }

    SECTION("Resource utilization statistics") {
        // Submit a workload
        for (int i = 0; i < 20; ++i) {
            ctx.mc->submit_read(ctx.make_address(i % 4, 100 + (i / 4) * 10, 0), 64);
        }

        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();

        // Finalize and get stats
        tracker.finalize(ctx.mc->current_cycle());
        auto stats = tracker.get_aggregate_stats();

        CHECK(stats.total_resources > 0);
        CHECK(stats.total_cycles > 0);

        std::cout << "\n=== Resource Utilization ===" << std::endl;
        std::cout << "  Total resources: " << stats.total_resources << std::endl;
        std::cout << "  Total cycles: " << stats.total_cycles << std::endl;
        std::cout << "  Overall utilization: "
                  << std::fixed << std::setprecision(1)
                  << (stats.overall_utilization * 100) << "%" << std::endl;
        std::cout << "  Max concurrency: " << stats.max_concurrency << std::endl;
        std::cout << "  Avg concurrency: "
                  << std::fixed << std::setprecision(2)
                  << stats.avg_concurrency << std::endl;
        std::cout << "=============================\n" << std::endl;
    }
}

// ============================================================================
// Throughput and scheduling (docs/plans/dram-bank-model.md step 2)
// ============================================================================
// The controller held a channel's data bus from READ issue through tCL + burst, so reads never
// pipelined (a stream ran at burst / (tCL + burst) of peak); it served only the head of its
// queue (FCFS); it never checked the cross-bank-group limits tRRD_S and tCCD_S; and it could
// refresh only an idle bank, so a bank kept open by a stream was never refreshed. Each case
// below failed on that controller.

namespace {
uint64_t run_and_time(TestContext& ctx, uint64_t max_cycles = 200000) {
    const uint64_t start = ctx.mc->current_cycle();
    REQUIRE(ctx.run_until_complete(max_cycles));
    ctx.check_violations();
    return ctx.mc->current_cycle() - start;
}
} // namespace

TEST_CASE("Streaming page hits keep the data bus busy", "[lpddr5][throughput]") {
    TestContext ctx;
    const auto& t = ctx.config.timing;
    const int n = 64;
    for (int i = 0; i < n; ++i) ctx.mc->submit_read(ctx.make_address(0, 100, static_cast<uint32_t>(i)), 32);
    const uint64_t elapsed = run_and_time(ctx);
    // One activate and one CAS latency up front, then the bursts back to back: at least 90% of
    // the data bus. The serialized controller reached burst / (tCL + burst), about 36%.
    const double busy = static_cast<double>(n) * t.tBurst_BL16;
    const double window = static_cast<double>(elapsed) - t.tRCD - t.tCL;
    INFO("elapsed " << elapsed << " cycles for " << n << " bursts");
    CHECK(busy / window >= 0.9);
    CHECK(ctx.mc->lpddr5_stats().page_hits == n - 1);
}

TEST_CASE("Activates to different bank groups overlap", "[lpddr5][throughput]") {
    TestContext ctx;
    const auto& t = ctx.config.timing;
    for (int b : {0, 4, 8, 12}) ctx.mc->submit_read(ctx.make_address(static_cast<uint8_t>(b), 7, 0), 32);
    const uint64_t elapsed = run_and_time(ctx);
    // Four activates tRRD_S apart, then four bursts back to back on the data bus.
    const uint64_t bound = 3 * t.tRRD_S + t.tRCD + t.tCL + 4 * t.tBurst_BL16 + 16;
    INFO("elapsed " << elapsed << ", bound " << bound);
    CHECK(elapsed <= bound);
}

TEST_CASE("FR-FCFS serves a row hit before an older row conflict", "[lpddr5][scheduling]") {
    TestContext ctx;
    ctx.mc->submit_read(ctx.make_address(0, 1, 0), 32);   // opens row 1
    ctx.mc->submit_read(ctx.make_address(0, 2, 0), 32);   // conflicts with row 1
    ctx.mc->submit_read(ctx.make_address(0, 1, 1), 32);   // hits row 1 -- served first
    run_and_time(ctx);
    const auto& s = ctx.mc->lpddr5_stats();
    CHECK(s.page_hits == 1);
    CHECK(s.page_conflicts == 1);
}

TEST_CASE("Activates to different bank groups respect tRRD_S", "[lpddr5][timing]") {
    TestContext base;
    base.mc->submit_read(base.make_address(0, 7, 0), 32);
    base.mc->submit_read(base.make_address(4, 7, 0), 32);
    const uint64_t fast = run_and_time(base);

    TestContext slow;
    slow.config.timing.tRRD_S = 60;
    slow.mc = std::make_unique<LPDDR5MemoryController>(slow.config);
    slow.mc->submit_read(slow.make_address(0, 7, 0), 32);
    slow.mc->submit_read(slow.make_address(4, 7, 0), 32);
    const uint64_t constrained = run_and_time(slow);
    INFO("tRRD_S 4: " << fast << " cycles, tRRD_S 60: " << constrained);
    CHECK(constrained >= 60 + slow.config.timing.tRCD + slow.config.timing.tCL);
}

TEST_CASE("CAS commands to different bank groups respect tCCD_S", "[lpddr5][timing]") {
    TestContext ctx;
    ctx.config.timing.tCCD_S = 60;
    ctx.mc = std::make_unique<LPDDR5MemoryController>(ctx.config);
    ctx.mc->submit_read(ctx.make_address(0, 7, 0), 32);
    ctx.mc->submit_read(ctx.make_address(4, 7, 0), 32);
    const uint64_t elapsed = run_and_time(ctx);
    // The second READ waits tCCD_S after the first, then its CAS latency and burst.
    CHECK(elapsed >= ctx.config.timing.tRCD + 60 + ctx.config.timing.tCL +
                         ctx.config.timing.tBurst_BL16);
}

TEST_CASE("A bank kept open by a stream is still refreshed", "[lpddr5][refresh]") {
    TestContext ctx;
    const auto& t = ctx.config.timing;
    const uint64_t horizon = 20ull * 16 * t.tREFIpb;
    int col = 0;
    while (ctx.mc->current_cycle() < horizon) {
        while (ctx.mc->can_accept()) ctx.mc->submit_read(ctx.make_address(0, 100, static_cast<uint32_t>(col++ % 1024)), 32);
        ctx.mc->tick();
    }
    ctx.check_violations();
    // The refresh deadline (16 x tREFIpb) never passes for the streamed bank.
    CHECK(ctx.mc->cycles_until_deadline(0, 0) > 0);
    CHECK(ctx.mc->lpddr5_stats().refreshes > 0);
}

TEST_CASE("A starved request does not close a row an older request still waits on", "[lpddr5][scheduling]") {
    // An older WRITE to bank 0 row 1 waits on its open row: a stream of READs to another bank group
    // holds every write off (tRTW after each read's data). A younger READ to bank 0 row 2 starves
    // behind it. Closing row 1 for the starved read helps neither: the older write is the oldest
    // request needing bank 0, so it wins the next ACTIVATE and reopens row 1, and the read starves
    // again. The controller did that until the write got through, 15 times in kpu-memsim's T4 run
    // (found by mflow_check.py's M10, #565; #576). A row with an older pending hit is not closed.
    TestContext ctx;
    ctx.mc->set_refresh_mode(sw::kpu::IMemoryController::RefreshMode::DISABLED);   // only the scheduler opens and closes rows
    int row1_activates = 0, bank0_precharges = 0;
    ctx.mc->set_command_observer([&](const LPDDR5MemoryController::CommandRecord& r) {
        using K = LPDDR5MemoryController::CommandRecord::Kind;
        if (r.bank == 0 && r.kind == K::Activate && r.row == 1) ++row1_activates;
        if (r.bank == 0 && r.kind == K::Precharge) ++bank0_precharges;
    });
    const auto& t = ctx.config.timing;
    int col = 0;
    auto stream = [&] {   // keep the read stream to bank 4 full
        while (ctx.mc->can_accept() && ctx.mc->pending_count() < 16)
            ctx.mc->submit_read(ctx.make_address(4, 7, static_cast<uint32_t>(col++ % 1024)), 32);
    };
    stream();
    ctx.run_cycles(t.tRCD + t.tCL);   // the stream's row open and its first reads issued
    ctx.mc->submit_write(ctx.make_address(0, 1, 0), nullptr, 32);   // the older request
    ctx.run_cycles(4);
    ctx.mc->submit_read(ctx.make_address(0, 2, 0), 32);             // the younger one, which starves
    for (uint64_t i = 0; i < 20ull * t.tRC; ++i) {
        stream();
        ctx.mc->tick();
    }
    REQUIRE(ctx.run_until_complete(200000));
    ctx.check_violations();
    INFO(row1_activates << " activates of row 1, " << bank0_precharges << " precharges of bank 0");
    CHECK(row1_activates == 1);    // opened once for the write, never reopened
    CHECK(bank0_precharges == 1);  // closed once, after the write, for the read
}

// ============================================================================
// Write batching (docs/plans/dma-gather-scatter.md §3.6, the user's 2026-11-29): READ mode until
// `write_batch` writes are pending or no read for `read_idle_clocks`; WRITE mode until none is pending.
// ============================================================================

namespace {
struct BatchContext : TestContext {
    BatchContext(bool on, uint32_t batch = 4, uint32_t idle = 0) : TestContext() {
        config.write_batching = on;
        config.write_batch = batch;
        config.read_idle_clocks = idle;
        mc = std::make_unique<LPDDR5MemoryController>(config);
    }
};
}  // namespace

TEST_CASE("Write batching: the bus turns to writes at most once a batch", "[lpddr5][write_batching]") {
    // Every request a hit to an open row, a read and a write every 16 cycles. (FR-FCFS alone serves no
    // write until the reads stop: the read-to-write turnaround, tRTW plus the read's burst, outlasts
    // the 16 cycles to the next read, which is then ready first and restarts it. The next test shows
    // that.) With batching, the writes go in batches of four or more: one read-to-write turnaround a
    // batch.
    BatchContext ctx(true);
    for (uint8_t b = 0; b < 8; ++b) REQUIRE(ctx.mc->submit_read(ctx.make_address(b, 10, 63), 64));
    REQUIRE(ctx.run_until_complete());
    const uint64_t before = ctx.mc->lpddr5_stats().read_to_write_turnarounds;
    std::vector<uint8_t> data(64, 0x5A);
    for (uint32_t i = 0; i < 32; ++i) {
        REQUIRE(ctx.mc->submit_read(ctx.make_address(i % 4, 10, i), 64));
        REQUIRE(ctx.mc->submit_write(ctx.make_address(4 + i % 4, 10, i), data.data(), 64));
        ctx.run_cycles(16);
    }
    REQUIRE(ctx.run_until_complete());
    ctx.check_violations();
    const uint64_t turnarounds = ctx.mc->lpddr5_stats().read_to_write_turnarounds - before;
    CAPTURE(turnarounds);
    CHECK(turnarounds >= 2);                     // the writes did go while reads flowed
    CHECK(turnarounds <= 32 / 4 + 1);            // once a batch at most
    CHECK(ctx.mc->lpddr5_stats().write_mode_by_batch + ctx.mc->lpddr5_stats().write_mode_by_idle == turnarounds);
}

TEST_CASE("Write batching: under steady reads, writes are served in batches, not after every read",
          "[lpddr5][write_batching]") {
    // A read every 4 cycles and a write every 16. FR-FCFS issues a write's ACTIVATE only when no CAS is
    // ready, and a read's always is, so it serves every read before any write; batching serves the
    // writes once four are pending.
    uint64_t first_write[2] = {0, 0}, last_read[2] = {0, 0};
    for (int on = 0; on < 2; ++on) {
        BatchContext ctx(on == 1);
        std::vector<uint8_t> data(64, 0x5A);
        for (uint32_t i = 0; i < 64; ++i) {
            REQUIRE(ctx.mc->submit_read(ctx.make_address(i % 4, 10, i), 64, [&, on] { last_read[on] = ctx.mc->current_cycle(); }));
            if (i % 4 == 0)
                REQUIRE(ctx.mc->submit_write(ctx.make_address(4 + (i / 4) % 4, 10, i / 4), data.data(), 64, [&, on] {
                    if (!first_write[on]) first_write[on] = ctx.mc->current_cycle();
                }));
            ctx.run_cycles(4);
        }
        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
        CHECK(ctx.mc->stats().writes == 16);
    }
    CAPTURE(first_write[0], last_read[0], first_write[1], last_read[1]);
    CHECK(first_write[0] > last_read[0]);   // FR-FCFS: the writes wait out every read
    CHECK(first_write[1] < last_read[1]);   // batching: the first batch goes while reads still flow
}

TEST_CASE("Write batching: writes wait for the batch, or for the reads to go idle", "[lpddr5][write_batching]") {
    std::vector<uint8_t> data(64, 0x11);
    SECTION("three writes wait behind the reads, then go once the reads are idle") {
        BatchContext ctx(true, 4, 15);
        std::vector<std::pair<char, uint64_t>> done;   // in completion order
        for (uint32_t i = 0; i < 3; ++i)
            REQUIRE(ctx.mc->submit_write(ctx.make_address(4 + i, 20, 0), data.data(), 64, [&done, &ctx] {
                done.push_back({'W', ctx.mc->current_cycle()});
            }));
        for (uint32_t i = 0; i < 8; ++i)
            REQUIRE(ctx.mc->submit_read(ctx.make_address(i % 4, 20, i), 64, [&done, &ctx] {
                done.push_back({'R', ctx.mc->current_cycle()});
            }));
        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
        REQUIRE(done.size() == 11);
        for (std::size_t k = 0; k < 8; ++k) CHECK(done[k].first == 'R');
        CHECK(ctx.mc->lpddr5_stats().write_mode_by_idle == 1);
        CHECK(ctx.mc->lpddr5_stats().write_mode_by_batch == 0);
    }
    SECTION("four writes are a batch: WRITE mode at once") {
        BatchContext ctx(true, 4, 15);
        for (uint32_t i = 0; i < 8; ++i) REQUIRE(ctx.mc->submit_read(ctx.make_address(i % 4, 20, i), 64));
        for (uint32_t i = 0; i < 4; ++i) REQUIRE(ctx.mc->submit_write(ctx.make_address(4 + i, 20, 0), data.data(), 64));
        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
        CHECK(ctx.mc->lpddr5_stats().write_mode_by_batch >= 1);
    }
}

TEST_CASE("Write batching: a lone write waits read_idle_clocks", "[lpddr5][write_batching]") {
    std::vector<uint8_t> data(64, 0x22);
    uint64_t at[2] = {0, 0};
    const uint32_t idle[2] = {0, 15};
    for (int k = 0; k < 2; ++k) {
        BatchContext ctx(true, 4, idle[k]);
        ctx.run_cycles(2);   // past cycle 0
        REQUIRE(ctx.mc->submit_write(ctx.make_address(0, 30, 0), data.data(), 64, [&, k] { at[k] = ctx.mc->current_cycle(); }));
        REQUIRE(ctx.run_until_complete());
        ctx.check_violations();
    }
    CAPTURE(at[0], at[1]);
    CHECK(at[1] >= at[0] + 13);   // 15 clocks of no reads, less the 2 already idle at the submit
    CHECK(at[1] <= at[0] + 16);
}

TEST_CASE("Write batching: a read is not held behind a write hit READ mode does not serve", "[lpddr5][write_batching]") {
    // Bank 0's row 1 is open, a write to it is pending, and a read wants row 2. In READ mode the write
    // is not served, so it must not hold row 1 open; with 1 write pending and the read pending, the
    // mode would never switch, and the read would wait for ever.
    BatchContext ctx(true, 4, 15);
    REQUIRE(ctx.mc->submit_read(ctx.make_address(0, 1, 0), 64));
    REQUIRE(ctx.run_until_complete());
    std::vector<uint8_t> data(64, 0x33);
    REQUIRE(ctx.mc->submit_write(ctx.make_address(0, 1, 1), data.data(), 64));
    const uint64_t submitted = ctx.mc->current_cycle();
    uint64_t done = 0;
    REQUIRE(ctx.mc->submit_read(ctx.make_address(0, 2, 0), 64, [&] { done = ctx.mc->current_cycle(); }));
    REQUIRE(ctx.run_until_complete(20000));
    ctx.check_violations();
    // Served at once: a precharge, an activate and the read. Held behind the write, it would wait for
    // the bank's next refresh to close row 1.
    CAPTURE(done - submitted);
    CHECK(done - submitted < 200);
}

TEST_CASE("Write batching: an emptied queue returns to READ mode", "[lpddr5][write_batching]") {
    // CodeRabbit on #678: when a batch's last write emptied the queue, the scheduler returned before
    // leaving WRITE mode, so a read arriving next beside a lone write waited behind it.
    BatchContext ctx(true, 4, 15);
    std::vector<uint8_t> data(64, 0x44);
    for (uint32_t i = 0; i < 4; ++i) REQUIRE(ctx.mc->submit_write(ctx.make_address(4 + i, 40, 0), data.data(), 64));
    REQUIRE(ctx.run_until_complete());   // a batch of four, drained: the queue is empty
    std::vector<char> order;
    REQUIRE(ctx.mc->submit_write(ctx.make_address(5, 40, 1), data.data(), 64, [&] { order.push_back('W'); }));
    REQUIRE(ctx.mc->submit_read(ctx.make_address(0, 40, 0), 64, [&] { order.push_back('R'); }));
    REQUIRE(ctx.run_until_complete());
    ctx.check_violations();
    REQUIRE(order.size() == 2);
    CHECK(order[0] == 'R');   // READ mode: the read first, the lone write after the reads go idle
}

TEST_CASE("Write batching: its settings are bounded", "[lpddr5][write_batching]") {
    LPDDR5MemoryController::Config c;
    c.write_batching = true;
    c.write_batch = 3;
    CHECK_THROWS_WITH(LPDDR5MemoryController(c), Catch::Matchers::ContainsSubstring("a batch of 4 to 8 writes"));
    c.write_batch = 4;
    c.read_idle_clocks = 16;
    CHECK_THROWS_WITH(LPDDR5MemoryController(c), Catch::Matchers::ContainsSubstring("0 to 15 idle read clocks"));
}
