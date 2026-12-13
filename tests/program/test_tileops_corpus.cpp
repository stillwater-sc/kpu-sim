// ============================================================================
// tests/program/test_tileops_corpus.cpp
// The golden corpus (#265 increment 3): checked-in .tileops files that CI LOADS AND
// EXECUTES.
//
// This exists because kernels/bin/*.kpubin rotted -- opcodes renumbered with no
// version bump, and those files now abort with "std::get: wrong index for
// variant". A version policy that is not tested is a version policy that will be
// wrong, so the checked-in files are the evidence that old files still work.
//
// Every file here is a TRACE kpu-sim wrote: `kpu-run --program <case>.csp --emit-tileops ...` ran
// the case's CSP program, and wrote its tile-op trace once every level agreed with it (ADR 0004 §4:
// kpu-sim is the one source of a tile-op trace; kpu-run-csp-programs step 5).
//
// Paths are relative to the project root; the test's WORKING_DIRECTORY is set to
// CMAKE_SOURCE_DIR, following tests/compiler's convention.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/program/driver/execution_level.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/driver/program_spec.hpp>
#include <sw/kpu/program/serialize/tileops_format.hpp>
#include <sw/kpu/program/tile_check.hpp>

#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
using namespace sw::kpu::program::driver;
using namespace sw::kpu::program::serialize;

namespace {

const char* kCorpus = "tests/program/corpus/";

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());                       // a missing corpus file is a failure, not a skip
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return false;
    return true;
}

// The program lives WITH the case, so a new corpus entry cannot be added to one check and
// forgotten by another -- which is exactly what happened once: derivation equivalence covered
// matmul only, so a change to LU would have left its input stale while every other check passed.
struct Case {
    const char* name;
    const char* program;   // the CSP program the trace came from
    const char* input;
    const char* expected;
};

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {"matmul 48^3 t16", "matmul_48x48x48_t16.csp", "matmul_48x48x48_t16.tileops",
         "matmul_48x48x48_t16.result.tileops"},
        {"tile LU 64 t16", "lu_64_t16.csp", "lu_64_t16.tileops", "lu_64_t16.result.tileops"},
        {"linear 64 t16 relu", "linear_64_t16_relu.csp", "linear_64_t16_relu.tileops",
         "linear_64_t16_relu.result.tileops"},
    };
    return c;
}

// The trace kpu-sim produces TODAY from a case's program, on the inputs kpu-run synthesizes:
// what `kpu-run --emit-tileops` would write now.
// The recorded inputs' values, into the operands the program declares. A recorded operand must be shaped as the
// program declares it, since its values are indexed by the program's shape (CodeRabbit on #816: a program that
// changed a shape would read past the recorded values). Empty, or why not.
std::string take_recorded(TileProgram& in, const TileProgram& recorded) {
    const auto shape = [](const TensorOperand& o) {
        return std::to_string(o.rows) + "x" + std::to_string(o.cols) + " in " + std::to_string(o.tile_rows) + "x" +
               std::to_string(o.tile_cols) + " tiles, " + std::to_string(o.values.size()) + " values";
    };
    for (const auto& name : recorded.operand_order()) {
        if (!in.has_operand(name)) continue;
        TensorOperand& to = in.operand(name);
        const TensorOperand& from = recorded.operand(name);
        if (shape(to) != shape(from))
            return "its operand " + name + " is recorded " + shape(from) + ", and the program declares it " + shape(to);
    }
    for (const auto& name : recorded.operand_order())
        if (in.has_operand(name)) in.operand(name).values = recorded.operand(name).values;
    return "";
}

// The program is the case's csp 2 form (tests/program/csp2, translated once from the flat original: the one-format
// migration's M5-3a), and its inputs are the ones the case's file records, so a regenerated corpus keeps its inputs
// and its recorded answers. A case with no recorded inputs (the kernel) runs on csp 2's synthesized ones.
TileProgram trace_of(const char* program, const char* input = nullptr) {
    const csp::DistributedProgram p = csp::lang::parse_distributed(read_file(std::string("tests/program/csp2/") + program));
    TileProgram in = csp::distributed_inputs(p);
    if (input) {
        const TileProgram recorded = from_string(read_file(std::string(kCorpus) + input));
        const std::string why = take_recorded(in, recorded);
        if (!why.empty()) FAIL(std::string(input) + " for " + program + ": " + why);
    }
    const csp::TileOpsCheck c = csp::check_tileops(p, in);
    INFO(c.bad << c.no_trace);
    REQUIRE(c.bad.empty());
    REQUIRE(c.trace.has_value());
    return *c.trace;
}

} // namespace

// The recorded answers are compared WITHIN A TOLERANCE, not bit-exactly, and the reason is
// specific rather than defensive: this project builds Release with `-march=native
// -mtune=native`, so instruction selection -- FMA contraction, vectorisation width,
// reduction order -- follows the HOST CPU. Two machines therefore compute different last
// bits for the same program, and no checked-in file can promise otherwise.
//
// The first version of this corpus compared bit-exactly and passed locally, which was luck
// rather than evidence: fill_matmul produces exact quarter-integers, so matmul's arithmetic
// stays exactly representable whatever the compiler emits. Tile LU divides, its
// intermediates are not representable, and CI failed on LU alone -- on both levels
// identically, which is what distinguishes a machine difference from a model disagreement.
//
// So the corpus makes TWO SEPARATE claims, and conflating them is what produced the
// overclaim:
//   - CROSS-MACHINE: the recorded answer is still the answer, within tolerance. This
//     catches an op that starts computing something else.
//   - SAME-MACHINE: executing the corpus file is BIT-IDENTICAL to executing the trace kpu-sim
//     produces from the program today. This catches executor and trace drift, where
//     bit-exactness is genuinely promised.
namespace {

// Chosen for cross-machine FP variation in a float accumulation, not borrowed from the
// L-CA timing band: a differing last bit amplified through a 64-wide factorisation is
// still small in relative terms, while a wrong kernel is not.
constexpr double kAtol = 1e-5;
constexpr double kRtol = 1e-4;

} // namespace

TEST_CASE("every corpus program loads and computes its recorded answer",
          "[program][serialize][corpus]") {
    // Two files per case, because LU factors A IN PLACE -- a single post-execution snapshot
    // would have overwritten the input it was meant to preserve.
    for (const Case& c : cases()) {
        const std::string input_path = std::string(kCorpus) + c.input;
        const std::string expected_path = std::string(kCorpus) + c.expected;

        LoadInfo info;
        TileProgram expected = from_string(read_file(expected_path));
        REQUIRE(expected.operand_order().size() > 0);

        for (ExecutionLevel level : all_levels()) {
            if (!level_implemented(level)) continue;
            TileProgram prog = from_string(read_file(input_path), &info);
            // A corpus entry must be SELF-CONTAINED: it carries its inputs, so no fill()
            // call appears anywhere in this test.
            CHECK(info.has_values);

            const DeviceSpec ds;
            const auto device = make_device(ds);
            run_at(level, prog, device, Placement::single(device.compute_tiles));

            for (const std::string& key : expected.operand_order()) {
                REQUIRE(prog.has_operand(key));
                // Tile by tile, read as float32, within the cross-machine bound (§3.8 of
                // docs/plans/retire-l0-derivations.md).
                const TileCheck t = check_tiles(prog, expected, key, {}, Proximity{kAtol, kRtol});
                INFO(std::string(c.name) + " at " + short_name(level) + ": " + t.summary());
                CHECK(t.pass);
            }
        }
    }
}

TEST_CASE("executing a corpus file is bit-identical to executing the program's trace today",
          "[program][serialize][corpus]") {
    // Where bit-exactness IS promised: one machine, one build, two routes to the same
    // program. Kept separate from the recorded-answer comparison because the two fail for
    // different reasons and conflating them hides which one moved.
    for (const Case& c : cases()) {
        const DeviceSpec ds;
        const auto device = make_device(ds);
        TileProgram from_file = from_string(read_file(std::string(kCorpus) + c.input));
        TileProgram fresh = trace_of(c.program, c.input);
        run_at(ExecutionLevel::Behavioral, from_file, device, Placement::single(device.compute_tiles));
        run_at(ExecutionLevel::Behavioral, fresh, device, Placement::single(device.compute_tiles));
        for (const std::string& key : fresh.operand_order()) {
            INFO(std::string(c.input) + ", operand " + key);
            CHECK(bits_equal(from_file.operand(key).values, fresh.operand(key).values));
        }
    }
}

// The PRODUCER record names the BUILD that wrote a file (producer_version(), from the release
// tag), not its format: the format's versions are KPUTILEOPS, MIN_CONSUMER and OPSET, which the
// comparisons below still hold byte for byte. So the build's version is masked, and a release
// tag does not fail these tests (v0.9.0 did: the corpus was written at 0.8.0).
static std::string unproduced(std::string text) {
    const std::string key = "\nPRODUCER kpu-sim ";
    for (std::size_t at = text.find(key); at != std::string::npos; at = text.find(key, at + key.size())) {
        const std::size_t from = at + key.size(), to = text.find('\n', from);
        text.replace(from, (to == std::string::npos ? text.size() : to) - from, "<build>");
    }
    return text;
}

TEST_CASE("re-serializing a corpus file reproduces it byte for byte",
          "[program][serialize][corpus]") {
    // Deliberately strict, and it WILL fail on any format change -- that is the point.
    // The checked-in bytes are the evidence; regenerating them is a decision that has to
    // answer "does this need a version bump?", not a chore to route around.
    for (const Case& c : cases()) {
        for (const char* file : {c.input, c.expected}) {
            const std::string path = std::string(kCorpus) + file;
            const std::string on_disk = read_file(path);
            const TileProgram loaded = from_string(on_disk);
            const std::string rewritten = to_test_case(loaded);
            INFO("corpus file " << path);
            CHECK(unproduced(rewritten) == unproduced(on_disk));
        }
    }
}

TEST_CASE("the corpus files declare the versions they actually need",
          "[program][serialize][corpus]") {
    // A test case carries VALUES_ROW records, so it must demand a reader that understands
    // them. If this ever reads 1.0.0 again, an older reader would skip every value record
    // and execute with zero inputs.
    // LU's trace, made from its csp 2 program since the one-format migration (M5-2g), names its pivot operand P, an
    // int32 operand: a typed operand needs a 1.3.0 reader, so its input demands one. Its recorded answer, written
    // before, does not name P.
    for (const Case& c : cases()) {
        for (const char* file : {c.input, c.expected}) {
            const std::string text = read_file(std::string(kCorpus) + file);
            INFO("corpus file " << file);
            CHECK(text.find("VALUES inline\n") != std::string::npos);
            const bool typed = file == c.input && std::string(c.program) == "lu_64_t16.csp";
            CHECK(text.find(typed ? "MIN_CONSUMER 1.3.0\n" : "MIN_CONSUMER 1.1.0\n") != std::string::npos);
        }
    }
}

TEST_CASE("both version gates refuse, and each is exercised on its own",
          "[program][serialize][corpus]") {
    // Two fixtures, because one cannot test both gates. An earlier single fixture declared
    // KPUL0 9.0.0 AND MIN_CONSUMER 9.0.0, and the reader rejects the container major BEFORE
    // reading MIN_CONSUMER -- so it passed with UnsupportedVersion even if the min_consumer
    // gate were broken. A test that passes for the wrong reason guards nothing.
    //
    // Both are hand-written and never regenerated, so no tool can quietly bring them in
    // line with the current version.
    auto refuses = [](const char* file) {
        const std::string text = read_file(std::string(kCorpus) + file);
        try {
            from_string(text);
            FAIL(std::string(file) + " must not load");
        } catch (const FormatError& e) {
            CHECK(e.cause() == FormatError::Cause::UnsupportedVersion);
        }
    };
    // MIN_CONSUMER 9.0.0 with a container version this reader DOES support, so the only
    // thing that can refuse it is the min_consumer gate itself.
    refuses("needs_a_newer_reader.tileops");
    // And the container-major check, on its own.
    refuses("needs_a_newer_container.tileops");

    // The first fixture must really be past the container gate, or it is the old test
    // again. Asserted by CONSTRUCTION rather than by pinning its container line to a
    // literal: lower only its MIN_CONSUMER and the same bytes must load, which proves the
    // min_consumer gate was the only thing refusing them. A literal version here would
    // stop meaning anything the moment the format reached it.
    const std::string text = read_file(std::string(kCorpus) + "needs_a_newer_reader.tileops");
    const std::string demand = "MIN_CONSUMER 9.0.0\n";
    const std::size_t at = text.find(demand);
    REQUIRE(at != std::string::npos);
    std::string relaxed = text;
    relaxed.replace(at, demand.size(), "MIN_CONSUMER " + reader_version().str() + "\n");
    CHECK_NOTHROW(from_string(relaxed));
}

TEST_CASE("every corpus file is still the trace kpu-sim produces from its program today",
          "[program][serialize][corpus]") {
    // Separate from the execution check, and it answers a different question: that one asks
    // "does this file still compute its answer", this asks "is the file still what kpu-sim
    // would write". They diverge -- a change to the CSP compiler keeps the corpus executing
    // correctly while silently making it stale -- so conflating them would hide which moved.
    // The inputs are exact (multiples of 1/8), so the bytes are the same on every host.
    for (const Case& c : cases()) {
        INFO("corpus input " << c.input);
        CHECK(unproduced(to_test_case(trace_of(c.program, c.input))) == unproduced(read_file(std::string(kCorpus) + c.input)));
    }
}

TEST_CASE("the corpus's kernel case carries no values, and runs once they are synthesized",
          "[program][serialize][corpus]") {
    // The VALUES-none mode is a mode the format supports, so something has to load a file
    // written in it. Without this entry the kernel path existed only in a round-trip test
    // that never touched a file, and a reader change could break it in CI's blind spot.
    const std::string path = std::string(kCorpus) + "matmul_32x32x32_t16_kernel.tileops";
    const std::string text = read_file(path);

    // A structure-only file must stay readable by the OLDEST reader. That is the property
    // this fixture guards: nothing in it needs 1.1.0 or 1.2.0, so demanding either would
    // lock out a consumer for no reason. Its CONTAINER line is deliberately unasserted --
    // a file that still loads on a newer reader is the whole point of the version policy.
    CHECK(text.find("VALUES none\n") != std::string::npos);
    CHECK(text.find("MIN_CONSUMER 1.0.0\n") != std::string::npos);
    CHECK(text.find("VALUES_ROW") == std::string::npos);

    LoadInfo info;
    const TileProgram kernel = from_string(text, &info);
    CHECK_FALSE(info.has_values);
    CHECK_FALSE(info.has_streams);

    // Still the trace kpu-sim writes today (`kpu-run --emit-tileops-kernel`) -- the same staleness
    // check the valued cases get, and it doubles as byte stability, so a format change fails
    // here and forces the version question rather than being absorbed silently.
    const TileProgram trace = trace_of("matmul_32x32x32_t16.csp");
    CHECK(unproduced(to_string(trace)) == unproduced(text));

    // And it executes once inputs are SYNTHESIZED -- which is `kpu-run --program ...
    // --fill-inputs`. Executing it as loaded would run on zeros and agree with any reference
    // about nothing, which is why the driver refuses that.
    const DeviceSpec ds;
    const auto device = make_device(ds);
    // L-B, the level a tile-op trace runs at; the same program filled the same way in memory is
    // the reference.
    TileProgram filled = kernel, fresh = trace;
    fill_inputs(filled);
    fill_inputs(fresh);
    run_at(ExecutionLevel::Behavioral, filled, device, Placement::single(device.compute_tiles));
    run_at(ExecutionLevel::Behavioral, fresh, device, Placement::single(device.compute_tiles));
    for (const std::string& key : fresh.operand_order())
        CHECK(bits_equal(filled.operand(key).values, fresh.operand(key).values));

    bool produced = false;
    for (float v : filled.operand("C").values) produced = produced || (v != 0.0f);
    CHECK(produced);
}

TEST_CASE("a recorded input shaped unlike the program's operand is refused, naming both", "[program][serialize][corpus]") {
    TileProgram in("p"), recorded("r");
    in.add_operand(TensorOperand("A", 32, 32, 16, 16));
    recorded.add_operand(TensorOperand("A", 16, 16, 16, 16));
    const std::string why = take_recorded(in, recorded);
    CHECK(why.find("its operand A is recorded 16x16 in 16x16 tiles, 256 values") != std::string::npos);
    CHECK(why.find("declares it 32x32 in 16x16 tiles, 1024 values") != std::string::npos);
    CHECK(in.operand("A").values.size() == 32 * 32);   // untouched
    // The same shape is taken.
    recorded.operand("A") = TensorOperand("A", 32, 32, 16, 16);
    recorded.operand("A").values[5] = 3.0f;
    CHECK(take_recorded(in, recorded).empty());
    CHECK(in.operand("A").values[5] == 3.0f);
}

TEST_CASE("the corpus's pre-#837 kernel, as it was checked in, is refused: the KPUL0 window closed in v0.12.0",
          "[program][serialize][corpus]") {
    // legacy_kpul0_kernel.l0 is matmul_32x32x32_t16_kernel's bytes before #835 and #837: the magic KPUL0 and the drain
    // port South. Never regenerated. It read until v0.12.0; now it is refused by its magic, and the message says how to
    // get today's trace.
    const std::string old_text = read_file(std::string(kCorpus) + "legacy_kpul0_kernel.l0");
    try {
        from_string(old_text);
        FAIL("a KPUL0 trace was read");
    } catch (const FormatError& e) {
        CHECK(e.cause() == FormatError::Cause::NotATileOpsTrace);
        const std::string why = e.what();
        CHECK(why.find("before #837") != std::string::npos);
        CHECK(why.find("--emit-tileops") != std::string::npos);
    }

    // It is refused for its magic alone: renamed by hand, it is today's kernel byte for byte (but its producer and the
    // drain's port name, which changes no value).
    REQUIRE(old_text.rfind("KPUL0 ", 0) == 0);
    std::string renamed = "KPUTILEOPS " + old_text.substr(std::strlen("KPUL0 "));
    const std::string from = "port_kind=output port=\"South\"", to = "port_kind=output port=\"North\"";
    for (std::size_t at = renamed.find(from); at != std::string::npos; at = renamed.find(from, at + to.size()))
        renamed.replace(at, from.size(), to);
    CHECK(unproduced(renamed) == unproduced(read_file(std::string(kCorpus) + "matmul_32x32x32_t16_kernel.tileops")));
}
