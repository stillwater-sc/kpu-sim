// ============================================================================
// include/sw/kpu/program/driver/execution_level.hpp
// The four levels of transaction granularity, and the ONE place that maps a
// level to an interpreter.
//
// ADR 0002: CSP is the program layer, not a fidelity. One program is executed by
// every level; what differs is how finely the level decomposes a transaction.
// Values are level-invariant — decomposition changes WHEN things happen, never
// WHAT is computed — which is what makes a disagreement between two levels a bug
// signal by construction rather than a judgement call.
//
// run_at() is deliberately the only function that names a level (design note
// §D2). VirtualPlatform (#282) takes this seam over, and the L-T2 interpreter
// (#283) adds a case here; nothing else in the driver learns an executor type.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/characterize/device_model.hpp>
#include <sw/kpu/program/hop.hpp>
#include <sw/kpu/program/placement.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/tile_program.hpp>
#include <sw/kpu/program/tile_program_reference.hpp>

#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::program::driver {

// ----------------------------------------------------------------------------
// The levels, in increasing decomposition of one transaction.
// ----------------------------------------------------------------------------
enum class ExecutionLevel {
    Behavioral,              // L-B:  a whole block move, atomic
    BlockSequential,         // L-T1: one tile move, under credits and capacity
    ResourceTransactional,   // L-T2: read/write per resource, push into the fabric
    CycleAccurate,           // L-CA: protocol events, per cycle
};

inline const char* to_string(ExecutionLevel l) {
    switch (l) {
        case ExecutionLevel::Behavioral:            return "behavioral";
        case ExecutionLevel::BlockSequential:       return "block-sequential";
        case ExecutionLevel::ResourceTransactional: return "resource-transactional";
        case ExecutionLevel::CycleAccurate:         return "cycle-accurate";
    }
    return "?";
}

inline const char* short_name(ExecutionLevel l) {
    switch (l) {
        case ExecutionLevel::Behavioral:            return "L-B";
        case ExecutionLevel::BlockSequential:       return "L-T1";
        case ExecutionLevel::ResourceTransactional: return "L-T2";
        case ExecutionLevel::CycleAccurate:         return "L-CA";
    }
    return "?";
}

// Accepts the long name, the short name, or an unambiguous alias.
inline std::optional<ExecutionLevel> parse_level(const std::string& s) {
    if (s == "behavioral" || s == "L-B" || s == "l-b" || s == "lb")
        return ExecutionLevel::Behavioral;
    if (s == "block-sequential" || s == "L-T1" || s == "l-t1" || s == "lt1")
        return ExecutionLevel::BlockSequential;
    if (s == "resource-transactional" || s == "L-T2" || s == "l-t2" || s == "lt2")
        return ExecutionLevel::ResourceTransactional;
    if (s == "cycle-accurate" || s == "L-CA" || s == "l-ca" || s == "lca")
        return ExecutionLevel::CycleAccurate;
    return std::nullopt;
}

inline std::vector<ExecutionLevel> all_levels() {
    return {ExecutionLevel::Behavioral, ExecutionLevel::BlockSequential,
            ExecutionLevel::ResourceTransactional, ExecutionLevel::CycleAccurate};
}

// Which levels run a tile-op trace today. Stated as data rather than as a comment so a
// caller can enumerate what it may run instead of discovering it by failing.
//
// L-B only. A tile-op trace is a trace (ADR 0004 §4): it is the oracle every level's values
// answer to, and L-B executes it. The timed levels execute the CSP program the trace came
// from, through VirtualPlatform::run_mesh, which says when a level does not run it. The
// trace's L-T1 executor that once timed traces retired in kpu-run-csp-programs step 4e.
inline bool level_implemented(ExecutionLevel l) {
    return l == ExecutionLevel::Behavioral;
}

// Why a level is missing, and where to follow it up. A driver that silently fell
// back to a level that works would answer a different question than it was asked,
// which is worse than refusing.
inline std::string not_implemented_reason(ExecutionLevel l) {
    switch (l) {
        case ExecutionLevel::ResourceTransactional:
            return "the L-T2 resource-transactional interpreter is not implemented (#283)";
        case ExecutionLevel::BlockSequential:
        case ExecutionLevel::CycleAccurate:
            return std::string("a tile-op trace is a trace; ") + short_name(l) +
                   " runs a CSP program (--program file.csp; write one with kpu-csp-gen)";
        default:
            return "";
    }
}

// ----------------------------------------------------------------------------
// What a level does NOT model, out of what the deployment declared
// ----------------------------------------------------------------------------
// A DeploymentSpec is a superset of what any level schedules on (§3.3 belongs to L-T2),
// so device_view() drops fields. Dropping them quietly is the failure this answers: a
// spec that says `"l3": {"banks": 8}` and a run that schedules as though L3 had no banks
// agree on nothing, and the report would not say so.
//
// It is the same statement as not_implemented_reason(), one layer down. That one keeps a
// clean report from being mistaken for full coverage across LEVELS; this one keeps it from
// being mistaken for full coverage of the MACHINE.
//
// The table says what the IMPLEMENTATION models, not what a level is supposed to model.
// L-T2 rows therefore read false until #283 makes each one true as it implements it —
// claiming otherwise would describe code that does not exist.
inline bool level_models(ExecutionLevel l, platform::SpecField f) {
    using platform::SpecField;
    switch (f) {
        case SpecField::L3Capacity:
            // Enforced by the CSP L-T1 interpreter's L3 credits and by the cycle-accurate
            // credit model; L-B has no buffers to bound.
            return l == ExecutionLevel::BlockSequential ||
                   l == ExecutionLevel::CycleAccurate;
        case SpecField::L3Tiles:
            // The MODULE count, which nothing schedules on yet -- it exists for the
            // naming map (#282 increment 3). Not the capacity: see DeviceSpecification::L3.
            return false;
        case SpecField::L2BanksPerTile:
            // L-CA banks its L2 (#401; timing/l2_banks.hpp): rows walk the banks, each with its
            // ports. L-T1 times a tile move, not its rows.
            return l == ExecutionLevel::CycleAccurate;
        case SpecField::L3Banks:
        case SpecField::L1Vectors:
        case SpecField::DmaBurst:
            return false;                        // §3.3 resource vocabulary -- #283
        case SpecField::DmaWindow:
            // The CSP executor issues bursts within the window (dram-bank-model.md step 3,
            // ConcurrentTimingExecutor::Config::dma_window), but the driver does not run L-CA
            // yet (#283), so no selectable level models it.
            return false;
        case SpecField::Dram:
            // The geometry and address map are declared and validated, but no level
            // schedules on banks yet: the CSP-tier controller keeps its built-in mapping
            // until docs/plans/dram-bank-model.md step 2 hosts the LPDDR5 controller.
            return false;
        case SpecField::Noc:
            // Hubs and port controllers are declared and validated; L-T1 deliberately does
            // not model ports (it tests tile sequencing and L3 occupancy), and the CSP hub and
            // port processes (timing/noc_fabric.hpp) are not wired into the executor until
            // docs/plans/noc-port-arbitration.md step 4b.
            return false;
        case SpecField::Periphery:
            // The DMM mesh's periphery ring (docs/plans/distributed-csp-programs.md): declared and
            // laid out (mesh_layout.hpp, the floorplan), timed by no level until the NoC rework (#618).
            return false;
        case SpecField::ControllerClock:
            // The memory controllers' clock (#618, docs/plans/noc-rework-mesh-periphery.md §7): the
            // DMA engines and the periphery ring run on it. Declared and validated; no level clocks
            // a domain by it until the DMM machine (#618 step 4) builds one.
            return false;
        case SpecField::Systolic:
            // The RTL tile's own configuration (#396): its slots, banks, latencies, widths and
            // dataflow. Declared and validated so a deployment derived from the generator states
            // the same machine. L-CA takes its scratchpad's banks, rows and read latency for its
            // banked L2 (#401), and says so; the rest is not modelled, so the block as a whole is not.
            return false;
    }
    return false;
}

// The fields a deployment DECLARED that this level does not model. The fields themselves,
// so a caller can render them however it needs -- one sentence each for a provenance record,
// or one compact line per level for a header -- without a second function deciding which
// fields those are. Two renderings of one list drift; two lists of one thing drift worse.
//
// Bandwidths are NOT listed at L-B even though it models no time at all: the outcome already
// states "timing: not modelled at this level", and repeating it per field would bury the
// resource-model fields this exists to surface.
inline std::vector<platform::SpecField> unmodelled(ExecutionLevel l,
                                                   const platform::DeploymentSpec& spec,
                                                   Dim device = 0) {
    std::vector<platform::SpecField> out;
    if (spec.devices.empty()) return out;
    const platform::DeviceSpecification& d = spec.device(device);
    for (platform::SpecField f : platform::all_spec_fields())
        if (platform::declared(d, f) && !level_models(l, f)) out.push_back(f);
    return out;
}

// One sentence per field, ready to print or to assert on.
inline std::vector<std::string> unmodelled_fields(ExecutionLevel l,
                                                  const platform::DeploymentSpec& spec,
                                                  Dim device = 0) {
    std::vector<std::string> out;
    if (spec.devices.empty()) return out;
    const platform::DeviceSpecification& d = spec.device(device);
    for (platform::SpecField f : unmodelled(l, spec, device))
        out.push_back(std::string(platform::to_string(f)) + " declared (" +
                      platform::declared_value(d, f) + ") but not modelled at " +
                      short_name(l));
    return out;
}

// ----------------------------------------------------------------------------
// One run's outcome, level-agnostic.
// ----------------------------------------------------------------------------
struct RunOutcome {
    ExecutionLevel level{};
    // Inputs this level could not represent, in its own words. Distinct from
    // `unmodelled_fields`, which is about what the DEPLOYMENT declared: this is about what the
    // CALLER passed. Both exist for the same reason -- an input that vanishes silently makes a
    // clean report mean less than it appears to.
    std::vector<std::string> unmodelled_inputs;
    bool has_timing = false;         // L-B computes values but models no time
    Cycle makespan = 0;
    std::size_t ops = 0;
    TileProgramReference::RunSummary summary{};
};

// ----------------------------------------------------------------------------
// Execute `prog` at `level`, in place. The program carries its own operand
// values, so the caller reads results back out of `prog` afterwards — which is
// what makes a value comparison between two levels a comparison of two programs.
//
// Throws std::invalid_argument for a level with no interpreter. It does not fall
// back.
// ----------------------------------------------------------------------------
inline RunOutcome run_at(ExecutionLevel level, TileProgram& prog,
                         const characterize::DeviceDescriptor& /*device*/,
                         const Placement& /*placement*/) {
    RunOutcome out;
    out.level = level;

    if (level == ExecutionLevel::Behavioral) {
        // L-B applies every op in program order and models no time at all.
        // Reporting makespan 0 here would read as "instant"; has_timing says
        // "not modelled", which is a different claim.
        TileProgramReference ref;
        out.summary = ref.run(prog);
        out.ops = out.summary.ops;
        out.has_timing = false;
        return out;
    }
    throw std::invalid_argument(std::string("run_at: ") + to_string(level) + ": " +
                               not_implemented_reason(level));
}

} // namespace sw::kpu::program::driver
