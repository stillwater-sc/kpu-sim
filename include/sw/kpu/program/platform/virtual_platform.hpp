// ============================================================================
// include/sw/kpu/program/platform/virtual_platform.hpp
// The object that owns a deployment (ADR 0002 §3.2, §3.5) — #282 increment 2.
//
// A RUN IS A PURE FUNCTION OF (program, initial_state, deployment, level). run_at()
// took three of those four, so the claim was false in a specific, checkable way: a run
// read whatever the previous one left in the program's operands. This takes the fourth
// as an ARGUMENT and restores it FIRST, which is what makes the identity answerable at
// the call site:
//
//   const StateSnapshot initial = platform.snapshot();   // capture the situation
//   auto r = platform.run(handle, level, initial);       // restore it, then execute
//
// Passing it rather than reading whatever the platform happens to hold is the whole
// point. A reviewer sees which state a run started from without reconstructing the
// history of writes before it, and a cache key cannot silently disagree with the state
// that was actually restored.
//
// WHAT IT DELIBERATELY IS NOT, YET:
//
//   * `IInterpreter` (§4). run_at() is already the level->interpreter seam and it is
//     tested; turning it into a virtual interface before the L-T2 implementation exists
//     would be designing an interface from one example. #283 is when a second real
//     implementation appears and the shape becomes knowable.
//   * `CspProgram` (§3.2, #281). The program that exists is the tile-op TileProgram. The
//     HANDLE is what makes that temporary: when #281 lands, the type behind the handle
//     changes without touching a caller. Sketching the future type today would produce
//     a name with nothing behind it.
//   * `Backdoor` (§3.4, #284). The snapshot is the surface it will write through, and
//     the coverage tag exists partly for it.
// `step()` (§3.2) is here as of increment 5, reusing driver::make_stepper so #286 and L-T2
// get ONE stepping seam rather than two.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/cycle/system/machine_run.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/driver/execution_level.hpp>
#include <sw/kpu/program/driver/step_cursor.hpp>
#include <sw/kpu/program/csp/distributed_step.hpp>
// The JSON header is declaration-only, so this stays a std-only include graph; the
// definition of deployment_digest() lives in kpu_program, which kpu_simulator links.
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/platform/state_snapshot.hpp>
#include <sw/kpu/program/serialize/tileops_format.hpp>

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <set>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::platform {

// ExecutionLevel lives in driver/ because run_at() does, and moving it would churn every
// caller for no behavioural gain. ADR §4 puts levels with the platform, so this alias is
// where that move will land when something else already requires touching those files.
using driver::ExecutionLevel;
using driver::RunOutcome;

// ----------------------------------------------------------------------------
// A handle, not an index
// ----------------------------------------------------------------------------
// Strongly typed and not default-usable: a bare std::size_t would let an uninitialised
// or arithmetic-derived value index a program, and the failure would be a run of the
// WRONG PROGRAM reporting success. Comparable so a caller can key a map on it.
class ProgramHandle {
public:
    ProgramHandle() = default;
    bool valid() const { return valid_; }
    std::size_t index() const { return index_; }
    bool operator==(const ProgramHandle& o) const {
        return valid_ == o.valid_ && index_ == o.index_;
    }
    // VALIDITY FIRST. An unset handle and the first loaded one differ under ==, and
    // comparing only the index made them equivalent under < -- so a std::set or map keyed on
    // handles would silently keep one of the two.
    bool operator<(const ProgramHandle& o) const {
        if (valid_ != o.valid_) return valid_ < o.valid_;
        return index_ < o.index_;
    }

private:
    friend class VirtualPlatform;
    explicit ProgramHandle(std::size_t i) : index_(i), valid_(true) {}
    std::size_t index_ = 0;
    bool valid_ = false;
};

// ----------------------------------------------------------------------------
// The four inputs, named
// ----------------------------------------------------------------------------
// ADR 0002 §3.5 names FOUR inputs; a tile-op trace run takes FIVE, and the identity has to say so or it
// is not an identity. `placement` changes which compute tile an op lands on, so two runs
// differing only in it must not compare equal. (The trace's L-T1 executor also took an L1 stream
// annotation and a residency decision; both left with it in kpu-run-csp-programs step 4e. A
// CSP program states its own residency, in `inherit` and `retain`, and its digest covers
// them.)
struct RunIdentity {
    std::string program_digest;      // the program's STRUCTURE (see below)
    std::string snapshot_digest;     // the coverage tag + the state it covers
    std::string deployment_digest;   // the canonical spec bytes
    std::string placement;           // the whole assignment, not its label
    std::string schedule;             // a CSP run's schedule options (L-CA's window); empty for a tile-op trace
    ExecutionLevel level{};

    bool operator==(const RunIdentity& o) const {
        return program_digest == o.program_digest && snapshot_digest == o.snapshot_digest &&
               deployment_digest == o.deployment_digest && placement == o.placement &&
               schedule == o.schedule && level == o.level;
    }

    // EVERY COMPARED COMPONENT IS RENDERED: a provenance line that cannot tell two runs apart
    // is not provenance.
    std::string str() const {
        std::string out = std::string(driver::short_name(level)) + " prog:" + program_digest +
                          " state:" + snapshot_digest + " deploy:" + deployment_digest +
                          " place:" + digest_of(placement);
        if (!schedule.empty()) out += " schedule:" + schedule;
        return out;
    }
};

// A csp 2 program on the platform (the one-format migration's M4-2): a program bound to a mesh. Its handle is its own
// type, so a tile-op trace's handle cannot run it.
class MeshProgramHandle {
public:
    MeshProgramHandle() = default;
    bool valid() const { return valid_; }
    std::size_t index() const { return index_; }
    bool operator==(const MeshProgramHandle& o) const {
        return valid_ == o.valid_ && index_ == o.index_ && owner_ == o.owner_;
    }

private:
    friend class VirtualPlatform;
    MeshProgramHandle(std::size_t i, std::uint64_t owner) : index_(i), owner_(owner), valid_(true) {}
    std::size_t index_ = 0;
    std::uint64_t owner_ = 0;   // the platform that loaded it: another platform refuses it (local review of M4-2)
    bool valid_ = false;
};

// What a level did with a csp 2 program, as kpu-run reports it:
//   L-B (Behavioral)          its values: every operand as the program leaves it, the oracle;
//   L-T1 (BlockSequential)    its makespan in cycles, at the tile-move costs, and its values, applied in its timed
//                             order, with the tiles it left unlike L-B's (none: it agreed; #795);
//   L-T2 (ResourceTransactional)  the same, each leg's transactions timed on the deployment's resources (#283);
//   L-CA (CycleAccurate)      the mesh machine: its time, and the tiles it left unlike L-B's (none: it agreed), or
//                             why it did not run (a program it does not model yet, #794).
struct MeshPlatformRun {
    RunIdentity identity;
    std::optional<TileProgram> values;          // L-B's DRAM; L-T1's and L-T2's, in their timed orders (#795, #283)
    std::uint64_t makespan = 0;                 // L-T1, L-T2: their cycles; L-CA: KPU cycles
    std::optional<std::string> not_run;         // L-CA: why it did not run
    std::vector<std::string> mismatches;        // L-T1, L-T2, L-CA: tiles unlike L-B's
    std::string failure;                        // L-T1, L-T2: a schedule its values cannot run in; L-CA: a refusal by its
                                                // checks, a deadlock; either: the first mismatch
    bool ok() const { return !not_run && mismatches.empty() && failure.empty(); }
};

struct PlatformRunResult {
    RunOutcome outcome{};
    RunIdentity identity{};
    // What the deployment declared and this level does not model, so a caller never has
    // to ask the deployment and the level separately to find out.
    std::vector<std::string> unmodelled;
};

// ----------------------------------------------------------------------------
// The platform
// ----------------------------------------------------------------------------
class VirtualPlatform {
public:
    explicit VirtualPlatform(DeploymentSpec spec) : spec_(std::move(spec)) {
        // Validated at construction, so an impossible machine cannot be half-deployed.
        const std::string bad = spec_.validate();
        if (!bad.empty()) throw std::invalid_argument("deployment: " + bad);
        deployment_digest_ = deployment_digest(spec_);
    }

    const DeploymentSpec& deployment() const { return spec_; }
    const std::string& deployment_digest_value() const { return deployment_digest_; }

    // ---- programs -----------------------------------------------------------
    // The platform OWNS the program, because the program is where the state lives today.
    // Handing back a handle rather than a reference is what makes that ownership real: a
    // caller that kept its own copy and expected run() to fill it would be holding the
    // state the platform is supposed to be holding.
    ProgramHandle load_program(TileProgram prog) {
        programs_.push_back(std::move(prog));
        return ProgramHandle(programs_.size() - 1);
    }

    std::size_t program_count() const { return programs_.size(); }

    // ---- csp 2 programs (the one-format migration's M4-2) -----------------------------------------
    // A csp 2 program and its inputs (csp::distributed_inputs makes synthesized ones). A run is a pure function of
    // (program, inputs, deployment, level). The program's identity is its canonical text.
    MeshProgramHandle load_mesh(csp::DistributedProgram p, TileProgram inputs) {
        require_single_device();
        if (std::string bad = csp::validate_structure(p); !bad.empty())
            throw std::invalid_argument("platform: csp 2 " + p.name + ": " + bad);
        // And against the deployment (D0-D4: its mesh, its slots, its channels), so no level runs a program on a
        // machine it does not fit (local review of M4-2).
        if (const auto v = csp::check_distributed(p, spec_.device(0)); !v.empty())
            throw std::invalid_argument("platform: csp 2 " + p.name + " does not fit the deployment: " + v.front().rule + " " +
                                        v.front().message);
        MeshEntry e;
        e.text = csp::lang::print_distributed(p);
        e.digest = digest_of(e.text);
        serialize::WriteOptions values;
        values.include_values = true;
        e.inputs_digest = digest_of(serialize::to_string(inputs, values));
        e.program = std::move(p);
        e.inputs = std::move(inputs);
        mesh_.push_back(std::move(e));
        return MeshProgramHandle(mesh_.size() - 1, id_);
    }
    std::size_t mesh_program_count() const { return mesh_.size(); }
    const csp::DistributedProgram& mesh_program(MeshProgramHandle h) const { return mesh_.at(checked(h)).program; }
    const TileProgram& mesh_inputs(MeshProgramHandle h) const { return mesh_.at(checked(h)).inputs; }
    const std::string& mesh_text(MeshProgramHandle h) const { return mesh_.at(checked(h)).text; }

    // L-B's run, its tile-op trace and the trace's replay (csp::check_tileops): the oracle and its check.
    csp::TileOpsCheck mesh_reference(MeshProgramHandle h) const {
        const MeshEntry& e = mesh_.at(checked(h));
        return csp::check_tileops(e.program, e.inputs);
    }

    MeshPlatformRun run_mesh(MeshProgramHandle h, ExecutionLevel level) const {
        require_single_device();
        const MeshEntry& e = mesh_.at(checked(h));
        MeshPlatformRun r;
        r.identity.program_digest = e.digest;
        r.identity.snapshot_digest = e.inputs_digest;
        r.identity.deployment_digest = deployment_digest_;
        r.identity.placement = "mesh";
        r.identity.level = level;
        switch (level) {
            case ExecutionLevel::Behavioral: {
                csp::DistributedBehavioral lb;
                lb.run(e.program, e.inputs);
                r.values = lb.result();
                return r;
            }
            case ExecutionLevel::BlockSequential: {
                csp::DistributedBehavioral lb;
                lb.run(e.program, e.inputs);
                csp::DistributedTransactional lt(spec_.device_view(0));
                r.makespan = lt.run(e.program, e.inputs, lb.executed()).makespan;
                // Its values, in its timed order, against L-B's (#795).
                r.values = lt.values().dram();
                r.failure = lt.value_failure();
                if (r.failure.empty()) r.mismatches = csp::value_differences(lt.values(), lb.values());
                if (r.failure.empty() && !r.mismatches.empty()) r.failure = r.mismatches.front();
                return r;
            }
            case ExecutionLevel::CycleAccurate: {
                try {
                    cycle::MachineRunOptions o;
                    o.states = false;
                    const cycle::MachineRun mr = cycle::run_machine(e.program, spec_, 0, e.inputs, o);
                    r.makespan = mr.run.kpu_cycles;
                    r.mismatches = mr.run.mismatches;
                    r.failure = mr.run.failure;
                } catch (const cycle::DistributedUnsupported& x) {
                    r.not_run = x.what();
                }
                return r;
            }
            case ExecutionLevel::ResourceTransactional: {
                // L-T2 (#283): L-T1's schedule, each leg's transactions timed on the deployment's resources.
                csp::DistributedBehavioral lb;
                lb.run(e.program, e.inputs);
                csp::DistributedResource lt(spec_.device(0));
                r.makespan = lt.run(e.program, e.inputs, lb.executed()).makespan;
                r.values = lt.values().dram();
                r.failure = lt.value_failure();
                if (r.failure.empty()) r.mismatches = csp::value_differences(lt.values(), lb.values());
                if (r.failure.empty() && !r.mismatches.empty()) r.failure = r.mismatches.front();
                return r;
            }
        }
        throw std::invalid_argument(std::string("platform: running a csp 2 program at ") + driver::to_string(level) +
                                    " is not implemented");
    }

    const TileProgram& program(ProgramHandle h) const { return programs_.at(checked(h)); }
    TileProgram& program(ProgramHandle h) { return programs_.at(checked(h)); }

    // ---- state --------------------------------------------------------------
    // PLATFORM-WIDE, as §3.2 has it: one snapshot is the whole situation. Today that is
    // every loaded program's operands; #283 adds resource residency to the same object
    // under a new coverage.
    StateSnapshot snapshot() const {
        StateSnapshot snap(StateCoverage::Operands);
        for (std::size_t i = 0; i < programs_.size(); ++i)
            snap.programs().push_back(capture(programs_[i], i));
        return snap;
    }

    // REFUSES A SNAPSHOT THAT IS NOT ABOUT THIS PLATFORM. A snapshot taken with one
    // program loaded, restored with two, would leave the second holding whatever it
    // happened to hold — silently, and the run would then not be the one the snapshot
    // describes. An empty snapshot is accepted as "nothing staged" only when nothing is
    // loaded, for the same reason.
    void restore(const StateSnapshot& snap) {
        // EXHAUSTIVE, so the guard is at COMPILE time. A StateSnapshot is never
        // deserialized -- it only ever comes from this platform in this process -- so an
        // unknown coverage cannot arrive at runtime, and a runtime check for one would be
        // unreachable code pretending to be a safeguard. Adding a coverage in #283 breaks
        // this switch under -Wall instead, at the site that has to learn to restore it.
        switch (snap.coverage()) {
            case StateCoverage::Operands:
                break;
        }
        if (snap.programs().size() != programs_.size())
            throw std::invalid_argument(
                "snapshot: covers " + std::to_string(snap.programs().size()) +
                " program(s), the platform holds " + std::to_string(programs_.size()) +
                ": restoring it would leave the rest holding state nobody described");
        // EVERY ENTRY IS CHECKED BEFORE ANY IS WRITTEN. Checking and writing in one pass
        // left the platform holding a MIX of old and new state when a later program did not
        // match -- the earlier ones were already overwritten, and the comment above then
        // described a refusal that had not happened. A partial restore is worse than a
        // refused one: the run proceeds and reports success.
        std::vector<bool> seen(programs_.size(), false);
        for (const ProgramState& st : snap.programs()) {
            if (st.program >= programs_.size())
                throw std::invalid_argument("snapshot: program handle " +
                                            std::to_string(st.program) + " is not loaded");
            // The count check alone is not enough: {0, 0} on a two-program platform passes
            // it and leaves program 1 holding whatever it held.
            if (seen[st.program])
                throw std::invalid_argument("snapshot: program handle " +
                                            std::to_string(st.program) +
                                            " appears twice, so one program would be left "
                                            "unrestored");
            seen[st.program] = true;
            const std::string bad = check(st, programs_[st.program]);
            if (!bad.empty()) throw std::invalid_argument(bad);
        }
        for (const ProgramState& st : snap.programs())
            apply(st, programs_[st.program]);          // checked above; cannot throw now
    }

    // ---- execute ------------------------------------------------------------
    // RESTORES `initial` FIRST. That single line is what makes "a run that reads state a
    // previous run left behind" impossible by construction: the only way to observe a
    // previous run's output is to pass a snapshot taken after it, which is visible at the
    // call site.
    //
    // THE RESTORE IS PLATFORM-WIDE, AND THAT HAS A USAGE CONSEQUENCE. A run resets EVERY
    // loaded program, not just the one it executes -- it has to, or the snapshot's digest
    // would claim state the run did not actually restore, and the identity would be a
    // promise the platform does not keep. So a caller comparing several runs must CAPTURE
    // EACH RESULT as it is produced:
    //
    //     for (...) { auto r = platform.run(h[i], level[i], initial);
    //                 results.push_back(platform.program(h[i])); }   // <- not afterwards
    //
    // Reading platform.program(h[0]) after the loop reads the INPUT that the last run's
    // restore put back, not the answer it computed. test_virtual_platform got this wrong
    // first and the assertion caught it, which is the cheapest place to learn it.
    // A tile-op trace runs at L-B only (kpu-run-csp-programs step 4e): it is the trace, and the
    // oracle the timed levels' CSP runs answer to. Any other level is refused by run_at() with
    // the reason.
    PlatformRunResult run(ProgramHandle h, ExecutionLevel level,
                          const StateSnapshot& initial, const Placement& placement) {
        const std::size_t i = checked(h);
        require_single_device();
        restore(initial);

        PlatformRunResult result;
        result.identity.program_digest = program_digest(programs_[i]);
        result.identity.snapshot_digest = initial.digest();
        result.identity.deployment_digest = deployment_digest_;
        result.identity.placement = placement.canonical_bytes();
        result.identity.level = level;
        result.unmodelled = driver::unmodelled_fields(level, spec_);
        result.outcome = driver::run_at(level, programs_[i], spec_.device_view(), placement);
        return result;
    }

    // The common case: one device, its own compute tiles.
    PlatformRunResult run(ProgramHandle h, ExecutionLevel level,
                          const StateSnapshot& initial) {
        return run(h, level, initial, Placement::single(spec_.device_view().compute_tiles));
    }

    // ---- step ---------------------------------------------------------------
    // ONE TRANSACTION PER CALL, at the granularity the level defines (§3.2: "the unit of
    // stepping IS the level"). A tile-op trace steps at L-B, where each step applies the next op
    // for real, so the platform's state advances as you step and a caller can read values
    // forming.
    class Cursor {
    public:
        driver::Stepper& stepper() const { return *stepper_; }
        ExecutionLevel level() const { return level_; }
        ProgramHandle program() const { return handle_; }

        bool step() { return stepper_->step(); }
        const driver::StepEvent& current() const { return stepper_->current(); }
        std::size_t position() const { return stepper_->position(); }
        std::size_t size() const { return stepper_->size(); }

    private:
        friend class VirtualPlatform;
        std::unique_ptr<driver::Stepper> stepper_;
        ExecutionLevel level_{};
        ProgramHandle handle_;
    };

    // Restores `initial` FIRST, exactly as run() does -- stepping is execution, so it has
    // the same identity requirement, and a cursor begun from ambient state would be a
    // walk through a run nobody can reproduce.
    Cursor step_begin(ProgramHandle h, ExecutionLevel level, const StateSnapshot& initial) {
        const std::size_t i = checked(h);
        // THE SAME GUARD AS run(), because stepping IS execution. Without it, stepping at L-B
        // would succeed on a deployment that running at L-B refuses.
        require_single_device();
        Cursor cur;
        cur.level_ = level;
        cur.handle_ = h;
        cur.stepper_ = driver::make_stepper(level, programs_[i]);   // refuses all but L-B
        restore(initial);
        return cur;
    }

    // A csp 2 program, stepped at `level` (csp/distributed_step.hpp): L-B an action a step, L-T2 a resource
    // transaction a step (#283, step 5). The stepper owns its copy of the program and its inputs, so it outlives a
    // later load_mesh(). The same guard as run_mesh(): stepping is execution.
    std::unique_ptr<csp::MeshStepper> step_mesh_begin(MeshProgramHandle h, ExecutionLevel level) const {
        require_single_device();
        const MeshEntry& e = mesh_.at(checked(h));
        return csp::make_mesh_stepper(level, e.program, e.inputs, spec_.device(0));
    }

    // THE PROGRAM'S STRUCTURE, NOT ITS VALUES. Values are the `initial_state` input and
    // already have their own digest; folding them in here would make two of the four
    // inputs cover the same bytes, and "identical inputs" would stop meaning four
    // independent things. write_tileops's default WriteOptions omit values, and those bytes
    // are byte-stable and tested (#265 increment 3), which is why that check was worth
    // its strictness.
    static std::string program_digest(const TileProgram& prog) {
        return digest_of(serialize::to_string(prog));
    }

private:
    // MULTI-DEVICE EXECUTION IS NOT IMPLEMENTED, and silently using device 0 would be the
    // worst possible version of that: run_at() receives device_view() (device 0) and
    // unmodelled_fields() inspects device 0, so every other device would be ignored WITHOUT
    // BEING REPORTED -- a deployment described and a machine run that are not the same
    // machine.
    //
    // The naming map (increment 3) is multi-device on purpose, because #284 needs every
    // resource addressable. Naming a resource and executing on it are different capabilities,
    // and this is the one that does not exist yet. Stated once so run() and step_begin()
    // cannot disagree about it.
    void require_single_device() const {
        if (spec_.device_count() > 1)
            throw std::invalid_argument(
                "platform: this deployment has " + std::to_string(spec_.device_count()) +
                " devices, and multi-device execution is not implemented -- run_at() would "
                "schedule device 0 and ignore the rest without saying so");
    }

    std::size_t checked(MeshProgramHandle h) const {
        if (!h.valid()) throw std::invalid_argument("platform: an unset MeshProgramHandle names no program");
        if (h.owner_ != id_) throw std::invalid_argument("platform: the MeshProgramHandle is another platform's");
        if (h.index() >= mesh_.size())
            throw std::invalid_argument("platform: MeshProgramHandle " + std::to_string(h.index()) + " is not loaded");
        return h.index();
    }

    std::size_t checked(ProgramHandle h) const {
        if (!h.valid())
            throw std::invalid_argument("platform: an unset ProgramHandle names no program");
        if (h.index() >= programs_.size())
            throw std::invalid_argument("platform: ProgramHandle " +
                                        std::to_string(h.index()) + " is not loaded");
        return h.index();
    }

    DeploymentSpec spec_;
    std::string deployment_digest_;
    // A DEQUE, NOT A VECTOR, and this is load-bearing rather than a preference. An L-B
    // Cursor's BehavioralStepper holds a `TileProgram&` into this container, so a later
    // load_program() on a vector could REALLOCATE and every subsequent step() would write
    // through a dangling reference. It is not a theoretical hazard: the test that loads a
    // second program mid-walk SIGSEGVs with a vector here.
    //
    // std::deque::push_back never invalidates references to existing elements, and every use
    // above is size(), operator[] or at(), all of which behave identically. Loading while
    // stepping is an ordinary thing to do, and #286 builds its event record on this cursor.
    std::deque<TileProgram> programs_;

    struct MeshEntry {
        csp::DistributedProgram program;
        TileProgram inputs;
        std::string text, digest, inputs_digest;
    };
    std::deque<MeshEntry> mesh_;
    // This platform's identity, which its mesh handles carry (local review of M4-2: an index alone ran another
    // platform's program). A copy is another platform, with an identity of its own: the original's handles do not
    // run on it, since the two may load different programs at one index. An assignment replaces the destination's
    // programs, so it takes a fresh identity too: the handles it gave out before no longer run (#804's review).
    struct PlatformId {
        std::uint64_t v = next();
        PlatformId() = default;
        PlatformId(const PlatformId&) : v(next()) {}
        PlatformId& operator=(const PlatformId&) {
            v = next();
            return *this;
        }
        operator std::uint64_t() const { return v; }
        static std::uint64_t next() {
            static std::atomic<std::uint64_t> n{0};
            return ++n;
        }
    };
    PlatformId id_;
};

} // namespace sw::kpu::program::platform
