#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_step.hpp
// Stepping a csp 2 program (ADR 0002 §3.2: "the unit of stepping is the level"):
//
//   L-B   one action a step, in the order L-B executes them (#781). Each step executes its action for real, so a
//         caller reads values forming: a slot fills on the step that loads it, DRAM on the step that stores.
//   L-T2  one resource transaction a step, in the order they start (#283, step 5): a block across one resource.
//         Values take effect as time passes: before a step, every action whose main leg finished by the step's
//         start has run, in the order L-T2's values check runs them (apply_timed: by finish, ties in L-B's order).
//         After the last step, every action has run, so the values are L-T2's, which are L-B's.
//
// L-T1 and L-CA do not step yet; L-CA's protocol events are #625's (R3).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/action_values.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/driver/execution_level.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp {

// Why a timed level's run disagrees with L-B's, as run_mesh() fails it: its schedule's values could not run
// (`failure`), or they ran and differ from L-B's (the first difference). Empty: they agree, bit for bit.
inline std::string disagreement(const std::string& failure, const ActionValues& got, const ActionValues& want) {
    if (!failure.empty()) return failure;
    const std::vector<std::string> d = value_differences(got, want);
    return d.empty() ? std::string() : d.front();
}

// One step of a csp 2 program's walk.
struct MeshStep {
    enum class Kind : std::uint8_t { Action, Transaction };
    Kind kind = Kind::Action;
    std::size_t action = 0;                          // the action it executes, or whose leg the transaction is
    double at = 0.0;                                 // L-T2: the transaction's start, in KPU cycles; L-B models no time
    std::optional<DistributedResource::Timed> txn;   // L-T2: the transaction
    std::vector<std::size_t> applied;                // the actions whose values took effect at this step
};

class MeshStepper {
public:
    virtual ~MeshStepper() = default;
    MeshStepper(const MeshStepper&) = delete;
    MeshStepper& operator=(const MeshStepper&) = delete;

    virtual bool step() = 0;                                  // false when there is nothing left
    const MeshStep& current() const { return cur_; }
    std::size_t position() const { return pos_; }            // steps taken
    std::size_t size() const { return size_; }                // steps in all
    const ActionValues& values() const { return v_; }         // what the steps so far computed
    const DistributedProgram& program() const { return p_; }
    // Where action `k` runs, as its errors name it: "dma[0, 0]: load A[0,0] ...".
    std::string where(std::size_t k) const {
        const auto it = owner_.find(k);
        return it == owner_.end() ? "action " + std::to_string(k) : ActionValues::where(*it->second, p_.actions.at(k));
    }

protected:
    MeshStepper(const DistributedProgram& p, const TileProgram& inputs) : p_(p), inputs_(inputs) {
        for (const MeshProcess& pr : p_.processes)
            for (const std::size_t k : pr.actions) owner_[k] = &pr;
        v_.reset(p_, inputs_);
    }
    void apply(std::size_t k) {
        v_.execute(p_.actions.at(k), where(k));
        cur_.applied.push_back(k);
    }

    const DistributedProgram p_;     // owned: a stepper outlives the caller's copies
    const TileProgram inputs_;
    std::map<std::size_t, const MeshProcess*> owner_;
    ActionValues v_;
    MeshStep cur_;
    std::size_t pos_ = 0, size_ = 0;
};

// L-B: one action a step, executed for real.
class BehavioralMeshStepper final : public MeshStepper {
public:
    BehavioralMeshStepper(const DistributedProgram& p, const TileProgram& inputs) : MeshStepper(p, inputs) {
        DistributedBehavioral lb;   // the order, and a program L-B refuses is refused here, before a step
        lb.run(p_, inputs_);
        order_ = lb.executed();
        size_ = order_.size();
    }
    bool step() override {
        if (pos_ >= size_) return false;
        cur_ = MeshStep{};
        cur_.kind = MeshStep::Kind::Action;
        cur_.action = order_[pos_];
        cur_.at = double(pos_);   // an ordinal: L-B models no time
        apply(cur_.action);
        ++pos_;
        return true;
    }

private:
    std::vector<std::size_t> order_;
};

// L-T2: one resource transaction a step, by start; values as the steps pass each action's finish.
class ResourceMeshStepper final : public MeshStepper {
public:
    ResourceMeshStepper(const DistributedProgram& p, const TileProgram& inputs, const platform::DeviceSpecification& d)
        : MeshStepper(p, inputs) {
        DistributedBehavioral lb;
        lb.run(p_, inputs_);
        DistributedResource lt(d);
        lt.run(p_, inputs_, lb.executed());
        // A run that fails is refused before a step: a schedule its values cannot run in, or values unlike L-B's
        // (CodeRabbit on #874: only the first was refused, so a walk could end on values a run fails).
        if (const std::string why = disagreement(lt.value_failure(), lt.values(), lb.values()); !why.empty())
            throw std::runtime_error("L-T2's run disagrees with L-B's: " + why);
        txns_ = lt.transactions();
        std::stable_sort(txns_.begin(), txns_.end(),
                         [](const DistributedResource::Timed& a, const DistributedResource::Timed& b) { return a.start < b.start; });
        // apply_timed's order of the actions' runs: by their main leg's finish, ties in L-B's order.
        const std::vector<DistributedTransactional::Span> spans = lt.spans(lb.executed());
        for (std::size_t k = 0; k < spans.size(); ++k) runs_.push_back(Run{spans[k].finish, k, spans[k].action});
        std::stable_sort(runs_.begin(), runs_.end(), [](const Run& a, const Run& b) {
            return a.finish != b.finish ? a.finish < b.finish : a.k < b.k;
        });
        size_ = txns_.size();
    }
    bool step() override {
        if (pos_ >= size_) return false;
        cur_ = MeshStep{};
        cur_.kind = MeshStep::Kind::Transaction;
        cur_.txn = txns_[pos_];
        cur_.action = cur_.txn->txn.action;
        cur_.at = cur_.txn->start;
        // What finished by this transaction's start has run; after the last transaction, everything has.
        const bool last = pos_ + 1 == size_;
        while (next_ < runs_.size() && (last || double(runs_[next_].finish) <= cur_.at)) apply(runs_[next_++].action);
        ++pos_;
        return true;
    }

private:
    struct Run {
        DistributedTransactional::Cycle finish = 0;
        std::size_t k = 0, action = 0;
    };
    std::vector<DistributedResource::Timed> txns_;
    std::vector<Run> runs_;
    std::size_t next_ = 0;
};

// The one place that maps a level to a csp 2 stepper.
inline std::unique_ptr<MeshStepper> make_mesh_stepper(driver::ExecutionLevel level, const DistributedProgram& p,
                                                      const TileProgram& inputs, const platform::DeviceSpecification& d) {
    switch (level) {
        case driver::ExecutionLevel::Behavioral:
            return std::make_unique<BehavioralMeshStepper>(p, inputs);
        case driver::ExecutionLevel::ResourceTransactional:
            return std::make_unique<ResourceMeshStepper>(p, inputs, d);
        case driver::ExecutionLevel::BlockSequential:
        case driver::ExecutionLevel::CycleAccurate:
            break;
    }
    throw std::invalid_argument(std::string("stepping a csp 2 program at ") + driver::to_string(level) +
                                " is not implemented: L-B steps an action at a time, and L-T2 a resource transaction"
                                " at a time" +
                                (level == driver::ExecutionLevel::CycleAccurate ? "; L-CA's protocol events are #625" : ""));
}

}  // namespace sw::kpu::program::csp
