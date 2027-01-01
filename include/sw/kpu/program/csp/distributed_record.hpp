#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_record.hpp
// A mesh program's .dflow version 7 record, the parts every level writes alike, and L-B's own
// record of a run (docs/plans/domain-flow-level2-and-machine-runs.md, step 3).
//
// MeshRecordBuilder: the program (its printed text, the record's own), its operands, the tiles (interned by
// name), and the steps (the program's actions in L-B's executed order, each with its process kind, its node
// and its line in the printed text). A timed level (machine_dflow.hpp) adds its clocks and its events.
//
// behavioral_dflow: L-B's record of a run. Its steps are its events (it writes no events), and it records
// tile values (dflow-v7-level2.md §2.7):
//   - a snapshot after every step, of the tile where the step leaves it: a load, feed, push or drain's in
//     its destination slot, a call's result in its L2 slot (and its second result, getrf's pivot, in its
//     own), a collect's in its L2 slot, a store's in DRAM (a push into a DMA engine's store buffer, and a
//     scatter's rows, take none). The L1 stations take none (#962): a stream leaves one vector, not a tile,
//     and a receiver is a station a snapshot cannot name; the harness reads them through the backdoor;
//   - every operand tile's final value in DRAM, always;
// under a byte cap that keeps the finals first. L-B is the oracle, so its values are the expected ones:
// it writes no expected values.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/tile_values.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/record/dflow_mesh.hpp>
#include <sw/kpu/program/record/domain_flow_record.hpp>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sw::kpu::program::csp {

class MeshRecordBuilder {
public:
    using R = record::DflowMeshRecord;

    MeshRecordBuilder(const DistributedProgram& p, const std::vector<std::size_t>& executed, const std::string& level,
                  const std::string& producer) {
        r_.level = level;
        r_.producer = producer;
        r_.run_id = p.name;
        r_.program_name = p.name;
        r_.program_text = lang::print_distributed(p);
        // Each action's line in THAT text, the record's own (a generated program's actions name none, and a
        // parsed one's name its source file's lines): the printed text, parsed again, lists each process's
        // actions in the process's order, so an action is found by its process and its place in it.
        std::map<std::size_t, std::uint32_t> line_of;
        {
            const DistributedProgram printed = lang::parse_distributed(r_.program_text);
            for (std::size_t i = 0; i < p.processes.size() && i < printed.processes.size(); ++i)
                for (std::size_t j = 0; j < p.processes[i].actions.size() && j < printed.processes[i].actions.size(); ++j)
                    line_of[p.processes[i].actions[j]] =
                        static_cast<std::uint32_t>(printed.actions[printed.processes[i].actions[j]].line);
        }
        for (const MeshOperand& o : p.operands) {
            op_at_[o.name] = static_cast<std::uint32_t>(r_.operands.size());
            r_.operands.push_back({o.name, o.type, o.io, static_cast<std::uint32_t>(o.rows), static_cast<std::uint32_t>(o.cols),
                                   static_cast<std::uint32_t>(o.tile_rows), static_cast<std::uint32_t>(o.tile_cols)});
        }
        for (const MeshProcess& pr : p.processes)
            for (std::size_t ai : pr.actions) owner_[ai] = &pr;
        for (const MeshPreload& pl : p.preloads)   // #1057: the tiles in L3 before the run, the program's declared inputs
            r_.preloads.push_back({tile(pl.tile), static_cast<std::uint32_t>(pl.to.node), pl.to.slot, pl.reads});
        // Into dflow7_processes(): dma, bm, str (a stated stream, #962), cf, cmb (a collect).
        const auto proc_of = [](MeshAction::Kind k) -> std::uint8_t {
            switch (k) {
                case MeshAction::Kind::Load:
                case MeshAction::Kind::Store:   return 0;
                case MeshAction::Kind::Push:
                case MeshAction::Kind::Feed:
                case MeshAction::Kind::Drain:   return 1;
                case MeshAction::Kind::Stream:  return 2;
                case MeshAction::Kind::Call:    return 3;
                case MeshAction::Kind::Collect: return 4;
            }
            return 1;
        };
        for (std::size_t ai : executed) {
            const MeshAction& a = p.actions.at(ai);
            step_of_[ai] = r_.steps.size();
            r_.steps.push_back({static_cast<std::uint8_t>(a.kind), proc_of(a.kind), static_cast<std::uint32_t>(owner_.at(ai)->id.node),
                                a.tile.operand.empty() ? R::kNone32 : tile(a.tile), line_of.count(ai) ? line_of.at(ai) : 0u});
        }
    }

    R& record() { return r_; }
    // A tile's index in the record, interned on first use.
    std::uint32_t tile(const TileCoord& t) {
        const auto [it, fresh] = tile_at_.emplace(t.to_string(), static_cast<std::uint32_t>(r_.tiles.size()));
        if (fresh) r_.tiles.push_back({op_at_.at(t.operand), static_cast<std::uint32_t>(t.ti), static_cast<std::uint32_t>(t.tj)});
        return it->second;
    }
    std::uint64_t step_of(std::size_t action) const { return step_of_.at(action); }
    const MeshProcess& owner(std::size_t action) const { return *owner_.at(action); }

private:
    R r_;
    std::map<std::string, std::uint32_t> op_at_, tile_at_;
    std::map<std::size_t, const MeshProcess*> owner_;
    std::map<std::size_t, std::uint64_t> step_of_;
};

// L-B's record of a run of `p` from `inputs`, with its tile values, under `cap_bytes` (finals first; a
// snapshot the cap refuses, and every one after it, is left out, and the record says from which step).
inline record::DflowMeshRecord behavioral_dflow(const DistributedProgram& p, const TileProgram& inputs,
                                                  const std::string& producer, std::uint64_t cap_bytes = 64ull << 20) {
    using R = record::DflowMeshRecord;
    struct Left {
        std::uint64_t step;
        TileCoord tile;
        std::uint8_t layer;
        std::uint32_t node, slot;
        std::vector<float> value;
    };
    // The elements' bytes, by the operand's number system (dflow_element_bytes), to keep under the cap.
    const auto bytes = [&](const TileCoord& t, std::size_t n) {
        return static_cast<std::uint64_t>(n) * record::dflow_element_bytes(p.operand(t.operand)->type);
    };
    const auto shape = [&](const TileCoord& t) {
        const MeshOperand& o = *p.operand(t.operand);
        const Dim rows = std::min<Dim>(o.tile_rows, o.rows - t.ti * o.tile_rows);
        const Dim cols = o.is_vector ? 1 : std::min<Dim>(o.tile_cols, o.cols - t.tj * o.tile_cols);
        return std::make_pair(static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols));
    };
    // The finals' budget, reserved before the run: every operand tile but a temp one is recorded, so the
    // steps' snapshots get what is left, and stop at the first the cap refuses (none is held past it).
    std::uint64_t finals = 0;
    for (const MeshOperand& o : p.operands) {
        if (o.io == "temp") continue;
        for (Dim ti = 0; ti < o.tile_grid_rows(); ++ti)
            for (Dim tj = 0; tj < o.tile_grid_cols(); ++tj) {
                const TileCoord t{o.name, ti, tj};
                const auto [rows, cols] = shape(t);
                finals += bytes(t, std::size_t(rows) * cols);
            }
    }
    const std::uint64_t room = cap_bytes > finals ? cap_bytes - finals : 0;
    std::uint64_t kept = 0;
    std::optional<std::uint64_t> cut_at;
    std::vector<Left> left;
    DistributedBehavioral lb;
    std::uint64_t step = 0;
    lb.observe([&](std::size_t, const DistributedBehavioral::Leaves& left_by_step) {
        for (const DistributedBehavioral::Left& snap : left_by_step) {
            if (cut_at) break;
            const auto* at = &snap;
            const std::uint64_t n = bytes(at->tile, at->value.size());
            if (kept + n > room) {
                cut_at = step;   // this snapshot and every one after it are left out
            } else {
                const auto layer = [](const std::string& l) {
                    const auto& v = record::dflow7_layers();
                    for (std::size_t i = 0; i < v.size(); ++i)
                        if (v[i] == l) return static_cast<std::uint8_t>(i);
                    return R::kNone8;
                };
                kept += n;
                left.push_back({step, at->tile, layer(at->layer), at->node, at->slot, at->value});
            }
        }
        ++step;
    });
    lb.run(p, inputs);
    MeshRecordBuilder b(p, lb.executed(), "L-B", producer);
    R& r = b.record();
    r.values = true;
    r.values_cut_at = cut_at;
    const auto add = [&](std::uint64_t at, const TileCoord& t, std::uint8_t layer, std::uint32_t node, std::uint32_t slot,
                         const std::vector<float>& v) {
        const auto [rows, cols] = shape(t);
        R::Snapshot s;
        s.step = at;
        s.tile = b.tile(t);
        s.rows = rows;
        s.cols = cols;
        s.layer = layer;
        s.node = node;
        s.slot = slot;
        s.first = r.elements.size();
        r.elements.insert(r.elements.end(), v.begin(), v.end());
        r.snapshots.push_back(s);
    };
    // Finals first: every operand tile, in DRAM at the end (a temp operand lives only in the nodes: none).
    const std::uint8_t dram = 0;
    for (const MeshOperand& o : p.operands) {
        if (o.io == "temp") continue;
        for (Dim ti = 0; ti < o.tile_grid_rows(); ++ti)
            for (Dim tj = 0; tj < o.tile_grid_cols(); ++tj) {
                const TileCoord t{o.name, ti, tj};
                add(R::kNone64, t, dram, R::kNone32, R::kNone32,
                    extract_tile(lb.result().operand(o.name), ti, tj));
            }
    }
    for (const Left& x : left) add(x.step, x.tile, x.layer, x.node, x.slot, x.value);
    return r;
}

}  // namespace sw::kpu::program::csp
