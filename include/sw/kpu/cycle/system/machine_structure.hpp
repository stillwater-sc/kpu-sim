#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/machine_structure.hpp
// A cycle-core run's structure record (docs/plans/debug-server-hierarchy-views.md §3.1, step 1): the
// machine's block tree, the one key its records and the debug server's views share.
//
// It is the floorplan's record (kpu-floorplan's: generate_floorplan, floorplan_to_structure), plus
// the blocks the cycle core has and the floorplan does not draw: the receive ports, the L3's mover
// ports, the L2, the Streamer, the PE array, the Combiner, each engine's LPDDR5 channel and DMA port,
// the periphery's ring stops, and every link. Those are added unplaced (no rect), under the block
// their id names as its parent; a link's block is `<its sender's block>/link[<its name>]`, of kind
// `link`. A component or link the builder named no block for, or whose block's parent is not in the
// record, is refused, naming it: every row a view draws has its place in the tree.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/platform/floorplan.hpp>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

// A link's block: under its sender's. Empty when its sender names none.
inline std::string link_block(const LinkBase& l) {
    if (!l.from() || l.from()->block().empty()) return {};
    return l.from()->block() + "/link[" + l.name() + "]";
}

// The run's structure record, as JSON text: the device's floorplan record and the machine's blocks.
inline std::string machine_structure(const program::platform::DeploymentSpec& spec, program::Dim device,
                                     const Simulator& sim) {
    namespace pf = program::platform;
    const std::string record = pf::floorplan_to_structure(pf::generate_floorplan(spec, device));
    std::set<std::string> ids;
    for (const pf::StructureBlock& b : pf::structure_blocks(record)) ids.insert(b.id);
    std::vector<pf::StructureBlock> added;
    const auto add = [&](const std::string& id, const std::string& kind, const std::string& parent,
                         const std::string& label, const std::string& domain) {
        if (!ids.insert(id).second) return;   // the floorplan's block, or one added already
        added.push_back({id, kind, parent, label, domain, "cycle core (unplaced)"});
    };
    sim.for_each_component([&](const Component& x) {
        if (x.block().empty()) throw std::invalid_argument("machine_structure: component " + x.name() + " names no block");
        const std::string p = x.block().substr(0, x.block().rfind('/'));
        add(x.block(), x.block_kind(), p, x.block().substr(p.size() + 1), x.domain().name());
    });
    sim.for_each_link([&](const LinkBase& l) {
        const std::string id = link_block(l);
        if (id.empty()) throw std::invalid_argument("machine_structure: link " + l.name() + "'s sender names no block");
        add(id, "link", l.from()->block(), l.name(), l.domain().name());
    });
    try {
        return pf::structure_with_blocks(record, added, "machine",
                                         "cycle core: " + std::to_string(added.size()) + " blocks added, unplaced");
    } catch (const pf::FloorplanError& e) {
        throw std::invalid_argument(std::string("machine_structure: ") + e.what());
    }
}

}  // namespace sw::kpu::cycle
