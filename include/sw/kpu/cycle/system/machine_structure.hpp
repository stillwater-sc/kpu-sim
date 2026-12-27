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
// And each block that holds values names them, in `resources` (#1023): the component's stations (Component::
// stations: an L3's and an L2's slots, the L1 stream buffers, the Combiner's FIFOs, the PE registers) and each
// link's credits, a queue as deep as its capacity, each with its capacity
// (docs/plans/station-view-and-dependency-flows.md §3.1).
//
// And each of the floorplan's network links names, in `blocks`, the machine's links that carry it: the
// mesh's data and credit links and the periphery's data ring (LinkBase::network). A view draws a
// link's traffic, its link blocks' counts, where the floorplan draws the link.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/platform/floorplan.hpp>

#include <algorithm>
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
        const std::size_t cut = x.block().rfind('/');
        if (cut == std::string::npos || cut == 0 || cut + 1 == x.block().size())
            throw std::invalid_argument("machine_structure: component " + x.name() + "'s block " + x.block() +
                                        " names no parent (<parent>/<label>)");
        add(x.block(), x.block_kind(), x.block().substr(0, cut), x.block().substr(cut + 1), x.domain().name());
    });
    sim.for_each_link([&](const LinkBase& l) {
        const std::string id = link_block(l);
        if (id.empty()) throw std::invalid_argument("machine_structure: link " + l.name() + "'s sender names no block");
        add(id, "link", l.from()->block(), l.name(), l.domain().name());
    });
    // Parents before their children, whatever order the machine visited its components in: a parent's
    // id is a proper prefix of its child's, so it has fewer separators.
    const auto depth = [](const std::string& id) { return std::count(id.begin(), id.end(), '/'); };
    std::stable_sort(added.begin(), added.end(),
                     [&](const pf::StructureBlock& a, const pf::StructureBlock& b) { return depth(a.parent) < depth(b.parent); });
    // The links that carry a network's traffic (LinkBase::network), named on that network's links.
    std::vector<pf::NetworkCarrier> carriers;
    sim.for_each_link([&](const LinkBase& l) {
        if (!l.network().empty() && l.to() && !l.to()->block().empty())
            carriers.push_back({link_block(l), l.network(), l.from()->block(), l.to()->block()});
    });
    // The stations: each component's, and each link's credits.
    std::vector<pf::StructureResource> stations;
    sim.for_each_component([&](const Component& x) {
        for (const Station& s : x.stations()) stations.push_back({x.block(), s.id, s.kind, s.fields});
    });
    sim.for_each_link([&](const LinkBase& l) {
        stations.push_back({link_block(l), "credits", "queue", {{"depth", l.capacity()}}});
    });
    try {
        return pf::structure_with_resources(
            pf::structure_with_carriers(
                pf::structure_with_blocks(record, added, "machine",
                                          "cycle core: " + std::to_string(added.size()) + " blocks added, unplaced"),
                carriers, "carriers"),
            stations, "stations");
    } catch (const pf::FloorplanError& e) {
        throw std::invalid_argument(std::string("machine_structure: ") + e.what());
    }
}

}  // namespace sw::kpu::cycle
