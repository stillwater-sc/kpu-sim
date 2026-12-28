#pragma once
// ============================================================================
// include/sw/kpu/cycle/mesh/mesh_beat.hpp
// What crosses the DMM mesh's one-hop links on the cycle core (#618, step 1;
// docs/plans/noc-rework-mesh-periphery.md §3.1).
//
// A tile crosses a link as 64-byte beats, one a cycle per link. A beat names its destination: the
// node and the L3 slot the program's channel owns there. It never names a route. A link's receiver
// is its neighbour, and that neighbour's receive port writes the beat into the named slot. Further
// travel is a send mover's CSP at that node, which the program states. When flits arrive (the
// coverage report's "When the NoC moves to flits"), a router can stand in front of the receive ports
// without changing what a beat says.
//
// Every beat of a tile carries the tile's size and the reads its residency will take (`reads n`, as
// the program's filling write states it), so the receiver knows when the tile is complete and when
// its slot is free again.
//
// A slot's CREDIT is a MeshCredit, on the credit link of the same adjacency, reversed: from the slot's
// node back to its one producer, once the residency's last read is done. Credits never ride the data
// link.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/cause.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace sw::kpu::cycle {

inline constexpr std::uint32_t kMeshBeatBytes = 64;   // mesh_noc.link_bytes_per_cycle

struct MeshBeat {
    std::uint64_t id = 0;            // unique per sender, for the trace
    std::uint32_t node = 0;          // the destination node: a link checks it is its receiver's
    std::uint32_t slot = 0;          // the L3 slot the program's channel owns at that node
    std::uint64_t tile = 0;          // the tile it belongs to: the tag the receiver matches
    std::uint32_t offset = 0;        // into the tile, a multiple of kMeshBeatBytes
    std::uint32_t tile_bytes = 0;    // the whole tile's size
    std::uint32_t reads = 0;         // the reads its residency takes before the slot is free
    std::uint32_t source = 0;        // its sender's id, echoed in the slot's credit: on the periphery,
                                     // the DMA engine the credit ring takes the credit back to
    std::vector<std::uint8_t> bytes; // at most kMeshBeatBytes of them
    // A Store's beat, from an edge node to the DMA engine that writes it to DRAM: the periphery takes
    // it to that engine, not to a slot (#618 step 4). None: a beat for `node`'s slot.
    std::optional<std::uint32_t> engine = std::nullopt;
    // The item that sent it, naming its node (cause.hpp; #1023 step 3c): a send, a DMA engine's Load, or the drain's
    // Writeback. The slot it fills keeps it as the residency's producer.
    EventRef by{};
};

struct MeshCredit {
    std::uint64_t id = 0;
    std::uint32_t slot = 0;          // the slot, at the credit link's sender, that is free again
    std::uint32_t to = 0;            // the slot's producer: the source of the beats that filled it
    EventRef by{};                   // the residency's last reader, naming its node (cause.hpp; #1023 step 3c)
};

}  // namespace sw::kpu::cycle
