#pragma once
// ============================================================================
// include/sw/kpu/program/csp/backdoor.hpp
// The BACKDOOR's read of an L1 station (#284, ADR 0002 §3.4; #962's decision 2a,
// docs/plans/streamer-combiner-instructions.md §3.5): the test harness reads what an L1 lane or a receiving stream
// buffer holds, out of band. No physical path connects the test state space to L1, so:
//   - it is ITS OWN INTERFACE: not a slot read (ActionValues::slot refuses an L1 station), and no level's
//     state-management code routes through it;
//   - NO PROGRAM REACHES IT: csp 2 has no word for it, and nothing in the program layer includes this header;
//   - EVERY USE IS RECORDED: a Log lists each read, so a test (and a rung's sidecar) can say what it observed only
//     through the backdoor. A state checked only this way has not exercised the path that would read it physically.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/action_values.hpp>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::program::csp::backdoor {

// What an L1 station holds: a lane one vector of its tile ("A[0,0] row 3"), a receiver a whole tile.
struct L1Contents {
    std::string name;               // "A[0,0] row 3", "Y[0,0]"
    TileCoord tile;                 // the tile it is (a receiver) or a vector of (a lane)
    std::vector<float> value;       // its words, in the tile's number system
};

// Every backdoor use, in order: the level and the station it read, and what it found.
struct Log {
    std::vector<std::string> uses;
};

// What `station` holds in `values` (L-B's state, or any level's that shares it), or nullopt when it is empty;
// `level` names whose state it is, for the log. A station that is not an L1 one is refused: L3 and L2 are read as
// slots.
inline std::optional<L1Contents> l1(const ActionValues& values, const SlotRef& station, Log& log,
                                    const std::string& level = "L-B") {
    if (station.pool != SlotRef::Pool::L1)
        throw std::invalid_argument("the backdoor reads an L1 station, and " + station.to_string() +
                                    " is a slot: read it as one");
    const auto& live = values.slots();
    const auto it = live.find(station);
    if (it == live.end()) {
        log.uses.push_back(level + ": read " + station.to_string() + ": empty");
        return std::nullopt;
    }
    log.uses.push_back(level + ": read " + station.to_string() + ": " + it->second.tile);
    return L1Contents{it->second.tile, it->second.coord, it->second.value};
}

} // namespace sw::kpu::program::csp::backdoor
