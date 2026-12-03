#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/panel_program.hpp
// What the panel unit executes (docs/plans/lu-at-lca.md §3.4, step 5b): its commands, in the program's order.
//
// A COMMAND reads one square tile of n x n fp32 elements, a row an L2 row, from its slot (a panel Feed of n
// rows in the L2 program), and writes its result, another n x n tile, into another slot (a panel Result of n
// rows). getrf writes a second result, its pivot: n rows of one int32 each, the layout of an n x 1 tile, so its
// drain is an ordinary dense Writeback. The panel unit fires a command when it holds its operand's tile-ready
// token and the credit of each slot it writes (panel_unit.hpp).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/compute/l2_program.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace sw::kpu::cycle {

struct PanelCommand {
    enum class Op : std::uint8_t { Getrf, TrtriL, TrtriU };
    // A tile in an L2 slot.
    struct Tile {
        std::uint32_t slot = 0;
        TileID tile{};
    };
    Op op = Op::Getrf;
    std::uint32_t n = 0;          // the tile's rows and columns
    Tile in;                      // the tile it reads: the diagonal tile (getrf) or its factors (trtri)
    Tile out;                     // the factors, or the inverse
    std::optional<Tile> pivot;    // getrf's second result, and only getrf's
};
using PanelProgram = std::vector<PanelCommand>;

inline const char* to_string(PanelCommand::Op op) {
    switch (op) {
        case PanelCommand::Op::Getrf: return "getrf";
        case PanelCommand::Op::TrtriL: return "trtri_l";
        case PanelCommand::Op::TrtriU: return "trtri_u";
    }
    return "?";
}

}  // namespace sw::kpu::cycle
