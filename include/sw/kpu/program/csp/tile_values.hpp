// ============================================================================
// include/sw/kpu/program/csp/tile_values.hpp
// A tile's values out of an operand and back (row-major within the tile, its edge tiles partial), and the error an
// L-B run reports. csp 2's L-B, its records and the mesh machine's check use them; they came out of the flat L-B
// (behavioral.hpp) when the flat format retired (the one-format migration, M6-2).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/tile_program.hpp>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace sw::kpu::program::csp {

class BehavioralError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Tile (ti, tj) of an operand, row-major.
inline std::vector<float> extract_tile(const TensorOperand& op, Dim ti, Dim tj) {
    std::vector<float> v;
    for (Dim r = op.row_begin(ti); r < op.row_end(ti); ++r)
        for (Dim c = op.col_begin(tj); c < op.col_end(tj); ++c) v.push_back(op.at(r, c));
    return v;
}

// Tile (ti, tj) of an operand set from v, row-major; v holds the tile's elements.
inline void insert_tile(TensorOperand& op, Dim ti, Dim tj, const std::vector<float>& v) {
    std::size_t n = 0;
    for (Dim r = op.row_begin(ti); r < op.row_end(ti); ++r)
        for (Dim c = op.col_begin(tj); c < op.col_end(tj); ++c) op.at(r, c) = v.at(n++);
}

}  // namespace sw::kpu::program::csp
