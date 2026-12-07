// ============================================================================
// include/sw/kpu/program/csp/vocabulary.hpp
// The CSP vocabulary both program forms share: the process kinds, the channels a tile moves on (DRAM, L3, L2, the
// fabric), an epilogue's places, and the vector-unit operations (VeOp) a deployment's units declare. It came out of
// the flat program's IR (csp_program.hpp) when the flat format retired (the one-format migration, M6-2).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/tile_program.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace sw::kpu::program::csp {

inline constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

enum class ProcessKind : std::uint8_t { Dma, BlockMover, Streamer, Compute };

inline const char* to_string(ProcessKind k) {
    switch (k) {
        case ProcessKind::Dma:        return "dma";
        case ProcessKind::BlockMover: return "bm";
        case ProcessKind::Streamer:   return "str";
        case ProcessKind::Compute:    return "cf";
    }
    return "?";
}

// Level-1 channels, in their index order in CspProgram::channels.
enum class Chan : std::uint8_t { Dram, L3, L2, Cf };
inline constexpr std::size_t kChannels = 4;

inline const char* to_string(Chan c) {
    switch (c) {
        case Chan::Dram: return "dram";
        case Chan::L3:   return "l3";
        case Chan::L2:   return "l2";
        case Chan::Cf:   return "cf";
    }
    return "?";
}

// A tile context (docs/plans/csp-language.md §3.4): transforms bound to a tile as it crosses a
// boundary, each at the place it runs. A result leaves the fabric through `fabric` (on the
// accumulator, before the Drain), `combiner` (the Combiner on the L1 -> L2 result path,
// docs/01-architecture/combiner.md) and `bm.egress` (the BlockMover's L2 -> L3 writeback), in
// that order. `bm.ingress` (L3 -> L2) is an operand's way in. `str.drain` is the Combiner's
// name before #429, accepted as a deprecated alias for one release.
enum class Place : std::uint8_t { Fabric, Combiner, BmEgress, BmIngress };

inline const char* to_string(Place p) {
    switch (p) {
        case Place::Fabric:    return "fabric";
        case Place::Combiner:  return "combiner";
        case Place::BmEgress:  return "bm.egress";
        case Place::BmIngress: return "bm.ingress";
    }
    return "?";
}

inline bool parse_place(const std::string& s, Place& out) {
    for (Place p : {Place::Fabric, Place::Combiner, Place::BmEgress, Place::BmIngress})
        if (s == to_string(p)) { out = p; return true; }
    if (s == "str.drain") { out = Place::Combiner; return true; }   // deprecated (#429)
    return false;
}

// A vector operation: the epilogue (decision Q4). add takes a vector tile, broadcast down the
// rows; relu, gelu, silu and atan are the activations; mxint8 and mxfp8 are the block-format
// conversions into the OCP Microscaling formats (#427; numeric::block_convert), the last of a
// result's operations (the Combiner's order: bias, scale, activation, format).
// scale(m, shift) is the requantization (#427): an accumulator's values into its tensor's type,
// round(x * m / 2^shift), ties to even, saturated (numeric::requantize).
// Init is not written in a program: the walker puts it first on an L2 accumulator's first merge,
// `acc .. in l2 init X` (#427): the Combiner adds X, read from L3, to the merged partial.
enum class VeOp : std::uint8_t { Add, Relu, Gelu, Silu, Atan, MxInt8, MxFp8, Scale, Init };
inline constexpr std::size_t kVeOps = 8;

// A block-format conversion: its format's name (numeric.hpp); else empty.
inline const char* block_format_of(VeOp v) {
    return v == VeOp::MxInt8 ? "mxint8" : v == VeOp::MxFp8 ? "mxfp8" : "";
}
inline bool is_block_format(VeOp v) { return v == VeOp::MxInt8 || v == VeOp::MxFp8; }

inline const char* to_string(VeOp v) {
    switch (v) {
        case VeOp::Add:  return "add";
        case VeOp::Relu: return "relu";
        case VeOp::Gelu: return "gelu";
        case VeOp::Silu: return "silu";
        case VeOp::Atan: return "atan";
        case VeOp::MxInt8: return "mxint8";
        case VeOp::MxFp8: return "mxfp8";
        case VeOp::Scale: return "scale";
        case VeOp::Init: return "init";
    }
    return "?";
}

inline bool parse_veop(const std::string& s, VeOp& out) {
    for (VeOp v : {VeOp::Add, VeOp::Relu, VeOp::Gelu, VeOp::Silu, VeOp::Atan, VeOp::MxInt8, VeOp::MxFp8, VeOp::Scale})
        if (s == to_string(v)) { out = v; return true; }
    return false;
}

// The activation an op is, for an op that is one.
inline ActivationFn activation_of(VeOp v) {
    switch (v) {
        case VeOp::Gelu: return ActivationFn::Gelu;
        case VeOp::Silu: return ActivationFn::Silu;
        case VeOp::Atan: return ActivationFn::Atan;
        default:         return ActivationFn::Relu;
    }
}

}  // namespace sw::kpu::program::csp
