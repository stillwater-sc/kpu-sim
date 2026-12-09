// ============================================================================
// include/sw/kpu/program/tile_program.hpp
// tile-op layer's tile sequence program — the device-independent "outer loop" of a tiled
// linear-algebra operator.
//
// This is the *portable program* layer (D6, docs/plans/kpu-program-model.md):
// the ordered sequence of tiles pushed into / drained from the fabric's logical
// ports plus the tile-level compute over them. It carries NO engine/bank ids and
// NO stream/timing information — those belong to L1 (stream signatures) and the
// driver JIT (data-path config). Because processing the tile sequence with the
// operator's tile-level compute produces the correct numeric result, the tile-op layer alone is
// a *pure functional reference* (see tile_program_reference.hpp).
//
// L3 placement is the exception to "no bank ids" (ADR 0004 §5; docs/plans/l3-placement-at-lb.md
// §3.5): placement is behavior, decided once by the program's walker, so a trace records every L3
// transaction with its address (opset 1.2: the L3_* ops). The replay checks it; the analyses of
// the compute schedule (dependencies, characterization) skip those ops.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <sw/kpu/program/numeric.hpp>

namespace sw::kpu::program {

// Logical dimension / index / tile-count. Device-independent.
using Dim = std::uint32_t;

// ============================================================================
// TensorOperand — a logical 2D tensor partitioned into a grid of tiles.
//
// Holds the full row-major value buffer used by the functional reference. The
// tiling defines the *outer loop* structure (which tiles the program sequences);
// trailing tiles that do not divide evenly are clamped to the operand extent.
// ============================================================================
struct TensorOperand {
    std::string name;                 // "A", "B", "C", "L", "U", ...
    Dim rows = 0, cols = 0;           // logical shape
    Dim tile_rows = 0, tile_cols = 0; // tile shape
    std::vector<float> values;        // rows*cols, row-major (0-initialized): 32-bit words
    // The number system the elements are in (numeric.hpp; docs/plans/typed-value-path.md): fp32,
    // the default, stores the floats themselves; any other stores each element's Universal bit
    // pattern in its 4 bytes -- read it through word()/value(), never as a float.
    std::string type = numeric::kFp32;
    // The number system the operand is computed in, when it is not `type` (#427): a gemm's result
    // accumulates in it -- `tensor C int8 ... acc int32` -- and the Combiner's `scale` stage
    // requantizes each tile into `type` on its way to memory. Until then the tile's words hold
    // accumulator values; after it, `type` values. Empty: the operand computes in `type`.
    std::string acc;
    const std::string& acc_type() const { return acc.empty() ? type : acc; }

    TensorOperand() = default;
    TensorOperand(std::string n, Dim r, Dim c, Dim tr, Dim tc)
        : name(std::move(n)), rows(r), cols(c), tile_rows(tr), tile_cols(tc),
          values(static_cast<std::size_t>(r) * c, 0.0f) {}

    Dim n_tile_rows() const { return tile_rows ? (rows + tile_rows - 1) / tile_rows : 0; }
    Dim n_tile_cols() const { return tile_cols ? (cols + tile_cols - 1) / tile_cols : 0; }

    // Row-major element access.
    float& at(Dim r, Dim c) { return values[static_cast<std::size_t>(r) * cols + c]; }
    float  at(Dim r, Dim c) const { return values[static_cast<std::size_t>(r) * cols + c]; }

    // An element's word, and its value decoded in the operand's number system.
    bool fp32() const { return type == numeric::kFp32; }
    // memcpy, never through a float: a word may be any bit pattern, NaN-shaped ones included.
    numeric::Word word(Dim r, Dim c) const {
        numeric::Word w;
        std::memcpy(&w, &values[static_cast<std::size_t>(r) * cols + c], sizeof w);
        return w;
    }
    void set_word(Dim r, Dim c, numeric::Word w) {
        std::memcpy(&values[static_cast<std::size_t>(r) * cols + c], &w, sizeof w);
    }
    double value(Dim r, Dim c) const { return fp32() ? double(at(r, c)) : numeric::decode(type, word(r, c)); }
    void set_value(Dim r, Dim c, double v) {
        if (fp32()) at(r, c) = static_cast<float>(v);
        else set_word(r, c, numeric::encode(type, v));
    }

    // Half-open tile extents, clamped for trailing tiles.
    Dim row_begin(Dim ti) const { return ti * tile_rows; }
    Dim row_end(Dim ti)   const { return std::min(rows, (ti + 1) * tile_rows); }
    Dim col_begin(Dim tj) const { return tj * tile_cols; }
    Dim col_end(Dim tj)   const { return std::min(cols, (tj + 1) * tile_cols); }
};

// ============================================================================
// TileCoord — names a tile within an operand (operand, tile-row, tile-col).
// Deliberately string-keyed on the operand so the representation is not tied to
// a fixed A/B/C matrix enum and can express any linear-algebra operator.
// ============================================================================
struct TileCoord {
    std::string operand;
    Dim ti = 0, tj = 0;
    std::string to_string() const {
        return operand + "[" + std::to_string(ti) + "," + std::to_string(tj) + "]";
    }
};

// A tile's KEY, "A#0#1": how the tile-flow record, the orchestration ABI and KpuDevice name a
// tile. Not TileCoord::to_string(): that is for humans and uses "A[0,1]". The two have
// different jobs, so they are allowed to differ -- but each has exactly one definition, because
// a caller copying the format is the "two spellings drift" failure waiting to happen.
inline std::string tile_key(const TileCoord& c) {
    return c.operand + "#" + std::to_string(c.ti) + "#" + std::to_string(c.tj);
}

// Logical fabric port direction (no engine/bank id — that is JIT output).
enum class PortKind { Input, Output };

// ----------------------------------------------------------------------------
// TileOpKind — the tile-level compute kinds the tile-op layer expresses. These are opaque,
// device-independent kernels; the tile *sequence* over them is the program.
// Grows as more operators are covered.
// ----------------------------------------------------------------------------
// The tile-kernel names follow the PLASMA tile-algorithm API (GETRF/LASWP/TRSM/
// GEMM), one op per tile, so multi-tile linear algebra is an explicit DAG of tile
// kernels with complete per-op tile I/O (§3a of docs/plans/kpu-program-model.md;
// catalog + HW requirements in docs/plans/plasma-tile-algorithms.md).
// Where a residency lives in L3 (ADR 0004 §5): the module, the tile-sized slot within it, and the
// slot's bank. The program states it (a csp 2 slot of an L3 module); every level executes it.
struct L3Address {
    std::uint32_t l3_tile = 0;          // the L3 module (always 0 on the flat machine; a mesh program's owner)
    std::uint32_t slot = 0;             // the tile-sized buffer within the module
    std::uint32_t bank = 0;             // slot % banks (interleaved; plan Q4)

    std::string to_string() const {
        return "l3[" + std::to_string(l3_tile) + "]:" + std::to_string(slot) + "/b" + std::to_string(bank);
    }
};

inline bool operator==(const L3Address& a, const L3Address& b) {
    return a.l3_tile == b.l3_tile && a.slot == b.slot && a.bank == b.bank;
}

// Where a staged tile lives in L2 (docs/plans/l2-reuse-and-fabric-pipeline-view.md §3.2): the
// compute tile whose L2 it is, and the tile-sized slot within it. The walker allocates it when a
// `stage` block opens; every level executes it, as it does an L3Address.
struct L2Address {
    std::uint32_t cf = 0;               // the compute tile (always 0 on the flat machine)
    std::uint32_t slot = 0;             // the tile-sized buffer within its L2

    std::string to_string() const { return "l2[" + std::to_string(cf) + "]:" + std::to_string(slot); }
};

inline bool operator==(const L2Address& a, const L2Address& b) { return a.cf == b.cf && a.slot == b.slot; }

enum class TileOpKind {
    Feed,           // inject an input tile into a logical port (structural; L1 attaches streams)
    Drain,          // extract a result tile from a logical port (structural)
    MatMulAccum,    // GEMM: out += alpha * (A_tile . B_tile) — the fabric MAC; LU trailing update (alpha=-1)
    LuDiagFactor,   // GETRF: factor the diagonal tile in place with within-tile partial pivoting -> L\U + pivots
    PivotApply,     // LASWP: replay the diagonal tile's row swaps onto another tile in the same row-block
    TrsmLowerLeft,  // TRSM: X := unit-lower(A[k,k])^{-1} . X   (U row-panel: U[k,j] = L_kk^{-1} A[k,j])
    TrsmUpperRight, // TRSM: X := X . upper(A[k,k])^{-1}        (L col-panel: L[i,k] = A[i,k] U_kk^{-1})
    BiasAdd,        // epilogue: Y[r, c] += b[c] -- a vector tile broadcast down Y's rows (opset 1.1)
    Activation,     // epilogue: Y := act(Y), elementwise; act = relu | gelu | silu | atan (opset 1.1)
    // The L3 transactions (opset 1.2), one per CSP action on a residency, each naming its tile and
    // its L3 address. They move no values the reference computes with: they record placement.
    L3Load,         // dram -> the slot (opens a residency)
    L3Store,        // the slot -> dram (reads it)
    L3Move,         // the slot -> l2, toward the fabric (reads it)
    L3Writeback,    // l2 -> the slot: a result (opens a residency, or rewrites its own)
    L3Release,      // frees the slot
    L3Inherit,      // the tile arrives resident in the slot, from the operator before (opens)
    L3Retain,       // the slot, and its tile, outlive the program
    // The L2 transactions (opset 1.3): a `stage` block's copy of a tile into an L2 slot, which the
    // calls inside the block feed from, and the block's end, which frees the slot (the credit
    // returns upstream). Like the L3 ones, they record placement and compute nothing.
    L2Stage,        // l3 -> the L2 slot (opens a staging)
    L2Release,      // frees the L2 slot
    // An accumulator's initial value (opset 1.4; docs/plans/accumulator-init-stream.md): Y := X for
    // a tensor tile X tiled as Y, Y[r, c] := b[c] for a vector tile (a bias row, broadcast down Y's
    // rows), or Y := 0 with no input (a clear). outputs = {Y}; inputs = {} or {X}. The value enters
    // the fabric as one more edge stream, before the accumulator's first MatMulAccum.
    AccInit,
    // A partial merged by the Combiner (opset 1.5; #429, #430): P := alpha * (A . B), computed from
    // zero in the fabric, then Y := P (merge overwrite: the first K block) or Y := Y + P (merge
    // accumulate), in Y's number system. The weight- and input-stationary schedules reduce across
    // K blocks this way: Y's partial lives in an L2 slot and the Combiner merges each block into
    // it (docs/01-architecture/combiner.md). inputs = {A, B}; outputs = {Y}; `overwrite`.
    MatMulMerge,
    // A block-format conversion (opset 1.6; #427): Y's elements, in runs of 32 row-major, quantized
    // to an OCP Microscaling format and read back (numeric::block_convert) -- the values the
    // format represents. The Combiner's last fused operation. outputs = {Y}; `format`.
    BlockConvert,
    // Requantization (opset 1.7; #427): Y's words, accumulator values (TensorOperand::acc), into
    // Y's type -- round(x * m / 2^shift), ties to even, saturated (numeric::requantize). The
    // Combiner's scale stage. outputs = {Y}; `scale_m`, `scale_shift`.
    Requant,
    // Per-channel requantization (opset 1.9; #427): as REQUANT, with each column c's multiplier and
    // shift read from two int32 vector tiles as wide as Y's: round(x * m[c] / 2^s[c]). inputs =
    // {m's tile, s's tile}, outputs = {Y}. A new op rather than inputs on REQUANT: a 1.8 reader
    // would drop them and scale by REQUANT's defaults; this one it refuses by name.
    RequantChannels,
    // An L2 accumulator's init (opset 1.10; #427): the Combiner adds X to the first merge's
    // partial, Y += X -- X a tile tiled as Y, or a vector broadcast down Y's rows -- in Y's
    // accumulator type. inputs = {X}, outputs = {Y}.
    MergeInit,
};

// An L3 transaction: carries an L3 address and one tile (outputs[0]); computes nothing.
inline bool is_l3(TileOpKind k) {
    switch (k) {
        case TileOpKind::L3Load:
        case TileOpKind::L3Store:
        case TileOpKind::L3Move:
        case TileOpKind::L3Writeback:
        case TileOpKind::L3Release:
        case TileOpKind::L3Inherit:
        case TileOpKind::L3Retain:
            return true;
        default:
            return false;
    }
}

inline const char* to_string(TileOpKind k) {
    switch (k) {
        case TileOpKind::Feed:           return "FEED";
        case TileOpKind::Drain:          return "DRAIN";
        case TileOpKind::MatMulAccum:    return "MATMUL_ACCUM";    // GEMM
        case TileOpKind::LuDiagFactor:   return "LU_DIAG_FACTOR";  // GETRF
        case TileOpKind::PivotApply:     return "PIVOT_APPLY";     // LASWP
        case TileOpKind::TrsmLowerLeft:  return "TRSM_LOWER_LEFT";
        case TileOpKind::TrsmUpperRight: return "TRSM_UPPER_RIGHT";
        case TileOpKind::BiasAdd:        return "BIAS_ADD";
        case TileOpKind::Activation:     return "ACTIVATION";
        case TileOpKind::L3Load:         return "L3_LOAD";
        case TileOpKind::L3Store:        return "L3_STORE";
        case TileOpKind::L3Move:         return "L3_MOVE";
        case TileOpKind::L3Writeback:    return "L3_WRITEBACK";
        case TileOpKind::L3Release:      return "L3_RELEASE";
        case TileOpKind::L3Inherit:      return "L3_INHERIT";
        case TileOpKind::L3Retain:       return "L3_RETAIN";
        case TileOpKind::L2Stage:        return "L2_STAGE";
        case TileOpKind::L2Release:      return "L2_RELEASE";
        case TileOpKind::AccInit:        return "ACC_INIT";
        case TileOpKind::MatMulMerge:    return "MATMUL_MERGE";
        case TileOpKind::BlockConvert:   return "BLOCK_CONVERT";
        case TileOpKind::Requant:        return "REQUANT";
        case TileOpKind::RequantChannels: return "REQUANT_CHANNELS";
        case TileOpKind::MergeInit:      return "MERGE_INIT";
    }
    return "?";
}

// An L2 transaction: carries an L2 address and one tile (outputs[0]); computes nothing.
inline bool is_l2(TileOpKind k) { return k == TileOpKind::L2Stage || k == TileOpKind::L2Release; }

// The elementwise functions an Activation applies (the linear operator's epilogue,
// docs/plans/csp-language.md step 2). atan needs a transcendental unit (an SFU) that a machine
// may have at some sites and not others: it is the language's placement test case.
enum class ActivationFn : std::uint8_t { Relu, Gelu, Silu, Atan };

inline const char* to_string(ActivationFn f) {
    switch (f) {
        case ActivationFn::Relu: return "relu";
        case ActivationFn::Gelu: return "gelu";
        case ActivationFn::Silu: return "silu";
        case ActivationFn::Atan: return "atan";
    }
    return "?";
}

// The function named `s`, or false.
inline bool parse_activation(const std::string& s, ActivationFn& out) {
    for (ActivationFn f : {ActivationFn::Relu, ActivationFn::Gelu, ActivationFn::Silu, ActivationFn::Atan})
        if (s == to_string(f)) { out = f; return true; }
    return false;
}

// ----------------------------------------------------------------------------
// TileOp — one step of the outer loop.
// ----------------------------------------------------------------------------
struct TileOp {
    TileOpKind kind;
    std::vector<TileCoord> inputs;   // tiles read
    std::vector<TileCoord> outputs;  // tiles written (in place for the LA kernels)

    // MatMulAccum: out += alpha * (A . B). alpha = -1 gives the LU trailing update.
    float alpha = 1.0f;

    // MatMulMerge: the Combiner's merge of the partial into Y -- overwrite (Y := P, the first K
    // block) or accumulate (Y := Y + P).
    bool overwrite = false;

    // BlockConvert: the block format (numeric.hpp: mxint8, mxfp8).
    std::string format;

    // Requant: the multiplier and the right shift.
    std::int64_t scale_m = 1;
    int scale_shift = 0;

    // Feed/Drain: which logical port the tile streams through.
    PortKind port_kind = PortKind::Input;
    std::string port;

    // LU pivot dataflow: LuPanelFactor *writes* this slot, PivotApply *reads* it.
    // This is the data-dependent control matmul does not have — a pivot decision
    // in one tile op flowing to row swaps in trailing tiles.
    int pivot_slot = -1;

    // Activation: the function applied.
    ActivationFn act = ActivationFn::Relu;

    // An L3 transaction (is_l3): the slot it writes, reads or frees. Its tile is outputs[0].
    L3Address l3;
    // An L2 transaction (is_l2): the slot it writes or frees. Its tile is outputs[0].
    L2Address l2;

    std::string label;               // human-readable note for disassembly
};

// ============================================================================
// TileProgram — an ordered list of TileOps over a registry of tiled operands.
// Device-independent: parameterized purely by shapes + tiling.
// ============================================================================
class TileProgram {
public:
    explicit TileProgram(std::string name = "") : name_(std::move(name)) {}

    const std::string& name() const { return name_; }

    // ---- operands -----------------------------------------------------------
    TensorOperand& add_operand(TensorOperand op) {
        const std::string key = op.name;
        auto [it, inserted] = operands_.emplace(key, std::move(op));
        if (!inserted) throw std::invalid_argument("TileProgram: duplicate operand '" + key + "'");
        order_.push_back(key);
        return it->second;
    }
    bool has_operand(const std::string& n) const { return operands_.count(n) != 0; }
    TensorOperand& operand(const std::string& n) {
        auto it = operands_.find(n);
        if (it == operands_.end()) throw std::invalid_argument("TileProgram: no operand '" + n + "'");
        return it->second;
    }
    const TensorOperand& operand(const std::string& n) const {
        auto it = operands_.find(n);
        if (it == operands_.end()) throw std::invalid_argument("TileProgram: no operand '" + n + "'");
        return it->second;
    }
    const std::vector<std::string>& operand_order() const { return order_; }

    // ---- ops ----------------------------------------------------------------
    void push(TileOp op) { ops_.push_back(std::move(op)); }
    const std::vector<TileOp>& ops() const { return ops_; }
    std::vector<TileOp>& ops() { return ops_; }

    std::size_t count(TileOpKind k) const {
        std::size_t n = 0;
        for (const auto& op : ops_) if (op.kind == k) ++n;
        return n;
    }

    // Human-readable listing of the tile sequence (foreshadows the L1/JIT
    // disassembler; useful for tests and demos).
    std::string disassemble() const;

private:
    std::string name_;
    std::map<std::string, TensorOperand> operands_;
    std::vector<std::string> order_;   // operand declaration order (stable listing)
    std::vector<TileOp> ops_;
};

// ---- disassembly -----------------------------------------------------------
inline std::string TileProgram::disassemble() const {
    std::string s = "TileProgram \"" + name_ + "\"\n";
    s += "  operands:\n";
    for (const auto& key : order_) {
        const auto& op = operands_.at(key);
        s += "    " + op.name + " : " + std::to_string(op.rows) + "x" + std::to_string(op.cols) +
             " tiled " + std::to_string(op.tile_rows) + "x" + std::to_string(op.tile_cols) +
             " (" + std::to_string(op.n_tile_rows()) + "x" + std::to_string(op.n_tile_cols()) + " tiles)\n";
    }
    s += "  ops (" + std::to_string(ops_.size()) + "):\n";
    std::size_t idx = 0;
    for (const auto& op : ops_) {
        s += "    " + std::to_string(idx++) + ": " + to_string(op.kind);
        if (is_l3(op.kind)) {
            s += " " + (op.outputs.empty() ? std::string("?") : op.outputs[0].to_string()) + " @ " + op.l3.to_string();
        } else if (op.kind == TileOpKind::Feed || op.kind == TileOpKind::Drain) {
            s += " " + (op.inputs.empty() ? (op.outputs.empty() ? std::string("?")
                                                                : op.outputs[0].to_string())
                                          : op.inputs[0].to_string());
            s += (op.port_kind == PortKind::Input ? " -> in:" : " -> out:") + op.port;
        } else {
            if (!op.outputs.empty()) s += " " + op.outputs[0].to_string();
            if (!op.inputs.empty()) {
                s += " <-";
                for (const auto& in : op.inputs) s += " " + in.to_string();
            }
            if ((op.kind == TileOpKind::MatMulAccum || op.kind == TileOpKind::MatMulMerge) && op.alpha != 1.0f)
                s += " (alpha=" + std::to_string(op.alpha) + ")";
            if (op.kind == TileOpKind::MatMulMerge) s += op.overwrite ? " (merge overwrite)" : " (merge accumulate)";
            if (op.kind == TileOpKind::BlockConvert) s += " (" + op.format + ")";
            if (op.kind == TileOpKind::Requant)
                s += " (scale " + std::to_string(op.scale_m) + " >> " + std::to_string(op.scale_shift) + ")";
            if (op.kind == TileOpKind::RequantChannels) s += " (scale per channel)";
            if (op.pivot_slot >= 0) s += " {pivot#" + std::to_string(op.pivot_slot) + "}";
            if (op.kind == TileOpKind::Activation) s += std::string(" (") + to_string(op.act) + ")";
        }
        if (!op.label.empty()) s += "  ; " + op.label;
        s += "\n";
    }
    return s;
}

} // namespace sw::kpu::program
