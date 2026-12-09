// ============================================================================
// include/sw/kpu/program/tile_kernels.hpp
// The tile-op kernels — the tile-level compute of each TileOpKind, and the
// transient state they carry between ops (pivot slots + row permutation).
//
// These are the SINGLE implementation of tile-op arithmetic. Every driver executes a
// TileProgram by calling apply() per op: TileProgramReference
// (tile_program_reference.hpp) walks ops in program order with no timing — the
// BEHAVIORAL tier and the value oracle — and the L-B stepper applies the same ops
// one at a time. Dependency-respecting orders cannot differ, since each op
// declares its full tile I/O (§3a of docs/plans/kpu-program-model.md) and WAW
// ordering on an output tile preserves accumulation order. See ADR 0001 D3.1.
// (The trace's L-T1 executor, which fired ops in dataflow order under credits, also
// called these kernels; it retired in kpu-run-csp-programs step 4e.)
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#pragma once

#include <sw/kpu/program/tile_program.hpp>

#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program {

// ============================================================================
// TileKernelState — what a kernel leaves behind for a LATER op to read.
//
// This is the data-dependent control matmul does not have: a pivot decision
// taken in one tile op flows to row swaps in trailing tiles. A driver must keep
// one instance per run and pass it to every apply() call, in an order that
// respects the program's dependencies (including the pivot-slot edges).
// ============================================================================
struct TileKernelState {
    // slot -> ordered list of (row_a, row_b) absolute row swaps recorded by
    // LuDiagFactor and replayed by PivotApply.
    std::map<int, std::vector<std::pair<Dim, Dim>>> pivots;

    // Current row permutation (LU): perm[i] = original row now at position i.
    std::vector<Dim> perm;

    // Total within-tile row swaps performed (statistic, not state).
    std::size_t swaps_performed = 0;

    void clear() {
        pivots.clear();
        perm.clear();
        swaps_performed = 0;
    }

    void ensure_perm(Dim n) {
        if (perm.size() < n) {
            perm.resize(n);
            for (Dim i = 0; i < n; ++i) perm[i] = i;
        }
    }
};

// The kernels below that compute in float32 refuse an operand in another number system by name,
// never computing on its words as though they were floats (docs/plans/typed-value-path.md).
inline void require_fp32(const TensorOperand& t, const char* kernel) {
    if (!t.fp32())
        throw std::invalid_argument(std::string(kernel) + ": operand " + t.name + " is " + t.type +
                                    "; this kernel computes in fp32 only");
}

// ----------------------------------------------------------------------------
// out += alpha * (A_tile . B_tile). Handles matmul and the LU trailing
// update uniformly (they are the same operation — see kpu-program-model.md).
// ----------------------------------------------------------------------------
inline void kernel_matmul_accum(TileProgram& prog, const TileOp& op) {
    const TileCoord& ac = op.inputs.at(0);
    const TileCoord& bc = op.inputs.at(1);
    const TileCoord& cc = op.outputs.at(0);
    const TensorOperand& A = prog.operand(ac.operand);
    const TensorOperand& B = prog.operand(bc.operand);
    TensorOperand& C = prog.operand(cc.operand);

    const Dim ar0 = A.row_begin(ac.ti), ar1 = A.row_end(ac.ti);
    const Dim ak0 = A.col_begin(ac.tj), ak1 = A.col_end(ac.tj);
    const Dim bk0 = B.row_begin(bc.ti), bk1 = B.row_end(bc.ti);
    const Dim bc0 = B.col_begin(bc.tj), bc1 = B.col_end(bc.tj);
    const Dim cr0 = C.row_begin(cc.ti), cr1 = C.row_end(cc.ti);
    const Dim cc0 = C.col_begin(cc.tj), cc1 = C.col_end(cc.tj);

    const Dim m = cr1 - cr0;         // output rows
    const Dim n = cc1 - cc0;         // output cols
    const Dim kk = ak1 - ak0;        // contract length
    if ((ar1 - ar0) != m || (bc1 - bc0) != n || (bk1 - bk0) != kk)
        throw std::invalid_argument("MatMulAccum: incompatible tile shapes at " + cc.to_string());

    // A typed gemm (#394): the MAC registered for (A's and B's number system, C's), on the tiles'
    // words. An fp32 gemm keeps the arithmetic below, bit for bit.
    // C accumulates in its accumulator's number system (TensorOperand::acc_type: `acc int32` on an
    // int8 tensor), which its words hold until a `scale` requantizes them.
    if (!A.fp32() || !B.fp32() || C.acc_type() != numeric::kFp32) {
        if (A.type != B.type)
            throw std::invalid_argument("MatMulAccum: " + ac.operand + " is " + A.type + " and " + bc.operand + " is " +
                                        B.type + "; a gemm's inputs share a number system");
        const numeric::Mac mac = numeric::mac(A.type, C.acc_type());
        if (!mac)
            throw std::invalid_argument("MatMulAccum: no MAC for " + A.type + " -> " + C.acc_type() + " (registered: " +
                                        numeric::mac_names() + ")");
        if (op.alpha != 1.0f)
            throw std::invalid_argument("MatMulAccum: a " + A.type + " gemm computes alpha 1");
        std::vector<numeric::Word> a(static_cast<std::size_t>(m) * kk), b(static_cast<std::size_t>(kk) * n),
            c(static_cast<std::size_t>(m) * n);
        for (Dim li = 0; li < m; ++li)
            for (Dim lk = 0; lk < kk; ++lk) a[static_cast<std::size_t>(li) * kk + lk] = A.word(ar0 + li, ak0 + lk);
        for (Dim lk = 0; lk < kk; ++lk)
            for (Dim lj = 0; lj < n; ++lj) b[static_cast<std::size_t>(lk) * n + lj] = B.word(bk0 + lk, bc0 + lj);
        for (Dim li = 0; li < m; ++li)
            for (Dim lj = 0; lj < n; ++lj) c[static_cast<std::size_t>(li) * n + lj] = C.word(cr0 + li, cc0 + lj);
        mac(a.data(), b.data(), c.data(), m, n, kk);
        for (Dim li = 0; li < m; ++li)
            for (Dim lj = 0; lj < n; ++lj) C.set_word(cr0 + li, cc0 + lj, c[static_cast<std::size_t>(li) * n + lj]);
        return;
    }

    // fp32: each product fused into C itself, in k's order, one rounding a product (docs/plans/lu-at-lca.md,
    // Q5): C <- fma(+-a, b, C). The PE array's fp32 MAC computes exactly this, a reduction's first product
    // being fma(a, b, +0), so a chain over K split across calls, or one streamed from an init, gives the same
    // bits as one call. alpha is the MAC's sign bit (Q4), +1 or -1: a negation, exact, never a scaling that
    // could overflow before the product. std::fma, explicitly: no compiler's contraction choice changes a bit.
    if (op.alpha != 1.0f && op.alpha != -1.0f)
        throw std::invalid_argument("MatMulAccum: an fp32 gemm computes alpha 1 or -1 (the MAC's sign), not " +
                                    std::to_string(op.alpha));
    const bool negate = op.alpha < 0.0f;
    for (Dim li = 0; li < m; ++li)
        for (Dim lj = 0; lj < n; ++lj) {
            float c = C.at(cr0 + li, cc0 + lj);
            for (Dim lk = 0; lk < kk; ++lk) {
                const float a = A.at(ar0 + li, ak0 + lk);
                c = std::fma(negate ? -a : a, B.at(bk0 + lk, bc0 + lj), c);
            }
            C.at(cr0 + li, cc0 + lj) = c;
        }
}

// ----------------------------------------------------------------------------
// GETRF: factor the diagonal tile A[k,k] in place with within-tile partial
// pivoting. Pivot search and row swaps are confined to this tile's rows, and
// applied here only to this tile's columns; the SAME swaps are replayed onto
// the rest of the row-block by explicit PivotApply (LASWP) ops — so the total
// effect is a full-row interchange and the factorization stays P.A = L.U with
// extractable L,U (P block-diagonal in the tile grid). Records the swaps
// (absolute rows) into op.pivot_slot and advances the global permutation.
//
// Pivoting is confined to the diagonal tile (a valid restricted-pivoting tile
// scheme). Cross-tile pairwise pivoting (PLASMA TSTRF/SSSSM) is the numerically
// stronger variant tracked separately — see docs/plans/plasma-tile-algorithms.md.
// ----------------------------------------------------------------------------
inline void kernel_lu_diag_factor(TileProgram& prog, const TileOp& op, TileKernelState& st) {
    TensorOperand& A = prog.operand(op.outputs.at(0).operand);
    require_fp32(A, "kernel_lu_diag_factor");
    st.ensure_perm(A.rows);
    auto& swaps = st.pivots[op.pivot_slot];
    swaps.clear();

    const Dim ti = op.outputs.at(0).ti;
    const Dim tj = op.outputs.at(0).tj;
    const Dim r0 = A.row_begin(ti), r1 = A.row_end(ti);   // diagonal tile row range
    const Dim c0 = A.col_begin(tj), c1 = A.col_end(tj);   // diagonal tile col range
    const Dim n = std::min(r1 - r0, c1 - c0);             // square block dimension

    for (Dim d = 0; d < n; ++d) {
        const Dim p = r0 + d;        // pivot row (global)
        const Dim c = c0 + d;        // pivot column (global)
        // partial pivot: largest magnitude in column c among this tile's rows
        Dim best = p;
        float bestval = std::fabs(A.at(p, c));
        for (Dim r = p + 1; r < r1; ++r) {
            const float v = std::fabs(A.at(r, c));
            if (v > bestval) { bestval = v; best = r; }
        }
        if (best != p) {
            for (Dim col = c0; col < c1; ++col)          // swap within this tile only
                std::swap(A.at(p, col), A.at(best, col));
            std::swap(st.perm[p], st.perm[best]);
            swaps.emplace_back(p, best);
            ++st.swaps_performed;
        }
        const float pv = A.at(p, c);
        if (pv == 0.0f) continue;                        // singular column; leave as-is
        // The multipliers are a true divide, and the update is fused, a <- fma(-f, u, a), one rounding a
        // product (docs/plans/lu-at-lca.md §3.4, Q9 and Q10): the panel unit's datapath computes exactly this.
        // std::fma, explicitly: no compiler's contraction choice changes a bit.
        for (Dim r = p + 1; r < r1; ++r) {
            const float f = A.at(r, c) / pv;
            A.at(r, c) = f;                              // store L multiplier
            for (Dim col = c + 1; col < c1; ++col)
                A.at(r, col) = std::fma(-f, A.at(p, col), A.at(r, col));   // eliminate within the tile
        }
    }
}

// ----------------------------------------------------------------------------
// TRTRI: the inverses of a factored diagonal tile's two triangles (docs/plans/lu-at-lca.md §3.4, step 5a),
// for trsm stated as an inverse and a gemm (Q2). Each is a T x T row-major fp32 tile; `lu` holds getrf's
// factors, L strictly below the diagonal (its unit diagonal implicit) and U on and above it.
//
// They are written as the panel unit's datapath computes them, so the two agree bit for bit:
//   - row by row, each row a vector x over all T lanes, starting from e_a;
//   - each step x <- fma(-t, row_b, x) on EVERY lane, a structurally zero one included, so the sign of a
//     zero and a NaN's spread are the same at both levels;
//   - the rows b in the order they were finished, oldest first.
// ----------------------------------------------------------------------------

// X = L^-1, L unit lower: for a = 0 .. T-1, x = e_a, then x <- fma(-L[a,b], X[b], x) for b = 0 .. a-1.
inline std::vector<float> trtri_lower(const std::vector<float>& lu, Dim T) {
    if (lu.size() != std::size_t(T) * T) throw std::invalid_argument("trtri_lower: the tile is not T x T");
    std::vector<float> X(std::size_t(T) * T, 0.0f);
    for (Dim a = 0; a < T; ++a) {
        float* x = &X[std::size_t(a) * T];
        x[a] = 1.0f;
        for (Dim b = 0; b < a; ++b) {
            const float t = lu[std::size_t(a) * T + b];
            const float* xb = &X[std::size_t(b) * T];
            for (Dim j = 0; j < T; ++j) x[j] = std::fma(-t, xb[j], x[j]);
        }
    }
    return X;
}

// Y = U^-1, U upper: for a = T-1 .. 0, x = e_a, then x <- fma(-U[a,b], Y[b], x) for b = T-1 .. a+1, then
// Y[a] = x / U[a,a] on every lane: a true divide, as getrf's multipliers are (Q10). A zero on the diagonal
// gives IEEE infinities and NaNs.
inline std::vector<float> trtri_upper(const std::vector<float>& lu, Dim T) {
    if (lu.size() != std::size_t(T) * T) throw std::invalid_argument("trtri_upper: the tile is not T x T");
    std::vector<float> Y(std::size_t(T) * T, 0.0f);
    for (Dim a = T; a-- > 0;) {
        float* x = &Y[std::size_t(a) * T];
        x[a] = 1.0f;
        for (Dim b = T; --b > a;) {
            const float t = lu[std::size_t(a) * T + b];
            const float* yb = &Y[std::size_t(b) * T];
            for (Dim j = 0; j < T; ++j) x[j] = std::fma(-t, yb[j], x[j]);
        }
        const float d = lu[std::size_t(a) * T + a];
        for (Dim j = 0; j < T; ++j) x[j] = x[j] / d;
    }
    return Y;
}

// ----------------------------------------------------------------------------
// LASWP: replay the diagonal tile's recorded row swaps (op.pivot_slot) onto
// another tile in the same row-block (this op's output tile-column). This is
// the pivot decision from GETRF propagating explicitly to the rest of the row.
// ----------------------------------------------------------------------------
inline void kernel_pivot_apply(TileProgram& prog, const TileOp& op, const TileKernelState& st) {
    TensorOperand& A = prog.operand(op.outputs.at(0).operand);
    require_fp32(A, "kernel_pivot_apply");
    const Dim tj = op.outputs.at(0).tj;
    const Dim col0 = A.col_begin(tj), col1 = A.col_end(tj);
    auto it = st.pivots.find(op.pivot_slot);
    if (it == st.pivots.end()) return;        // no swaps recorded for this panel
    for (const auto& [ra, rb] : it->second)
        for (Dim col = col0; col < col1; ++col)
            std::swap(A.at(ra, col), A.at(rb, col));
}

// ----------------------------------------------------------------------------
// TRSM (left, unit-lower): X := unit-lower(A[k,k])^{-1} . X in place. Forward
// substitution; the implicit unit diagonal means no division. Produces the U
// row-panel U[k,j] = L_kk^{-1} . A[k,j].
// ----------------------------------------------------------------------------
inline void kernel_trsm_lower_left(TileProgram& prog, const TileOp& op) {
    const TileCoord& lc = op.inputs.at(0);   // diagonal block A[k,k] (holds L_kk)
    const TileCoord& xc = op.outputs.at(0);  // A[k,j] (in place)
    const TensorOperand& L = prog.operand(lc.operand);
    TensorOperand& X = prog.operand(xc.operand);
    require_fp32(L, "kernel_trsm_lower_left"); require_fp32(X, "kernel_trsm_lower_left");

    const Dim lr0 = L.row_begin(lc.ti);
    const Dim lc0 = L.col_begin(lc.tj);
    const Dim xr0 = X.row_begin(xc.ti), xr1 = X.row_end(xc.ti);
    const Dim xc0 = X.col_begin(xc.tj), xc1 = X.col_end(xc.tj);
    const Dim m = xr1 - xr0;                 // block rows
    const Dim w = xc1 - xc0;                 // block cols

    for (Dim a = 0; a < m; ++a)
        for (Dim col = 0; col < w; ++col) {
            float v = X.at(xr0 + a, xc0 + col);
            for (Dim b = 0; b < a; ++b)      // strictly-below-diagonal L only
                v -= L.at(lr0 + a, lc0 + b) * X.at(xr0 + b, xc0 + col);
            X.at(xr0 + a, xc0 + col) = v;    // unit diagonal: no divide
        }
}

// ----------------------------------------------------------------------------
// TRSM (right, upper): X := X . upper(A[k,k])^{-1} in place. Computes the L
// column-panel L[i,k] = A[i,k] . U_kk^{-1}. U_kk has a non-unit diagonal, so
// each column solve divides by the diagonal.
// ----------------------------------------------------------------------------
inline void kernel_trsm_upper_right(TileProgram& prog, const TileOp& op) {
    const TileCoord& uc = op.inputs.at(0);   // diagonal block A[k,k] (holds U_kk)
    const TileCoord& xc = op.outputs.at(0);  // A[i,k] (in place)
    const TensorOperand& U = prog.operand(uc.operand);
    TensorOperand& X = prog.operand(xc.operand);
    require_fp32(U, "kernel_trsm_upper_right"); require_fp32(X, "kernel_trsm_upper_right");

    const Dim ur0 = U.row_begin(uc.ti);
    const Dim uc0 = U.col_begin(uc.tj);
    const Dim xr0 = X.row_begin(xc.ti), xr1 = X.row_end(xc.ti);
    const Dim xc0 = X.col_begin(xc.tj), xc1 = X.col_end(xc.tj);
    const Dim m = xr1 - xr0;                 // rows of X
    const Dim w = xc1 - xc0;                 // cols of X (== U dimension)

    for (Dim a = 0; a < m; ++a)
        for (Dim c = 0; c < w; ++c) {
            float v = X.at(xr0 + a, xc0 + c);
            for (Dim b = 0; b < c; ++b)      // strictly-above-diagonal U only
                v -= X.at(xr0 + a, xc0 + b) * U.at(ur0 + b, uc0 + c);
            X.at(xr0 + a, xc0 + c) = v / U.at(ur0 + c, uc0 + c);
        }
}

// ----------------------------------------------------------------------------
// The linear operator's epilogue (docs/plans/csp-language.md step 2). The element functions
// and the tile forms are shared by the tile ops below and by the tile contexts an interpreter
// applies on a move, so a fused epilogue and an unfused one compute the same bits.
//
// The transcendental forms evaluate in double and round once to float: the tile-op reference and
// every level agree bit for bit on one host. Across hosts a libm may differ in the last bit,
// which is why ADR 0001 D5 gives gelu, silu and atan a tolerance and relu none.
// ----------------------------------------------------------------------------
inline float activate(float x, ActivationFn f) {
    const double d = x;
    switch (f) {
        case ActivationFn::Relu: return x > 0.0f ? x : 0.0f;
        case ActivationFn::Gelu: return static_cast<float>(0.5 * d * (1.0 + std::erf(d / std::sqrt(2.0))));
        case ActivationFn::Silu: return static_cast<float>(d / (1.0 + std::exp(-d)));
        case ActivationFn::Atan: return static_cast<float>(std::atan(d));
    }
    return x;
}

// The integer forms (#427), on the words of a requantized result: a bias added to its
// accumulator values (int32), as the MAC adds, so the sum wraps as an N-bit register does; and
// relu on its integer values after the scale. gelu, silu and atan need real values: refused.
inline numeric::Word add_word(const std::string& type, numeric::Word a, numeric::Word b) {
    return numeric::encode(type, numeric::decode(type, a) + numeric::decode(type, b));
}
inline numeric::Word activate_word(const std::string& type, numeric::Word w, ActivationFn f) {
    if (f != ActivationFn::Relu)
        throw std::invalid_argument("Activation: " + type + " values take relu only; gelu, silu and atan need real "
                                    "values");
    return numeric::decode(type, w) > 0.0 ? w : numeric::encode(type, 0.0);
}

// A row-major tile of `cols` columns, in place, its words in `type` (fp32: the floats).
inline void activate_tile(std::vector<float>& y, ActivationFn f, const std::string& type = numeric::kFp32) {
    if (type == numeric::kFp32) {
        for (float& v : y) v = activate(v, f);
        return;
    }
    for (float& v : y) v = numeric::float_of(activate_word(type, numeric::word_of(v), f));
}
inline void bias_tile(std::vector<float>& y, std::size_t cols, const std::vector<float>& b,
                      const std::string& type = numeric::kFp32) {
    if (b.size() != cols)
        throw std::invalid_argument("BiasAdd: a bias of " + std::to_string(b.size()) + " elements on a tile of " +
                                    std::to_string(cols) + " columns");
    if (type == numeric::kFp32) {
        for (std::size_t i = 0; i < y.size(); ++i) y[i] += b[i % cols];
        return;
    }
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = numeric::float_of(add_word(type, numeric::word_of(y[i]), numeric::word_of(b[i % cols])));
}

// Y[r, c] += b[c]: inputs = {b's tile}, outputs = {Y's tile}. b is a vector operand (one
// column), and its tile covers Y's tile's columns.
inline void kernel_bias_add(TileProgram& prog, const TileOp& op) {
    const TileCoord& bc = op.inputs.at(0);
    const TileCoord& yc = op.outputs.at(0);
    const TensorOperand& B = prog.operand(bc.operand);
    TensorOperand& Y = prog.operand(yc.operand);
    const Dim b0 = B.row_begin(bc.ti), b1 = B.row_end(bc.ti);
    const Dim r0 = Y.row_begin(yc.ti), r1 = Y.row_end(yc.ti);
    const Dim c0 = Y.col_begin(yc.tj), c1 = Y.col_end(yc.tj);
    if (B.cols != 1 || b1 - b0 != c1 - c0)
        throw std::invalid_argument("BiasAdd: " + bc.to_string() + " is not a vector tile as wide as " + yc.to_string());
    // A requantized result (opset 1.8): the bias precedes its REQUANT, so Y holds accumulator
    // values, and the bias is in their type.
    if (Y.acc_type() != Y.type) {
        if (B.type != Y.acc_type())
            throw std::invalid_argument("BiasAdd: " + Y.name + " accumulates in " + Y.acc_type() + "; the bias " +
                                        B.name + " is " + B.type);
        for (Dim r = r0; r < r1; ++r)
            for (Dim c = c0; c < c1; ++c)
                Y.set_word(r, c, add_word(Y.acc_type(), Y.word(r, c), B.word(b0 + (c - c0), 0)));
        return;
    }
    require_fp32(B, "kernel_bias_add"); require_fp32(Y, "kernel_bias_add");
    for (Dim r = r0; r < r1; ++r)
        for (Dim c = c0; c < c1; ++c) Y.at(r, c) += B.at(b0 + (c - c0), 0);
}

// An accumulator's initial value (opset 1.4): Y := X (a tensor tile tiled as Y), Y[r, c] := b[c]
// (a vector tile as wide as Y, broadcast down its rows), or Y := 0 (no input, a clear).
inline void kernel_acc_init(TileProgram& prog, const TileOp& op) {
    const TileCoord& yc = op.outputs.at(0);
    TensorOperand& Y = prog.operand(yc.operand);
    const Dim r0 = Y.row_begin(yc.ti), r1 = Y.row_end(yc.ti);
    const Dim c0 = Y.col_begin(yc.tj), c1 = Y.col_end(yc.tj);
    if (op.inputs.empty()) {
        for (Dim r = r0; r < r1; ++r)
            for (Dim c = c0; c < c1; ++c) Y.at(r, c) = 0.0f;
        return;
    }
    const TileCoord& xc = op.inputs.at(0);
    const TensorOperand& X = prog.operand(xc.operand);
    if (&X == &Y && xc.ti == yc.ti && xc.tj == yc.tj) return;   // accumulate onto Y: it starts as it is
    if (X.type != Y.acc_type())
        throw std::invalid_argument("AccInit: " + xc.to_string() + " is " + X.type + " and the accumulator " +
                                    yc.to_string() + " is " + Y.acc_type() + "; an init is in the accumulator's number system");
    const Dim x0 = X.row_begin(xc.ti), x1 = X.row_end(xc.ti);
    // A vector (one column) on a wider tile is a bias row; a single-column Y takes a tensor init.
    if (X.cols == 1 && Y.cols > 1) {
        if (x1 - x0 != c1 - c0)
            throw std::invalid_argument("AccInit: " + xc.to_string() + " is not a vector tile as wide as " + yc.to_string());
        for (Dim r = r0; r < r1; ++r)
            for (Dim c = c0; c < c1; ++c) Y.set_word(r, c, X.word(x0 + (c - c0), 0));   // words: any type
        return;
    }
    const Dim xc0 = X.col_begin(xc.tj), xc1 = X.col_end(xc.tj);
    if (x1 - x0 != r1 - r0 || xc1 - xc0 != c1 - c0)
        throw std::invalid_argument("AccInit: " + xc.to_string() + " is neither a tile shaped as " + yc.to_string() +
                                    " nor a vector tile as wide as it");
    for (Dim r = r0; r < r1; ++r)
        for (Dim c = c0; c < c1; ++c) Y.set_word(r, c, X.word(x0 + (r - r0), xc0 + (c - c0)));
}

// The Combiner's merge of a partial into Y's tile (#429): y[i] := y[i] + p[i], in Y's number
// system. The tiles hold their elements as stored (an fp32's value, a typed element's word in the
// float's bits). fp32 adds as floats; a typed element adds its decoded values and encodes the sum
// (an int32 wraps at 32 bits, as the MAC's sum does). L-B's Drain and MATMUL_MERGE's kernel both
// merge through here, so the replay is bit-identical to L-B.
inline void merge_tile(const std::string& type, std::vector<float>& y, const std::vector<float>& p) {
    if (y.size() != p.size())
        throw std::invalid_argument("merge: a partial of " + std::to_string(p.size()) + " elements into a tile of " +
                                    std::to_string(y.size()));
    if (type == numeric::kFp32) {
        for (std::size_t i = 0; i < y.size(); ++i) y[i] += p[i];
        return;
    }
    for (std::size_t i = 0; i < y.size(); ++i) {
        numeric::Word a, b;
        std::memcpy(&a, &y[i], sizeof a);
        std::memcpy(&b, &p[i], sizeof b);
        const numeric::Word s = numeric::encode(type, numeric::decode(type, a) + numeric::decode(type, b));
        std::memcpy(&y[i], &s, sizeof s);
    }
}

// MATMUL_MERGE (opset 1.5): the partial P := alpha * (A . B) from zero, then Y := P (overwrite)
// or Y := Y + P (accumulate). The partial is MATMUL_ACCUM's arithmetic on a zero tile.
inline void kernel_matmul_merge(TileProgram& prog, const TileOp& op) {
    const TileCoord& yc = op.outputs.at(0);
    // The partial is computed in Y's place, so Y must not be one of its inputs: a merge's result
    // is an L2 partial, never a tile the gemm reads (the language cannot write one).
    for (const TileCoord& in : op.inputs)
        if (in.operand == yc.operand && in.ti == yc.ti && in.tj == yc.tj)
            throw std::invalid_argument("MatMulMerge: the result " + yc.to_string() + " is also an input; a merge's "
                                        "partial goes into an L2 slot, not into a tile the gemm reads");
    TensorOperand& Y = prog.operand(yc.operand);
    const Dim r0 = Y.row_begin(yc.ti), r1 = Y.row_end(yc.ti);
    const Dim c0 = Y.col_begin(yc.tj), c1 = Y.col_end(yc.tj);
    std::vector<float> before;
    for (Dim r = r0; r < r1; ++r)
        for (Dim c = c0; c < c1; ++c) {
            before.push_back(Y.at(r, c));
            Y.at(r, c) = 0.0f;                  // all-zero bits: 0 in every registered system
        }
    TileOp partial = op;
    partial.kind = TileOpKind::MatMulAccum;
    kernel_matmul_accum(prog, partial);
    if (op.overwrite) return;
    std::vector<float> p;
    for (Dim r = r0; r < r1; ++r)
        for (Dim c = c0; c < c1; ++c) p.push_back(Y.at(r, c));
    merge_tile(Y.acc_type(), before, p);
    std::size_t n = 0;
    for (Dim r = r0; r < r1; ++r)
        for (Dim c = c0; c < c1; ++c) Y.at(r, c) = before[n++];
}

// Y := Y as the block format represents it (opset 1.6): the tile's elements, row-major, in runs of
// 32 (numeric::block_convert). The context computes in fp32.
inline void kernel_block_convert(TileProgram& prog, const TileOp& op) {
    const TileCoord& yc = op.outputs.at(0);
    TensorOperand& Y = prog.operand(yc.operand);
    require_fp32(Y, "kernel_block_convert");
    std::vector<float> v;
    for (Dim r = Y.row_begin(yc.ti); r < Y.row_end(yc.ti); ++r)
        for (Dim c = Y.col_begin(yc.tj); c < Y.col_end(yc.tj); ++c) v.push_back(Y.at(r, c));
    numeric::block_convert(op.format, v.data(), v.size());
    std::size_t n = 0;
    for (Dim r = Y.row_begin(yc.ti); r < Y.row_end(yc.ti); ++r)
        for (Dim c = Y.col_begin(yc.tj); c < Y.col_end(yc.tj); ++c) Y.at(r, c) = v[n++];
}

// REQUANT (opset 1.7; #427): Y's words, accumulator values, requantized into Y's type
// (numeric::requantize: round(x * m / 2^shift), ties to even, saturated). outputs = {Y}.
inline void requant_tile(const std::string& from, const std::string& to, std::vector<float>& v, std::int64_t m,
                         int shift) {
    for (float& f : v) {
        numeric::Word w;
        std::memcpy(&w, &f, sizeof w);
        const numeric::Word q = numeric::requantize(from, to, w, m, shift);
        std::memcpy(&f, &q, sizeof q);
    }
}
// An L2 accumulator's init (opset 1.10): y += x in `type`, x a tile as long as y, or a vector of
// `cols` broadcast down y's rows.
inline void init_tile(std::vector<float>& y, std::size_t cols, const std::vector<float>& x, const std::string& type) {
    if (x.size() != y.size() && x.size() != cols)
        throw std::invalid_argument("MergeInit: an init of " + std::to_string(x.size()) + " elements on a tile of " +
                                    std::to_string(y.size()) + " (" + std::to_string(cols) + " columns)");
    const bool row = x.size() != y.size();
    for (std::size_t i = 0; i < y.size(); ++i) {
        const float xi = x[row ? i % cols : i];
        y[i] = type == numeric::kFp32 ? y[i] + xi
                                      : numeric::float_of(add_word(type, numeric::word_of(y[i]), numeric::word_of(xi)));
    }
}
inline void kernel_merge_init(TileProgram& prog, const TileOp& op) {
    const TileCoord& xc = op.inputs.at(0);
    const TileCoord& yc = op.outputs.at(0);
    const TensorOperand& X = prog.operand(xc.operand);
    TensorOperand& Y = prog.operand(yc.operand);
    if (X.type != Y.acc_type())
        throw std::invalid_argument("MergeInit: " + Y.name + " accumulates in " + Y.acc_type() + "; the init " + X.name +
                                    " is " + X.type);
    const Dim r0 = Y.row_begin(yc.ti), r1 = Y.row_end(yc.ti), c0 = Y.col_begin(yc.tj), c1 = Y.col_end(yc.tj);
    const bool row = X.cols == 1 && Y.cols > 1;
    const Dim x0 = X.row_begin(xc.ti), xc0 = row ? 0 : X.col_begin(xc.tj);
    if (row ? X.row_end(xc.ti) - x0 != c1 - c0
            : (X.row_end(xc.ti) - x0 != r1 - r0 || X.col_end(xc.tj) - xc0 != c1 - c0))
        throw std::invalid_argument("MergeInit: " + xc.to_string() + " is not shaped as " + yc.to_string());
    const std::string& t = Y.acc_type();
    for (Dim r = r0; r < r1; ++r)
        for (Dim c = c0; c < c1; ++c) {
            const numeric::Word xw = row ? X.word(x0 + (c - c0), 0) : X.word(x0 + (r - r0), xc0 + (c - c0));
            Y.set_word(r, c, t == numeric::kFp32 ? numeric::word_of(numeric::float_of(Y.word(r, c)) + numeric::float_of(xw))
                                                 : add_word(t, Y.word(r, c), xw));
        }
}

// Per channel (opset 1.9): column c of a row-major tile of `cols` columns takes its multiplier
// and shift from m[c] and s[c], int32 words. numeric::requantize refuses an out-of-range one.
inline void requant_tile_channels(const std::string& from, const std::string& to, std::vector<float>& v,
                                  std::size_t cols, const std::vector<float>& m, const std::vector<float>& s) {
    if (m.size() != cols || s.size() != cols)
        throw std::invalid_argument("Requant: a per-channel scale of " + std::to_string(m.size()) + " multipliers and " +
                                    std::to_string(s.size()) + " shifts on a tile of " + std::to_string(cols) + " columns");
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::size_t c = i % cols;
        const auto mc = static_cast<std::int64_t>(numeric::decode("int32", numeric::word_of(m[c])));
        const auto sc = static_cast<int>(numeric::decode("int32", numeric::word_of(s[c])));
        v[i] = numeric::float_of(numeric::requantize(from, to, numeric::word_of(v[i]), mc, sc));
    }
}
// Y's words, per channel: inputs = {m's tile, s's tile}, each a vector tile as wide as Y's.
inline void kernel_requant_channels(TileProgram& prog, const TileOp& op) {
    const TileCoord& yc = op.outputs.at(0);
    TensorOperand& Y = prog.operand(yc.operand);
    const TileCoord& mc = op.inputs.at(0);
    const TileCoord& sc = op.inputs.at(1);
    const TensorOperand& M = prog.operand(mc.operand);
    const TensorOperand& S = prog.operand(sc.operand);
    const Dim c0 = Y.col_begin(yc.tj), c1 = Y.col_end(yc.tj);
    for (const auto* v : {&mc, &sc}) {
        const TensorOperand& t = prog.operand(v->operand);
        if (t.cols != 1 || t.type != "int32" || t.row_end(v->ti) - t.row_begin(v->ti) != c1 - c0)
            throw std::invalid_argument("RequantChannels: " + v->to_string() + " is not an int32 vector tile as wide as " +
                                        yc.to_string());
    }
    const Dim m0 = M.row_begin(mc.ti), s0 = S.row_begin(sc.ti);
    for (Dim r = Y.row_begin(yc.ti); r < Y.row_end(yc.ti); ++r)
        for (Dim c = c0; c < c1; ++c) {
            const auto m = static_cast<std::int64_t>(numeric::decode("int32", M.word(m0 + (c - c0), 0)));
            const auto s = static_cast<int>(numeric::decode("int32", S.word(s0 + (c - c0), 0)));
            Y.set_word(r, c, numeric::requantize(Y.acc_type(), Y.type, Y.word(r, c), m, s));
        }
}
inline void kernel_requant(TileProgram& prog, const TileOp& op) {
    const TileCoord& yc = op.outputs.at(0);
    TensorOperand& Y = prog.operand(yc.operand);
    for (Dim r = Y.row_begin(yc.ti); r < Y.row_end(yc.ti); ++r)
        for (Dim c = Y.col_begin(yc.tj); c < Y.col_end(yc.tj); ++c)
            Y.set_word(r, c, numeric::requantize(Y.acc_type(), Y.type, Y.word(r, c), op.scale_m, op.scale_shift));
}

// Y := act(Y): outputs = {Y's tile}.
inline void kernel_activation(TileProgram& prog, const TileOp& op) {
    const TileCoord& yc = op.outputs.at(0);
    TensorOperand& Y = prog.operand(yc.operand);
    // A requantized result (opset 1.8): the activation follows its REQUANT, on Y's integer values. An integer
    // tile otherwise (an int32 gemm result, #759): relu on its words, as the Combiner applies it; the others need
    // real values and are refused (activate_word).
    if (Y.acc_type() != Y.type || !Y.fp32()) {
        for (Dim r = Y.row_begin(yc.ti); r < Y.row_end(yc.ti); ++r)
            for (Dim c = Y.col_begin(yc.tj); c < Y.col_end(yc.tj); ++c)
                Y.set_word(r, c, activate_word(Y.type, Y.word(r, c), op.act));
        return;
    }
    require_fp32(Y, "kernel_activation");
    for (Dim r = Y.row_begin(yc.ti); r < Y.row_end(yc.ti); ++r)
        for (Dim c = Y.col_begin(yc.tj); c < Y.col_end(yc.tj); ++c) Y.at(r, c) = activate(Y.at(r, c), op.act);
}

// ============================================================================
// apply — execute ONE tile op's compute. The whole of tile-op arithmetic dispatch.
//
// Feed and Drain are structural: they name a tile crossing a fabric port, and
// carry no arithmetic (L1 attaches the streams; the transactional tier attaches
// movement cost). They are no-ops here, deliberately, so a driver can call
// apply() unconditionally for every op.
//
// A driver must not reorder ops past their dependencies — tile RAW/WAR/WAW and
// the pivot-slot edges — or the state above is read out of order.
// ============================================================================
inline void apply(TileProgram& prog, const TileOp& op, TileKernelState& st) {
    switch (op.kind) {
        case TileOpKind::Feed:           break;   // structural
        case TileOpKind::Drain:          break;   // structural
        case TileOpKind::MatMulAccum:    kernel_matmul_accum(prog, op); break;
        case TileOpKind::LuDiagFactor:   kernel_lu_diag_factor(prog, op, st); break;
        case TileOpKind::PivotApply:     kernel_pivot_apply(prog, op, st); break;
        case TileOpKind::TrsmLowerLeft:  kernel_trsm_lower_left(prog, op); break;
        case TileOpKind::TrsmUpperRight: kernel_trsm_upper_right(prog, op); break;
        case TileOpKind::BiasAdd:        kernel_bias_add(prog, op); break;
        case TileOpKind::Activation:     kernel_activation(prog, op); break;
        case TileOpKind::AccInit:        kernel_acc_init(prog, op); break;
        case TileOpKind::MatMulMerge:    kernel_matmul_merge(prog, op); break;
        case TileOpKind::BlockConvert:   kernel_block_convert(prog, op); break;
        case TileOpKind::Requant:        kernel_requant(prog, op); break;
        case TileOpKind::RequantChannels: kernel_requant_channels(prog, op); break;
        case TileOpKind::MergeInit:      kernel_merge_init(prog, op); break;
        case TileOpKind::L3Load:
        case TileOpKind::L3Store:
        case TileOpKind::L3Move:
        case TileOpKind::L3Writeback:
        case TileOpKind::L3Release:
        case TileOpKind::L3Inherit:
        case TileOpKind::L3Retain:
        case TileOpKind::L2Stage:
        case TileOpKind::L2Release:     break;   // placement: the reference replays it (tile_program_reference.hpp)
    }
}

} // namespace sw::kpu::program
