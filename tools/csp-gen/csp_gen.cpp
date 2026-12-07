// ============================================================================
// tools/csp-gen/csp_gen.cpp
// kpu-csp-gen -- write a CSP program (docs/plans/kpu-run-csp-programs.md step 1).
//
// The simulator (kpu-run) executes CSP programs; this tool writes them: the canonical
// schedule of an operator at a size, tiling and L3, as .csp text with its loops. The output
// is an ordinary program -- read it, edit it, run it.
//
//   kpu-csp-gen --algo matmul --size 256 --tile 32 --l3 128 -o matmul.csp
//   kpu-csp-gen --algo linear --size 128 --tile 32 --target s1.json --act atan --place combiner
//
// Exit codes: 0 written; 1 the schedule or the language refused it; 2 a usage error.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/gen/distributed_broadcast.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/gen/distributed_reduction.hpp>
#include <sw/kpu/program/csp/gen/distributed_append.hpp>
#include <sw/kpu/program/csp/gen/distributed_chained_gemm.hpp>
#include <sw/kpu/program/csp/gen/distributed_gather.hpp>
#include <sw/kpu/program/csp/gen/distributed_transpose.hpp>
#include <sw/kpu/program/csp/gen/distributed_window.hpp>
#include <sw/kpu/program/csp/gen/generate.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <cctype>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>

namespace {

namespace gen = sw::kpu::program::csp::gen;
namespace lang = sw::kpu::program::csp::lang;
namespace platform = sw::kpu::program::platform;

const char* kUsage =
R"(kpu-csp-gen -- write a CSP program: an operator's canonical schedule, as .csp text.

  --algo <matmul|linear|lu|broadcast|add|rowsum|box3x3|transpose|chained|append|gather>
                                the operator (broadcast, add, rowsum, box3x3, transpose,
                                chained, append, gather: --distributed only)
                                                                     (required)
  --size <N>                    square: M = N = K = N (N for LU)     (required)
  --tile <T>                    T x T tiles                          (required)
  --l3 <tiles>                  the machine's L3 capacity, in tiles
  --target <spec.json>          a deployment: its L3 (device 0), and its vector units, which
                                a linear epilogue's placement is checked against
                                (one of --l3, --target is required; --l3 overrides the spec's)
  --orient <col|row>            matmul, linear: which panel is outer   (default col)
  --stage-a                     matmul: stage A's row panel in L2 for the loop over B's
                                panels (the row schedule; declares l2 = tiles per panel)
  --init <none|bias|bias-row|accumulate>
                                matmul: where each accumulator starts, streamed into the
                                fabric before its first call: bias C = A.B + D, bias-row
                                C = A.B + b (b broadcast down the rows), accumulate C += A.B
                                (default none: from zero)
  --dtype <fp32|int8>           matmul (and a requantized linear): A's and B's number system;
                                C (and D or b) is in its registered accumulator's: int8 -> int32
                                (default fp32; with --distributed, int8)
  --l2-buffers <1|2>            the L2 slots the program declares (l2 = N): enough for this many
                                rounds of what one call holds at once, its operands' copies and its
                                result's slot, on top of what its blocks hold. 1 is single
                                buffering, 2 double                    (default 2)
  --dataflow <os|ws|is>         matmul, linear: the stationary operand (default os). os holds C in
                                the fabric; ws holds B's tile, staged in L2 across the i loop;
                                is holds A's, across the j loop. ws and is keep C's partials
                                in L2 slots, merged by the Combiner (they declare
                                l2 = tiles per panel + 1, take no --orient or --stage-a, and of
                                --init take bias and bias-row, which the Combiner adds on each
                                tile's first merge). A linear epilogue under ws or is runs @ combiner on
                                each tile's final merge, @ bm.egress (ws), or unfused
  --act <relu|gelu|silu|atan>   linear: the activation               (default relu)
  --place <fabric|combiner|bm.egress|unfused>
                                linear: where the epilogue runs      (default fabric)
  --requant <m,shift>           matmul or linear with an integer --dtype: requantize the result
                                into the dtype on the Combiner, round(x * m / 2^shift), ties to
                                even, saturated; C is declared `<dtype> ... out acc <accumulator>`.
                                A linear's epilogue is then add(b[j]), scale, relu, all @ combiner
                                (--place combiner): b is in the accumulator's type. A matmul's
                                --init bias or bias-row (int32) is added before the scale, for
                                every dataflow; --init accumulate is refused
  --requant-channels            with --requant: per channel, each column's multiplier and shift
                                from the int32 vectors qm and qs, scale(qm[j], qs[j]); their
                                values come with the inputs (--inputs), shifts in 0..62
  --format <none|mxint8|mxfp8>  linear: convert the result into an OCP Microscaling block format,
                                after the activation, at --place (combiner | bm.egress)
                                (default none)
  --distributed                 a program bound to a mesh (csp 2): --target, a dmm_mesh. --algo broadcast:
                                P5, a vector of --size elements (tiles of --tile) to every node, east
                                along row 0 and south down each column, held in every L3 and compute
                                tile (#609); int32 with int8, else fp32. --algo add: P6, Z = X + Y,
                                --size x --size, both operands streamed aligned into every node (#610),
                                in int32 with int8, else fp32. --algo rowsum: P3, the sums of X's
                                rows, chained west along each mesh row and broadcast back east (#611).
                                --algo box3x3: P2, a 3 x 3 box filter, a row pass and a column pass
                                with a halo exchange with four neighbours, one tile per node: --tile
                                must be --size over the mesh's rows and columns (#612).
                                --algo transpose: P7, Y = X^T on a square mesh, one tile per node,
                                each routed along its row to the diagonal and on along its column;
                                --tile as box3x3's (#613).
                                --algo chained: P8, E = (A . B) . D, all --size x --size, T = A . B
                                fused (resident in L2, never stored), in fp32 whatever
                                --dtype says (#614).
                                --algo append: P9, a KV-cache decode, a head per node: --size /
                                --tile steps, each appending a position after 2 and re-reading a
                                window of 3, in fp32 (#615).
                                --algo gather: P4, --size rows, --tile wide, gathered from a
                                --size-row table by idx and scattered by jdx at the DMA, the
                                mesh moving only the tiles, in fp32 (#616).
                                --algo matmul: the P1
                                edge-streamed systolic schedule, A east, B south, C north, one hop at
                                a time (#608); M = N = K = --size, A and B in --dtype (default
                                int8, C int32: the KPU's own case). Its epilogue: --requant (C int8,
                                accumulating in int32; with --requant-channels, by qm and qs),
                                --format, and --place combiner or bm.egress. A node's block of C
                                tiles runs in sub-blocks: --sub RxC (default: the largest that fits
                                its L2), --orient row|col (their order, default row), --stage-a
                                (A's panel held in L2 for its row), --l2-buffers 1|2 (rounds of
                                its L2 slots; default 1). --algo linear: the same
                                with a bias row b and --act (default relu), in fp32 unless
                                requantized
  -o <file>                     write here                           (default: stdout)

The program is validated before it is written; a schedule that does not fit the L3, or a
stage the target cannot run, is refused with the reason.
)";

int usage(const std::string& why) {
    std::cerr << "kpu-csp-gen: " << why << "\n\n" << kUsage;
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--help" || k == "-h") {
            std::cout << kUsage;
            return 0;
        }
        if (k.rfind("-", 0) != 0) return usage("unexpected argument '" + k + "'");
        if (k == "--stage-a" || k == "--requant-channels" || k == "--distributed") {   // the options without a value
            if (a.count(k)) return usage(k + " given twice");
            a[k] = "";
            continue;
        }
        // No option takes a value that begins with '-': the next token being another option
        // means this one has no value (`-o --help` must not write a file named "--help").
        // --requant's multiplier may be negative: `--requant -2,1`.
        const bool signed_value = k == "--requant" && i + 1 < argc && argv[i + 1][0] == '-' &&
                                  std::isdigit(static_cast<unsigned char>(argv[i + 1][1]));
        if (i + 1 >= argc || (argv[i + 1][0] == '-' && !signed_value)) return usage(k + ": missing value");
        if (a.count(k)) return usage(k + " given twice");
        a[k] = argv[++i];
    }
    for (const auto& [k, v] : a)
        if (k != "--algo" && k != "--size" && k != "--tile" && k != "--l3" && k != "--target" && k != "--orient" &&
            k != "--act" && k != "--place" && k != "--stage-a" && k != "--init" && k != "--dtype" &&
            k != "--dataflow" && k != "--format" && k != "--requant" && k != "--requant-channels" && k != "--l2-buffers" && k != "--distributed" && k != "--sub" && k != "-o")
            return usage("unknown option '" + k + "'");
    for (const char* k : {"--algo", "--size", "--tile"})
        if (!a.count(k)) return usage(std::string(k) + " is required");
    if (!a.count("--l3") && !a.count("--target")) return usage("--l3 or --target is required");

    gen::Options o;
    o.algo = a["--algo"];
    auto number = [&](const char* k, std::uint64_t& out) {
        const std::string& s = a[k];
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos || s.size() > 9) return false;
        out = std::stoull(s);
        return out > 0;
    };
    std::uint64_t size = 0, tile = 0, l3 = 0;
    if (!number("--size", size)) return usage("--size: a positive integer");
    if (!number("--tile", tile)) return usage("--tile: a positive integer");
    // A program bound to a mesh (#608): its own generator and its own text form.
    if (a.count("--distributed")) {
        if (o.algo != "matmul" && o.algo != "linear" && o.algo != "broadcast" && o.algo != "add" && o.algo != "rowsum" &&
            o.algo != "box3x3" && o.algo != "transpose" && o.algo != "chained" && o.algo != "append" && o.algo != "gather")
            return usage("--distributed writes matmul (P1), linear (P1 with its epilogue), broadcast (P5), add (P6), rowsum (P3), "
                         "box3x3 (P2), transpose (P7), chained (P8), append (P9) or gather (P4); --algo is '" + o.algo + "'");
        if (!a.count("--target")) return usage("--distributed needs --target, a dmm_mesh deployment");
        const bool gemm = o.algo == "matmul" || o.algo == "linear";
        for (const auto& [k, v] : a) {
            const bool epilogue = k == "--requant" || k == "--requant-channels" || k == "--place" || k == "--format" ||
                                  k == "--orient" || k == "--stage-a" || k == "--sub" || k == "--l2-buffers";
            if (k != "--algo" && k != "--size" && k != "--tile" && k != "--target" && k != "--dtype" && k != "--distributed" &&
                k != "-o" && !(k == "--init" && o.algo == "matmul") && !(epilogue && gemm) && !(k == "--act" && o.algo == "linear"))
                return usage(k + " does not apply to --distributed --algo " + o.algo);
        }
        if (a.count("--requant-channels") && !a.count("--requant")) return usage("--requant-channels goes with --requant");
        // A linear computes in fp32 unless it is requantized; a matmul is the KPU's own int8 case.
        const std::string dt = a.count("--dtype") ? a["--dtype"] : o.algo == "linear" && !a.count("--requant") ? "fp32" : "int8";
        if (dt != "int8" && dt != "fp32") return usage("--dtype: fp32 or int8");
        std::string text;
        try {
            const platform::DeploymentSpec spec = platform::read_spec_file(a["--target"]);
            if (o.algo == "gather") {
                // P4 (#616): --size rows of a --size-row table, --tile wide, gathered and scattered by index.
                gen::DistributedGather g;
                g.m = g.table_rows = g.out_rows = static_cast<sw::kpu::program::Dim>(size);
                g.cols = g.tile = static_cast<sw::kpu::program::Dim>(tile);
                text = lang::print_distributed(gen::generate_distributed_gather(g, spec.device(0)));
            } else if (o.algo == "append") {
                // P9 (#615): --size / --tile positions decoded, each appended and its window of 3 re-read.
                if (size % tile != 0 || size / tile < 1) {
                    std::cerr << "kpu-csp-gen: append decodes --size / --tile positions, so --size is a multiple of --tile\n";
                    return 1;
                }
                gen::DistributedAppend g;
                g.steps = static_cast<sw::kpu::program::Dim>(size / tile);
                g.prefix = 2;
                g.window = 3;
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                text = lang::print_distributed(gen::generate_distributed_append(g, spec.device(0)));
            } else if (o.algo == "chained") {
                // P8 (#614): E = (A . B) . D, every operand --size x --size, T = A . B fused in L2.
                gen::DistributedChainedGemm g;
                g.m = g.k = g.n = g.p = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = "fp32";
                text = lang::print_distributed(gen::generate_distributed_chained_gemm(g, spec.device(0)));
            } else if (o.algo == "transpose") {
                // P7 (#613): Y = X^T, --size x --size, one tile per node of a square mesh.
                const auto& dv = spec.device(0);
                const auto rows = dv.array.rows.value_or(1), cols = dv.array.cols.value_or(1);
                if (size % rows != 0 || size % cols != 0 || tile != size / rows || tile != size / cols) {
                    std::cerr << "kpu-csp-gen: transpose takes one tile per node: on this " << rows << "x" << cols << " mesh a " << size
                              << " x " << size << " X is in " << size / rows << " x " << size / cols << " tiles, and --tile is "
                              << tile << "\n";
                    return 1;
                }
                gen::DistributedTranspose g;
                g.m = g.n = static_cast<sw::kpu::program::Dim>(size);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = lang::print_distributed(gen::generate_distributed_transpose(g, spec.device(0)));
            } else if (o.algo == "box3x3") {
                // P2 (#612): a 3 x 3 box filter of a --size x --size X, one tile per node: the tile is
                // the mesh's, so --tile must be it (not silently another).
                const auto& dv = spec.device(0);
                const auto rows = dv.array.rows.value_or(1), cols = dv.array.cols.value_or(1);
                if (size % rows != 0 || size % cols != 0 || tile != size / rows || tile != size / cols) {
                    std::cerr << "kpu-csp-gen: box3x3 takes one tile per node: on this " << rows << "x" << cols << " mesh a " << size
                              << " x " << size << " X is in " << size / rows << " x " << size / cols << " tiles, and --tile is "
                              << tile << "\n";
                    return 1;
                }
                gen::DistributedWindow g;
                g.m = g.n = static_cast<sw::kpu::program::Dim>(size);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = lang::print_distributed(gen::generate_distributed_box3x3(g, spec.device(0)));
            } else if (o.algo == "rowsum") {
                // P3 (#611): s = the sums of X's rows, --size x --size, chained west and broadcast back.
                gen::DistributedRowReduction g;
                g.m = g.n = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = lang::print_distributed(gen::generate_distributed_rowsum(g, spec.device(0)));
            } else if (o.algo == "add") {
                // P6 (#610): Z = X + Y, --size x --size, both operands streamed aligned into every node.
                gen::DistributedElementwise g;
                g.m = g.n = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = lang::print_distributed(gen::generate_distributed_add(g, spec.device(0)));
            } else if (o.algo == "broadcast") {
                // P5 (#609): a vector of --size elements in tiles of --tile, to every node. An int8
                // program's vector is int32, as a bias or a scale in its accumulator's system.
                gen::DistributedBroadcast g;
                g.length = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = lang::print_distributed(gen::generate_distributed_broadcast(g, spec.device(0)));
            } else {
                gen::DistributedGemm g;
                g.m = g.n = g.k = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                if (dt == "int8") { g.ab_type = "int8"; g.c_type = "int32"; }
                else { g.ab_type = g.c_type = "fp32"; }
                g.name = "matmul";
                if (a.count("--init")) g.init = a["--init"];   // bias, bias-row or accumulate (#759)
                // The epilogue (#759; M5-2a): a linear's bias and activation, a requantization, a block format.
                if (o.algo == "linear") {
                    g.name = "linear";
                    g.bias = true;
                    g.act = a.count("--act") ? a["--act"] : "relu";
                }
                if (a.count("--place")) {
                    const std::string& pl = a["--place"];
                    if (pl != "fabric" && pl != "combiner" && pl != "bm.egress")
                        return usage("--place '" + pl + "' with --distributed: fabric or combiner (the gemm's whole result, on "
                                     "the Combiner), or bm.egress (the drain into L3)");
                    g.at = pl == "bm.egress" ? "bm.egress" : "combiner";
                }
                if (a.count("--format") && a["--format"] != "none") g.format = a["--format"];
                // A node's block in sub-blocks (M5-2b): --sub RxC (default: the largest that fits the L2), --orient
                // row or col (the order of the sub-blocks), --stage-a (A's panel held in L2 for its row).
                if (a.count("--orient")) g.order = a["--orient"];
                if (a.count("--l2-buffers")) {   // M5-2d: rounds of a sub-block's L2 slots
                    if (a["--l2-buffers"] != "1" && a["--l2-buffers"] != "2")
                        return usage("--l2-buffers is 1 (single buffering) or 2 (double)");
                    g.l2_buffers = a["--l2-buffers"] == "2" ? 2 : 1;
                }
                g.stage_a = a.count("--stage-a") > 0;
                if (a.count("--sub")) {
                    const std::string& v = a["--sub"];
                    const auto x = v.find('x');
                    try {
                        if (x == std::string::npos) throw std::invalid_argument("no x");
                        // Digits only: stoul takes a sign, and wraps a negative count into a positive one.
                        if (v.find_first_not_of("0123456789x") != std::string::npos) throw std::invalid_argument("not digits");
                        std::size_t used = 0;
                        const unsigned long r = std::stoul(v.substr(0, x), &used);
                        if (used != x || r == 0) throw std::invalid_argument("rows");
                        const std::string cs = v.substr(x + 1);
                        const unsigned long c = std::stoul(cs, &used);
                        if (used != cs.size() || c == 0) throw std::invalid_argument("cols");
                        constexpr unsigned long most = std::numeric_limits<sw::kpu::program::Dim>::max();
                        if (r > most || c > most) throw std::invalid_argument("too large");
                        g.sub_rows = static_cast<sw::kpu::program::Dim>(r);
                        g.sub_cols = static_cast<sw::kpu::program::Dim>(c);
                    } catch (const std::exception&) {
                        return usage("--sub '" + v + "': RxC, C tiles (positive integers)");
                    }
                }
                if (a.count("--requant")) {
                    const std::string& v = a["--requant"];
                    const auto comma = v.find(',');
                    try {
                        if (comma == std::string::npos) throw std::invalid_argument("no comma");
                        std::size_t used = 0;
                        g.requant_m = std::stoll(v.substr(0, comma), &used);
                        if (used != comma) throw std::invalid_argument("m");
                        const std::string sh = v.substr(comma + 1);
                        g.requant_shift = std::stoi(sh, &used);
                        if (used != sh.size()) throw std::invalid_argument("shift");
                    } catch (const std::exception&) {
                        return usage("--requant '" + v + "': m,shift (integers)");
                    }
                    if (g.requant_m <= -(1LL << 31) || g.requant_m >= (1LL << 31) || g.requant_shift < 0 || g.requant_shift > 62)
                        return usage("--requant '" + v + "': m in (-2^31, 2^31), shift in 0..62");
                    if (dt != "int8") return usage("--requant takes an int8 C from its int32 accumulator; --dtype is " + dt);
                    g.requant = a.count("--requant-channels") ? "channels" : "scale";
                    g.c_type = "int8";
                    g.acc_type = "int32";
                }
                text = lang::print_distributed(gen::generate_distributed_gemm(g, spec.device(0)));
            }
        } catch (const std::exception& e) {
            std::cerr << "kpu-csp-gen: " << e.what() << "\n";
            return 1;
        }
        if (!a.count("-o")) {
            std::cout << text;
            return 0;
        }
        std::ofstream f(a["-o"]);
        if (!(f << text)) {
            std::cerr << "kpu-csp-gen: cannot write '" << a["-o"] << "'\n";
            return 2;
        }
        std::cerr << "kpu-csp-gen: wrote " << a["-o"] << "\n";
        return 0;
    }
    if (a.count("--sub")) return usage("--sub is a mesh program's sub-blocks: with --distributed");
    o.size = static_cast<sw::kpu::program::Dim>(size);
    o.tile = static_cast<sw::kpu::program::Dim>(tile);
    if (a.count("--orient")) o.orient = a["--orient"];
    if (a.count("--stage-a")) {
        if (o.algo != "matmul") return usage("--stage-a is matmul's; --algo is '" + o.algo + "'");
        o.stage_a = true;
        if (!a.count("--orient")) o.orient = "row";   // A's panel outer: the schedule staging needs
    }
    if (a.count("--place")) o.place = a["--place"] == "str.drain" ? "combiner" : a["--place"];   // str.drain: deprecated (#429)
    if (a.count("--init")) {
        if (o.algo != "matmul") return usage("--init is matmul's; --algo is '" + o.algo + "'");
        o.init = a["--init"];
    }
    if (a.count("--dtype")) {
        if (o.algo != "matmul" && o.algo != "linear") return usage("--dtype is matmul's and linear's; --algo is '" + o.algo + "'");
        o.dtype = a["--dtype"];
    }
    if (a.count("--requant")) {
        if (o.algo != "matmul" && o.algo != "linear") return usage("--requant is matmul's and linear's; --algo is '" + o.algo + "'");
        const std::string& v = a["--requant"];
        const auto comma = v.find(',');
        try {
            if (comma == std::string::npos) throw std::invalid_argument("no comma");
            std::size_t used = 0;
            o.requant_m = std::stoll(v.substr(0, comma), &used);
            if (used != comma) throw std::invalid_argument("m");
            const std::string sh = v.substr(comma + 1);
            o.requant_shift = std::stoi(sh, &used);
            if (used != sh.size()) throw std::invalid_argument("shift");
        } catch (const std::exception&) {
            return usage("--requant '" + v + "': m,shift (integers)");
        }
        o.requant = true;
    }
    if (a.count("--requant-channels")) o.requant_channels = true;
    if (a.count("--format")) {
        if (o.algo != "linear") return usage("--format is linear's; --algo is '" + o.algo + "'");
        o.format = a["--format"];
    }
    if (a.count("--l2-buffers")) {
        const std::string v = a["--l2-buffers"];
        if (v != "1" && v != "2") return usage("--l2-buffers is 1 (single buffering) or 2 (double)");
        o.l2_buffers = std::stoi(v);
    }
    if (a.count("--dataflow")) {
        if (o.algo != "matmul" && o.algo != "linear")
            return usage("--dataflow is matmul's and linear's; --algo is '" + o.algo + "'");
        o.dataflow = a["--dataflow"];
    }
    if (a.count("--act") && !sw::kpu::program::parse_activation(a["--act"], o.act))
        return usage("--act '" + a["--act"] + "' (relu | gelu | silu | atan)");
    if (o.algo != "linear" && (a.count("--act") || a.count("--place")))
        return usage("--act and --place are the linear operator's; --algo is '" + o.algo + "'");
    if (o.algo == "lu" && a.count("--orient")) return usage("--orient is matmul's and linear's");

    std::optional<lang::Target> target;
    try {
        if (a.count("--target")) {
            const platform::DeploymentSpec spec = platform::read_spec_file(a["--target"]);
            if (spec.devices.size() != 1)
                return usage("--target: the deployment has " + std::to_string(spec.devices.size()) +
                             " devices; a program is bound to one");
            const auto& d = spec.devices.front();
            o.l3 = d.l3.capacity_tiles;
            if (o.l3 == 0 && !a.count("--l3"))
                return usage("--target: the deployment's L3 is unbounded (capacity_tiles 0); give --l3");
            target = lang::target_from(d);
        }
        if (a.count("--l3")) {
            if (!number("--l3", l3)) return usage("--l3: a positive integer");
            o.l3 = static_cast<std::size_t>(l3);
        }
    } catch (const std::exception& e) {
        return usage(e.what());
    }

    std::string text;
    try {
        text = gen::generate(o, target ? &*target : nullptr);
    } catch (const gen::GenError& e) {
        std::cerr << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "kpu-csp-gen: the generated program was refused: " << e.what() << "\n";
        return 1;
    }
    if (!a.count("-o")) {
        std::cout << text;
        return 0;
    }
    std::ofstream f(a["-o"]);
    if (!(f << text)) {
        std::cerr << "kpu-csp-gen: cannot write '" << a["-o"] << "'\n";
        return 2;
    }
    std::cerr << "kpu-csp-gen: wrote " << a["-o"] << "\n";
    return 0;
}
