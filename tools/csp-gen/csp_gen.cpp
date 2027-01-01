// ============================================================================
// tools/csp-gen/csp_gen.cpp
// kpu-csp-gen -- write a CSP program (docs/plans/kpu-run-csp-programs.md step 1).
//
// The simulator (kpu-run) executes CSP programs; this tool writes them: the canonical schedule of an operator on
// a mesh deployment, as csp 2, the one program format. The output is an ordinary program -- read it, edit it,
// run it. (The flat format, csp 1.x, retired: the one-format migration's M5-3b.)
//
//   kpu-csp-gen --algo matmul --size 128 --tile 32 --target tests/program/deploy/kpu_dmm_1x1_s1.json -o mm.csp
//   kpu-csp-gen --algo linear --size 128 --tile 32 --target tests/program/deploy/kpu_dmm_2x2.json --act gelu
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
#include <sw/kpu/cycle/system/run_distributed.hpp>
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
#include <utility>

namespace {

namespace gen = sw::kpu::program::csp::gen;
namespace lang = sw::kpu::program::csp::lang;
namespace platform = sw::kpu::program::platform;
namespace csp = sw::kpu::program::csp;
namespace cycle = sw::kpu::cycle;

const char* kUsage =
R"(kpu-csp-gen -- write a CSP program: an operator's canonical schedule on a mesh, as csp 2.

  --algo <matmul|linear|broadcast|add|rowsum|box3x3|transpose|chained|append|gather>
                                the operator                         (required)
  --size <N>                    square: M = N = K = N                (required, unless matmul
                                or linear has all of --m, --n and --k)
  --m <M>, --n <N>, --k <K>     matmul, linear: C is M x N, the reduction K long; each defaults
                                to --size (#384's edge-tile shapes, such as --m 7 --n 9 --k 6)
  --tile <T>                    T x T tiles                          (required)
  --tile-k <Tk>                 matmul, linear: K's tile, A in T x Tk tiles and B in Tk x T, each
                                call reducing Tk of K in the PEs; --tile-k K is one call per C
                                tile (#887). Refused unless A's and B's tiles fit an L2 slot (a
                                lane a row) and an L3 slot. Default: the first of --tile, then
                                2 --tile, 4 --tile, ... dividing K, then K, that is placed and
                                whose results the L2 writes as fast as the array makes them (#953)
  --target <spec.json>          the deployment: a dmm_mesh (its nodes, L3 and L2 slots, and
                                vector units)                        (required)
  --dtype <int8|fp32>           matmul and linear: A's and B's number system; C is int32 with
                                int8, else fp32 (default: matmul int8, the KPU's own case;
                                linear fp32 unless --requant)
  --init <none|bias|bias-row|accumulate>
                                matmul: where each accumulator starts: bias C = A.B + D, bias-row
                                C = A.B + b (b broadcast down the rows), accumulate C += A.B
  --act <relu|gelu|silu|atan>   linear: the activation, after the bias row b (default relu)
  --place <combiner|bm.egress>  matmul, linear: where the epilogue runs, on the Combiner (the
                                gemm's whole result; fabric is its other name) or on the
                                BlockMover's drain into L3                (default combiner)
  --requant <m,shift>           matmul, linear: C int8, accumulating in int32, scaled on the
                                Combiner by round(x * m / 2^shift), ties to even, saturated
  --requant-channels            with --requant: per channel, by the int32 vectors qm and qs
  --format <none|mxint8|mxfp8>  matmul, linear: convert the fp32 result into an OCP
                                Microscaling block format, after the activation
  --sub <RxC>                   matmul, linear: a node's block of C tiles in R x C sub-blocks
                                (default: the largest that fits its L2)
  --orient <row|col>            matmul, linear: the sub-blocks' order       (default row)
  --stage-a                     matmul, linear: A's panel held in L2 for its row of sub-blocks
  --l2-buffers <n>              matmul, linear: rounds of a sub-block's L2 slots, 1 to 64 (default 1;
                                2 is double buffering). Each round takes A's, B's and the
                                accumulators' slots: refused unless the L2 holds them all
  --preload                     matmul, linear: every input tile in its node's L3 at time 0, no DMA
                                load or push east and south; every node starts at once (#1057)
  --distributed                 accepted, and no longer needed: every program is csp 2
  -o <file>                     write here                           (default: stdout)

The operators: matmul (P1, the edge-streamed systolic schedule, A east, B south, C north, one
hop at a time, #608); linear (P1 with its bias row and activation); broadcast (P5, a vector of
--size elements to every node, #609); add (P6, Z = X + Y, #610); rowsum (P3, #611); box3x3 (P2,
a 3 x 3 box filter with a halo exchange, one tile per node, #612); transpose (P7, one tile per
node of a square mesh, #613); chained (P8, E = (A . B) . D with T = A . B fused in L2, #614);
append (P9, a KV-cache decode, #615); gather (P4, rows gathered and scattered by index at the
DMA, #616).

Retired with the flat format (csp 1.x; the one-format migration, M5-3b), each refused by name:
--l3 (csp 2 takes the L3 from --target), --dataflow ws and is (not in csp 2 yet, #395), the
unfused epilogue, and --algo lu (its csp 2 programs are tests/program/csp2/lu_*.csp; a native
csp 2 LU generator is v0.11.0).

The program is validated before it is written; a schedule that does not fit the deployment, or a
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
        if (k == "--stage-a" || k == "--requant-channels" || k == "--distributed" || k == "--preload") {   // the options without a value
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
        if (k != "--algo" && k != "--size" && k != "--m" && k != "--n" && k != "--k" && k != "--tile" && k != "--tile-k" && k != "--l3" &&
            k != "--target" && k != "--orient" &&
            k != "--act" && k != "--place" && k != "--stage-a" && k != "--init" && k != "--dtype" &&
            k != "--dataflow" && k != "--format" && k != "--requant" && k != "--requant-channels" && k != "--l2-buffers" && k != "--distributed" && k != "--sub" && k != "--preload" && k != "-o")
            return usage("unknown option '" + k + "'");
    // --size may be left out when --m, --n and --k give the whole shape.
    const bool full_shape = a.count("--m") && a.count("--n") && a.count("--k");
    for (const char* k : {"--algo", "--size", "--tile"})
        if (!a.count(k) && !(std::string(k) == "--size" && full_shape)) return usage(std::string(k) + " is required");

    struct {
        std::string algo;
    } o;
    o.algo = a["--algo"];
    auto number = [&](const char* k, std::uint64_t& out) {
        const std::string& s = a[k];
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos || s.size() > 9) return false;
        out = std::stoull(s);
        return out > 0;
    };
    std::uint64_t size = 0, tile = 0;
    if (a.count("--size") && !number("--size", size)) return usage("--size: a positive integer");
    // A gemm's shape (#384): M, N and K each default to --size.
    std::uint64_t dim_m = size, dim_n = size, dim_k = size;
    for (auto [k, out] : {std::pair<const char*, std::uint64_t*>{"--m", &dim_m}, {"--n", &dim_n}, {"--k", &dim_k}})
        if (a.count(k) && !number(k, *out)) return usage(std::string(k) + ": a positive integer");
    if (!number("--tile", tile)) return usage("--tile: a positive integer");
    // What only the flat format had, refused by name (the one-format migration's M5-3b, decided 2026-12-06).
    if (o.algo == "lu")
        return usage("--algo lu: the flat format retired, and a native csp 2 LU generator is v0.11.0; LU's csp 2 programs "
                     "at the corpus and fixture sizes are tests/program/csp2/lu_<size>_t<tile>.csp");
    if (a.count("--l3"))
        return usage("--l3 sized a flat program's L3; a csp 2 program takes its L3 from --target's deck (the flat format "
                     "retired)");
    if (a.count("--dataflow")) {
        const std::string& v = a["--dataflow"];
        if (v == "ws" || v == "is")
            return usage("--dataflow " + v + ": weight- and input-stationary are not in csp 2 yet (#395)");
        if (v != "os") return usage("--dataflow '" + v + "': os (output-stationary, csp 2's schedule)");
        a.erase("--dataflow");   // os is the schedule csp 2 writes
    }
    if (a.count("--place") && a["--place"] == "unfused")
        return usage("--place unfused: the unfused epilogue retired; csp 2 states fusion as an epilogue (combiner or "
                     "bm.egress)");
    if (a.count("--place") && a["--place"] == "str.drain") a["--place"] = "combiner";   // its deprecated spelling (#429)
    a["--distributed"] = "";   // every program is csp 2
    // A program bound to a mesh (#608): its own generator and its own text form.
    {
        if (o.algo != "matmul" && o.algo != "linear" && o.algo != "broadcast" && o.algo != "add" && o.algo != "rowsum" &&
            o.algo != "box3x3" && o.algo != "transpose" && o.algo != "chained" && o.algo != "append" && o.algo != "gather")
            return usage("--distributed writes matmul (P1), linear (P1 with its epilogue), broadcast (P5), add (P6), rowsum (P3), "
                         "box3x3 (P2), transpose (P7), chained (P8), append (P9) or gather (P4); --algo is '" + o.algo + "'");
        if (!a.count("--target")) return usage("--target is required: a dmm_mesh deployment, the mesh the program is bound to");
        const bool gemm = o.algo == "matmul" || o.algo == "linear";
        for (const auto& [k, v] : a) {
            const bool epilogue = k == "--requant" || k == "--requant-channels" || k == "--place" || k == "--format" ||
                                  k == "--orient" || k == "--stage-a" || k == "--sub" || k == "--l2-buffers" || k == "--preload";
            const bool shape = k == "--m" || k == "--n" || k == "--k" || k == "--tile-k";
            if (k != "--algo" && k != "--size" && k != "--tile" && k != "--target" && k != "--dtype" && k != "--distributed" &&
                k != "-o" && !(k == "--init" && o.algo == "matmul") && !((epilogue || shape) && gemm) &&
                !(k == "--act" && o.algo == "linear"))
                return usage(k + " does not apply to --distributed --algo " + o.algo);
        }
        if (a.count("--requant-channels") && !a.count("--requant")) return usage("--requant-channels goes with --requant");
        // A linear computes in fp32 unless it is requantized; a matmul is the KPU's own int8 case.
        const std::string dt = a.count("--dtype") ? a["--dtype"] : o.algo == "linear" && !a.count("--requant") ? "fp32" : "int8";
        if (dt != "int8" && dt != "fp32") return usage("--dtype: fp32 or int8");
        std::string text;
        try {
            const platform::DeploymentSpec spec = platform::read_spec_file(a["--target"]);
            // A program is written only if L-CA's receiving buffer can hold its tiles' results (#891): L-B runs it once
            // for the order L-CA plans in, and a sequence that can put more tiles of one phase in a node's receiver than
            // it holds is refused with the reason (docs/plans/result-path.md §3.3).
            // receiver_refusal's empty answer is a pass only for a program L-CA plans: for one it cannot (a structure
            // it refuses, or a feature it does not run, such as an int32 accumulator to requantize), the receiver is
            // not checked at all. Such a program is still written, for the levels that run it, with a note that says so
            // (CodeRabbit on #1022).
            const auto unplanned = [&](const csp::DistributedProgram& p) {
                if (std::string why = csp::validate_structure(p); !why.empty()) return why;
                return cycle::unsupported(p, spec.device(0));
            };
            const auto note_unchecked = [](const std::string& why) {
                std::cerr << "kpu-csp-gen: the schedule's results are not checked against L-CA's receiver: L-CA does not "
                             "run this program (" << why << ")\n";
            };
            const auto emit = [&](const csp::DistributedProgram& p) {
                if (std::string why = unplanned(p); !why.empty()) note_unchecked(why);
                else if (std::string why = cycle::receiver_refusal(p, spec.device(0)); !why.empty())
                    throw std::runtime_error("the schedule's results cannot be received at L-CA: " + why);
                return lang::print_distributed(p);
            };
            if (o.algo == "gather") {
                // P4 (#616): --size rows of a --size-row table, --tile wide, gathered and scattered by index.
                gen::DistributedGather g;
                g.m = g.table_rows = g.out_rows = static_cast<sw::kpu::program::Dim>(size);
                g.cols = g.tile = static_cast<sw::kpu::program::Dim>(tile);
                text = emit(gen::generate_distributed_gather(g, spec.device(0)));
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
                text = emit(gen::generate_distributed_append(g, spec.device(0)));
            } else if (o.algo == "chained") {
                // P8 (#614): E = (A . B) . D, every operand --size x --size, T = A . B fused in L2.
                gen::DistributedChainedGemm g;
                g.m = g.k = g.n = g.p = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = "fp32";
                text = emit(gen::generate_distributed_chained_gemm(g, spec.device(0)));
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
                text = emit(gen::generate_distributed_transpose(g, spec.device(0)));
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
                text = emit(gen::generate_distributed_box3x3(g, spec.device(0)));
            } else if (o.algo == "rowsum") {
                // P3 (#611): s = the sums of X's rows, --size x --size, chained west and broadcast back.
                gen::DistributedRowReduction g;
                g.m = g.n = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = emit(gen::generate_distributed_rowsum(g, spec.device(0)));
            } else if (o.algo == "add") {
                // P6 (#610): Z = X + Y, --size x --size, both operands streamed aligned into every node.
                gen::DistributedElementwise g;
                g.m = g.n = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = emit(gen::generate_distributed_add(g, spec.device(0)));
            } else if (o.algo == "broadcast") {
                // P5 (#609): a vector of --size elements in tiles of --tile, to every node. An int8
                // program's vector is int32, as a bias or a scale in its accumulator's system.
                gen::DistributedBroadcast g;
                g.length = static_cast<sw::kpu::program::Dim>(size);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                g.type = dt == "int8" ? "int32" : "fp32";
                text = emit(gen::generate_distributed_broadcast(g, spec.device(0)));
            } else {
                gen::DistributedGemm g;
                g.m = static_cast<sw::kpu::program::Dim>(dim_m);
                g.n = static_cast<sw::kpu::program::Dim>(dim_n);
                g.k = static_cast<sw::kpu::program::Dim>(dim_k);
                g.tile = static_cast<sw::kpu::program::Dim>(tile);
                if (a.count("--tile-k")) {   // #887: K's tile, so a call reduces more of K in the PEs
                    std::uint64_t tk = 0;
                    if (!number("--tile-k", tk)) return usage("--tile-k: a positive integer");
                    g.tile_k = static_cast<sw::kpu::program::Dim>(tk);
                }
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
                    std::uint64_t nb = 0;
                    if (!number("--l2-buffers", nb) || nb > 64)
                        return usage("--l2-buffers is 1 (single buffering), 2 (double) or more, up to 64 rounds");
                    g.l2_buffers = static_cast<int>(nb);
                }
                g.stage_a = a.count("--stage-a") > 0;
                g.preload = a.count("--preload") > 0;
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
                // Schedule to the drain (#953): the result path writes one L2 row an array clock, so a call's result
                // tile (a 64 x 64 int32 tile is 256 rows) must be written before the calls after it fill the
                // Combiner's FIFOs. --tile-k given is kept, and refused if it does not fit. Without it, K's tile is the
                // first of --tile (as is, a partial last call when it does not divide K, as before #953), then 2 --tile,
                // 4 --tile, ... dividing K, then K, that the generator can place and whose schedule L-CA's receiver takes: a longer reduction a call gives each result tile the time to
                // drain, and needs fewer L3 slots.
                if (a.count("--tile-k")) {
                    text = emit(gen::generate_distributed_gemm(g, spec.device(0)));
                } else {
                    using sw::kpu::program::Dim;
                    const Dim K = g.k;
                    std::vector<Dim> ks{0};   // 0 is --tile
                    for (std::uint64_t t = 2ull * g.tile; t < K; t *= 2)
                        if (K % t == 0) ks.push_back(static_cast<Dim>(t));
                    if (K > g.tile && (ks.size() == 1 || ks.back() != K)) ks.push_back(K);
                    std::string placed, received;   // --tile's own error, and the first refusal: what is reported
                    Dim chosen = 0;
                    for (const Dim tk : ks) {
                        g.tile_k = tk;
                        csp::DistributedProgram p;
                        try {
                            p = gen::generate_distributed_gemm(g, spec.device(0));
                        } catch (const gen::DistributedGenError& e) {
                            if (tk == 0) placed = e.what();
                            continue;
                        }
                        if (const std::string un = unplanned(p); !un.empty()) {
                            // Nothing to choose by: L-CA does not run it, so --tile (the first placed) is kept, as before.
                            note_unchecked(un);
                            text = lang::print_distributed(p);
                            chosen = tk;
                            break;
                        }
                        const std::string why = cycle::receiver_refusal(p, spec.device(0));
                        if (why.empty()) {
                            text = lang::print_distributed(p);
                            chosen = tk;
                            break;
                        }
                        if (received.empty()) received = why;
                    }
                    if (text.empty() && received.empty()) throw std::runtime_error(placed);   // nothing could be placed
                    if (text.empty())
                        throw std::runtime_error(
                            "the schedule's results cannot be received at L-CA: " + received + "; and no K tile of " +
                            std::to_string(g.tile) + " to " + std::to_string(K) + " gives each result tile the time " +
                            "to drain at one L2 row an array clock (#953)");
                    if (chosen != 0)
                        std::cerr << "kpu-csp-gen: K's tile is " << chosen << ", not --tile's " << g.tile << ": "
                                  << (received.empty() ? "a shorter one is not placed (" + placed + ")"
                                                       : std::string("with a shorter one, the results outrun the L2's writes (#953)"))
                                  << "\n";
                }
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
}
