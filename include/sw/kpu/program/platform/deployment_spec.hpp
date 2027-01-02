// ============================================================================
// include/sw/kpu/program/platform/deployment_spec.hpp
// A deployment is DATA, not code (ADR 0002 §3.5).
//
// THIS IS THE DEVICE DESCRIPTION, not a fifth one. The repo already described a
// machine in four places — `driver::DeviceSpec` (CLI flags), `DeviceDescriptor`
// (what the executors schedule on), `Placement` (which compute tiles), and the ADR's
// JSON sketch (nothing yet). Adding a peer to those would repeat, one layer up, the
// mistake this program exists to undo: four disconnected engines, each with its own
// notion of the machine.
//
// So `DeploymentSpec` is the description and the others become VIEWS of it:
//
//   spec.device_view(i)  ->  DeviceDescriptor   for the levels that need only counts
//                                               and bandwidths (L-B, L-T1)
//   driver::DeviceSpec   ->  DeploymentSpec     the CLI builds a spec, not a descriptor
//   Placement                                   stays separate: it is a property of a
//                                               RUN, not of the machine
//
// The spec is a strict SUPERSET of what any level models today — L3 banks, L2 banks
// per compute tile, L1 vectors and DMA burst belong to the §3.3 resource vocabulary,
// which is L-T2's work (#283). The projection therefore loses fields, and a level
// must SAY which ones it ignored rather than ignoring them quietly (see
// `unmodelled_fields` in driver/execution_level.hpp). That is the same discipline as
// `not_implemented_reason`: this tool already refuses to let a clean report be
// mistaken for full coverage, and a deployment field that silently evaporates is
// exactly that mistake one layer down.
//
// WHY THE UNMODELLED FIELDS ARE `std::optional`. Absent means "not declared", and a
// default value is not a declaration. Without that distinction every run would
// report four unmodelled fields forever, the report would become noise, and noise is
// how a real one gets missed. Optionality is how the spec says "I meant this".
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/characterize/device_model.hpp>
#include <sw/kpu/program/platform/digest.hpp>
#include <sw/kpu/program/numeric.hpp>
#include <sw/kpu/schedule/schedule_derivation.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <string>
#include <vector>

namespace sw::kpu::program::platform {

// The operations a vector unit (movers.vector.bm, combiner) can list: the CSP language's (VeOp,
// csp/vocabulary.hpp), the requantization's scale and the block formats among them. A deployment
// that cannot name them cannot declare the Combiner a requantized or block-format program needs.
// test_deployment_spec checks this list against parse_veop.
inline const std::vector<std::string> kVectorOps = {"add", "relu", "gelu", "silu", "atan", "mxint8", "mxfp8", "scale"};
inline std::string vector_op_names() {
    std::string s;
    for (const std::string& op : kVectorOps) s += (s.empty() ? "" : ", ") + op;
    return s;
}

using characterize::DeviceDescriptor;
using characterize::Topology;

// ----------------------------------------------------------------------------
// One device
// ----------------------------------------------------------------------------
struct DeviceSpecification {
    // A name, because the naming map (#282 increment 3) addresses resources as
    // (device, kind, instance, offset) and a positional index is not a name.
    std::string name = "dev0";
    std::string topology = "single";            // single | news | checkerboard | dmm_mesh
    Dim compute_tiles = 1;
    double macs_per_cycle = 256.0;              // ONE compute tile's throughput
    // ONE compute tile's systolic array, in PEs (docs/plans/l2-reuse-and-fabric-pipeline-view.md
    // §3.1): pe_rows x pe_cols == macs_per_cycle. Absent = not declared, and L-T1 times a call
    // as one leg at macs_per_cycle, as before. Declared, L-T1 times an accumulator's gemm chain
    // as an output-stationary wavefront: operands in, results draining north on their own links.
    // Not `array`, which is the grid of compute tiles.
    struct Fabric {
        std::optional<Dim> pe_rows, pe_cols;
        // The dataflow a reduction uses when its program names none (#395): os, ws or is.
        // Undeclared: os. Written only when declared, so existing specs keep their digests.
        std::optional<std::string> dataflow;
    } fabric;
    // The fabric's operand width (compute_tile.fabric.element_bytes). Not a tile's bytes: the timed levels size a
    // tile from its operand's number system, as L-CA does (csp::tile_bytes, #786, #415).
    Dim element_bytes = 4;

    // The RTL systolic tile's own configuration (#396): what the KPU RTL generator builds for
    // one compute tile (kpugen SystolicConfig), so a deployment derived from its KPUArchitecture
    // states the same machine. Declared or not at all. No level models these yet; each level
    // reports them as declared but not modelled (SpecField::Systolic).
    struct Systolic {
        std::string dataflow;                   // output_stationary | weight_stationary | input_stationary
        Dim input_bits = 0, weight_bits = 0, acc_bits = 0;
        // The PE array's grouping: grid_rows x grid_cols PE tiles of tile_rows x tile_cols PEs.
        Dim grid_rows = 0, grid_cols = 0, tile_rows = 0, tile_cols = 0;
        Dim l2_slots = 0, acc_slots = 0;        // the tile's L2 (scratchpad) and accumulator slots
        Dim sp_banks = 0, sp_rows_per_bank = 0; // the scratchpad: banks, rows of grid_cols*tile_cols inputs
        Dim acc_banks = 0, acc_rows_per_bank = 0;
        Dim spad_read_delay = 0, acc_latency = 0;   // read latencies, cycles
        std::string sp_macro, acc_macro;        // the memory macros' circuit class (sram_hd, sram_hp, ...)
    };
    std::optional<Systolic> systolic;

    // DMA: DRAM <-> L3.
    struct Dma {
        Dim engines = 1;
        double bytes_per_cycle = 64.0;          // PER ENGINE (§6.3: per lane, always)
        std::optional<Dim> burst_bytes;         // §3.3 resource vocabulary — L-T2
        // Bursts each engine keeps in flight (docs/plans/dram-bank-model.md step 3, Q6:
        // spec-wide). Little's law sizes it: engines x window >= the bursts a controller
        // needs in flight to keep its channels busy. Needs memory.dram (bursts need a burst
        // size and an address map). Absent = a tile is one request to the controller.
        std::optional<Dim> window;
    } dma;

    // L3. `tiles` and `capacity_tiles` are DIFFERENT THINGS and conflating them would
    // be a silently wrong machine: `tiles` is how many L3 modules exist (what the
    // naming map enumerates), `capacity_tiles` is how many tile-sized buffers the
    // whole L3 holds (what the credit model bounds). `DeviceDescriptor::l3_tiles` is
    // the CAPACITY, despite its name.
    struct L3 {
        std::optional<Dim> tiles;               // how many L3 modules — naming map
        std::optional<Dim> banks;               // §3.3 — L-T2
        Dim capacity_tiles = 0;                 // 0 = unbounded; modelled at L-T1
    } l3;

    struct L2 { std::optional<Dim> banks_per_tile; } l2;   // §3.3 — L-T2
    struct L1 { std::optional<Dim> vectors; } l1;          // §3.3 — L-T2

    // Movers, per CSP process. Lanes belong to the process and are shared between
    // directions; there is no collapsed hop and no aggregate movement pool.
    struct Movers {
        Dim block_movers = 1;
        double bm_bytes_per_cycle = 128.0;      // per mover, L3 <-> L2
        Dim streamers = 1;
        double str_bytes_per_cycle = 256.0;     // per streamer, L2 <-> L1
        Dim noc_links = 0;                      // 0 = no L3 <-> L3 path
        double noc_bytes_per_cycle = 128.0;     // per link

        // A vector unit at a mover site (docs/plans/csp-language.md §3.4, decision Q5): the
        // tile-context operations it runs on a tile in flight. Absent = the site has none, and
        // a program that places a stage there is refused. `ops` names what it runs ("add",
        // "relu", "gelu", "silu", "atan"); atan needs a transcendental unit, so a machine may
        // have it at one site and not another.
        struct VectorUnit {
            Dim lanes = 16;                     // elements per cycle at rate 1
            double rate = 1.0;                  // operations per lane per cycle
            std::vector<std::string> ops;
        };
        std::optional<VectorUnit> bm_vector;    // on each BlockMover: bm.egress, bm.ingress
    } movers;

    // The COMBINER (docs/01-architecture/combiner.md, #429): the vector unit on the tile's
    // L1 -> L2 result path, where a program's `@ combiner` stages run. Absent = the machine has
    // none, and a program that places a stage there is refused. Before #429 it was the
    // streamer's vector unit, `movers.vector.str`, which the reader still accepts (deprecated).
    std::optional<Movers::VectorUnit> combiner;

    // The PHYSICAL SHAPE (#286 step 1; array_layout.hpp). All optional, all additive (R8):
    // absent means "not declared", and a deployment without them is exactly as valid as
    // before. They are what lets the naming map name a BlockMover by the L3 edge it sits on
    // and a DMA engine by the memory controller it hangs off.
    //
    //   array.rows/cols     the checkerboard's grid; absent = derived (squarest even grid)
    //   memory.controllers  how many memory controllers; dma.engines are split evenly
    //   cpu.harts           the attached RV64 orchestrator's harts (ADR 0003)
    struct Array { std::optional<Dim> rows, cols; } array;
    //
    //   memory.dram         the DRAM behind the controllers and how an address lands in it
    //                       (docs/plans/dram-bank-model.md §3.1). Absent = no geometry
    //                       declared, and the controller model keeps its built-in mapping.
    //   memory.controller_ghz  the memory controllers' clock (#618, decided 2026-11-28): the DMA
    //                       engines and the periphery ring run on it, so a DMA flow crosses one
    //                       clock domain, at its edge port. Absent = kDefaultControllerGhz, half
    //                       the DRAM clock, the usual controller-to-DRAM ratio
    //                       (controller_ghz()).
    //   memory.write_batch, memory.read_idle_clocks  the controllers' write batching (the user's,
    //                       2026-11-29; docs/plans/dma-gather-scatter.md §3.6): reads have priority
    //                       until write_batch (4 to 8) writes are pending, or no read has been pending
    //                       for read_idle_clocks (0 to 15) clocks. Absent = 4 and 0.
    struct Memory {
        std::optional<Dim> controllers;
        std::optional<double> controller_ghz;
        std::optional<Dim> write_batch;
        std::optional<Dim> read_idle_clocks;
        // One XOR fold of the address map: the low `bits` bits of field `into` are XORed
        // with bits [from_lsb, from_lsb + bits) of field `from`. `from` is never itself
        // folded into, so decode and encode stay inverses (dram_problem() enforces it).
        struct XorFold {
            std::string into, from;
            Dim bits = 0;
            Dim from_lsb = 0;
        };
        // Every count is a power of two, because each one is a bit field of the address.
        // The map lists the fields low -> high ABOVE the burst offset:
        //   co  burst within the page (page_bytes / burst_bytes)    ch  channel per controller
        //   rk  rank                  bg  bank group                ba  bank within its group
        //   mc  memory controller (memory.controllers, else 1)      ro  row
        // `ro` takes whatever capacity_bytes leaves, so the map covers the capacity exactly.
        struct Dram {
            std::string technology = "lpddr5x";
            Dim channels = 2;                   // per controller: x16 channels, so 2 = 32-bit
            Dim channel_width_bits = 16;
            Dim ranks = 1;
            Dim bank_groups = 4;
            Dim banks_per_group = 4;
            Dim page_bytes = 2048;              // row-buffer size, per channel
            Dim burst_bytes = 64;
            Dim data_rate_mtps = 8533;
            std::uint64_t capacity_bytes = 0;   // top of memory; required, a power of two
            std::string map = "co:ch:rk:bg:ba:mc:ro";
            std::vector<XorFold> xor_folds;
        };
        std::optional<Dram> dram;
    } memory;
    struct Cpu { std::optional<Dim> harts; } cpu;

    // The NoC's store-and-forward hubs and fold-end port controllers
    // (docs/plans/noc-port-arbitration.md §3.1). Absent = not declared; no level models it
    // until the CSP hub and port processes are wired into the executor (plan step 4b).
    //   hub_buffer_blocks          block buffers per hub, split evenly over its 4 ring inputs;
    //                              at least two per input, one for the block and one for the
    //                              bubble that keeps every ring moving (§3.5)
    //   port.input_queue_blocks    per attached DMA engine: blocks waiting to be injected
    //   port.output_queue_blocks   per attached DMA engine: blocks ejected toward it;
    //                              0 = derived from the DMA write latency (§3.4)
    //   port.arbitration           ring-through traffic first, then the oldest queued head
    //                              (greedy, stateless; decided on review, Q2/Q3)
    struct Noc {
        Dim hub_buffer_blocks = 8;
        struct Port {
            Dim input_queue_blocks = 2;
            Dim output_queue_blocks = 0;
            std::string arbitration = "ring_first_oldest";
        } port;
    };
    std::optional<Noc> noc;

    // THE PERIPHERY NETWORK of a `dmm_mesh` (docs/plans/distributed-csp-programs.md §2, §3.1; #604).
    // The mesh is one hop between neighbouring nodes, each an L3 tile with its own compute tile.
    // The memory PHYs sit around the chip's edge, and a DMA engine may have to feed a node on the
    // far side, so the DMA engines and the mesh's edge ports both attach to one network around
    // the mesh. It runs on the memory controllers' clock, carries DMA flows only (decided
    // 2026-11-27), and is push only. Absent on a dmm_mesh = the defaults below.
    //   topology        "ring"; Clos and others are hypotheses (#603), not yet accepted
    //   queue_blocks    blocks per stop input; at least two, one for the block and one for the
    //                   bubble that keeps a ring moving
    //   mc_after_port   memory controller m's stop follows edge port mc_after_port[m] on the
    //                   ring (ports are numbered clockwise from the NW corner; mesh_layout.hpp).
    //                   Empty = spread evenly. Strictly increasing when declared.
    struct Periphery {
        std::string topology = "ring";
        Dim queue_blocks = 2;
        std::vector<Dim> mc_after_port;
    };
    std::optional<Periphery> periphery;

    // THE CLUSTER of a `dmm_mesh` (#635; docs/plans/distributed-csp-programs.md §3.1): the spec every
    // node shares, as the SoC hierarchy has it -- SoC -> cluster -> sub-cluster -> resource. A node is
    // an L3 tile and its compute tile. The L3 tile holds, and its BlockMovers drive the NoC and the L2
    // traffic; the compute tile feeds and computes: its L2, the Streamers (L2 -> L1), its L1, the
    // fabric and the Combiner (L1 -> L2). On a dmm_mesh this is the ONE place those resources are
    // written: the flat fields above (compute_tiles, macs_per_cycle, l3, l2, l1, movers, combiner,
    // fabric) are derived from it (derive_mesh_views), never written, and a spec whose flat fields
    // disagree with its cluster is refused (mesh_problem).
    struct Cluster {
        struct L3Tile {
            Dim capacity_tiles = 16;            // slots in ONE L3 tile
            Dim slot_bytes = 4096;              // each slot's bytes (#759): a tile of at most this, padded to beats
            Dim banks = 4;
            Dim bank_ports = 1;                 // concurrent accesses per bank
            struct BlockMovers {                // eight of them (mesh_layout.hpp), one CSP each
                double bytes_per_cycle = 64.0;
                std::optional<Movers::VectorUnit> vector;   // bm.egress / bm.ingress stages
            } block_movers;
            Dim noc_ports = 4;                  // one per NEWS link, each in and out
            Dim l2_ports = 4;                   // feeds a, b, x in; the drain out
        } l3_tile;
        struct ComputeTile {
            // Each L2 slot: `rows_per_slot` rows of `row_bytes` (#759). One vector an L2 row (block-algebra-programs.md
            // step 1b): the row is the square array's side of its MAC's operands (#941, l2_row_bytes_of: the default
            // 64 x 64 int8 array's 64 bytes), and a slot holds a residency's tile sequence, lane m's vector v in row
            // v·D + m (cycle/compute/l2_program.hpp). The rows per slot are a capacity; the row's width is the array's.
            // `sram` (docs/plans/l2-bank-architecture.md, Design B, decided 2027-01-01): the L2 built from SRAM macros
            // in bank groups. `macro` "1r1w", a two-port macro, one read and one write a bank a clock; `group` banks a
            // group; `slot_groups` each slot's group, fixed hardware (the program chooses slots, not the map). Absent:
            // the slot-major interleave over every bank, of 2 read ports and 1 write port a bank, as before.
            struct L2 {
                Dim slots = 8; Dim banks = 4; Dim rows_per_slot = 64; Dim row_bytes = 64;
                struct Sram {
                    std::string macro = "1r1w";
                    Dim group = 4;
                    std::vector<Dim> slot_groups;
                };
                std::optional<Sram> sram;
            } l2;
            struct Streamers { Dim count = 1; double bytes_per_cycle = 256.0; } streamers;
            struct L1 { Dim vectors = 2; } l1;
            // `mac`: the PE array's multiply-accumulate, by its operands' number system: "int8" (int8 x int8
            // -> int32, with wrap) or "fp32" (fp32 x fp32 -> fp32, fused: docs/plans/lu-at-lca.md, Q5).
            // `schedules` (#915; docs/plans/space-time-schedule.md, step 3, decision Q1): the space-time maps the PE
            // array runs, as vectors, (τ, u) over a matmul's (i, j, k). Empty: the one entry `dataflow` names, so a deck
            // without the field reads and writes as before. `dataflow` names an entry: one of them holds its operand
            // (os: u = (0, 0, 1), ws: (1, 0, 0), is: (0, 1, 0)). Each is checked against the PE links when the deck is
            // read (cluster_problem: schedule::derive with matmul's RDG and Links::pe_array()).
            struct Schedule {
                schedule::Vec3 tau{1, 1, 1};
                schedule::Vec3 u{0, 0, 1};
                bool operator==(const Schedule& o) const { return tau == o.tau && u == o.u; }
            };
            struct Fabric {
                Dim pe_rows = 64; Dim pe_cols = 64; std::string dataflow = "os"; Dim element_bytes = 4;
                std::string mac = "int8";
                std::vector<Schedule> schedules;
                // The projection `dataflow` names: what it holds in place. Empty for a name that is not os, ws or is.
                static std::optional<schedule::Vec3> projection_of(const std::string& name) {
                    if (name == "os") return schedule::Vec3{0, 0, 1};
                    if (name == "ws") return schedule::Vec3{1, 0, 0};
                    if (name == "is") return schedule::Vec3{0, 1, 0};
                    return std::nullopt;
                }
                // The maps the array runs: `schedules`, or the entry `dataflow` names when it is empty.
                [[nodiscard]] std::vector<Schedule> maps() const {
                    if (!schedules.empty()) return schedules;
                    return {Schedule{{1, 1, 1}, projection_of(dataflow).value_or(schedule::Vec3{0, 0, 1})}};
                }
            } fabric;
            std::optional<Movers::VectorUnit> combiner;
        } compute_tile;
    };
    std::optional<Cluster> cluster;

    // THE NoC CLUSTER of a `dmm_mesh`: the one-hop mesh links and the credit network. Absent = the
    // defaults. (The checkerboard's folded torus is `noc` above.)
    struct MeshNoc {
        double link_bytes_per_cycle = 64.0;
        Dim link_queue_blocks = 2;              // per link: blocks in flight
        Dim credit_queue = 2;                   // per credit link
    };
    std::optional<MeshNoc> mesh_noc;

    // Analytical-harness coefficients. The executors do not use these; the
    // first-order model is a different tier with a different job.
    struct Analytical {
        double bytes_per_cycle = 64.0;
        double pj_per_mac = 1.0;
        double pj_per_byte = 20.0;
    } analytical;
};

// ----------------------------------------------------------------------------
// The deployment
// ----------------------------------------------------------------------------
// MULTI-DEVICE FROM THE START. The backdoor (#284) requires every resource to be
// addressable and the naming map spans devices (§3.4, §6.4), so a single-device
// deployment is a list with one device in it — one index now, instead of a format
// migration later.
struct DeploymentSpec {
    std::vector<DeviceSpecification> devices{DeviceSpecification{}};

    Dim device_count() const { return static_cast<Dim>(devices.size()); }

    const DeviceSpecification& device(Dim i) const { return devices.at(i); }
    DeviceSpecification& device(Dim i) { return devices.at(i); }

    // Index of a named device, or devices.size() if there is none.
    std::size_t index_of(const std::string& name) const {
        for (std::size_t i = 0; i < devices.size(); ++i)
            if (devices[i].name == name) return i;
        return devices.size();
    }

    // Empty when valid; otherwise the first problem, phrased for a user who wrote a
    // spec file. Checked rather than trusted: a spec with zero compute tiles or a
    // zero bandwidth would divide by zero deep inside an executor, where the message
    // names an executor internal instead of the field that was wrong.
    std::string validate() const;

    // The projection onto what L-B and L-T1 schedule. Loses every field marked "L-T2"
    // above, which is why a caller reports them (see unmodelled_fields).
    DeviceDescriptor device_view(Dim i = 0) const;

    std::string label(Dim i = 0) const {
        return devices.empty() ? std::string("<no devices>")
                               : device_view(i).label() +
                                     (devices.size() > 1
                                          ? "/x" + std::to_string(devices.size())
                                          : std::string());
    }
};

inline bool known_topology_name(const std::string& t) {
    return t == "single" || t == "news" || t == "checkerboard" || t == "dmm_mesh";
}

// A device name is also an ADDRESS: the naming map spells a resource
// "<device>/cf[2]/l2[3]+64" (resource_map.hpp), so these four characters are the grammar
// and a name containing one would be unparseable. Enforced in validate(), because a device
// nothing can address is a device the backdoor (#284) cannot reach -- and finding that out
// at the first backdoor write is far worse than finding it at deployment.
inline constexpr const char* kAddressReservedChars = "/[]+";

// Every double in a spec has to survive the JSON round trip, and a non-finite one does not:
// it serializes as `null`. So "finite" is a representability requirement, not a taste.
inline bool finite_positive(double v) { return std::isfinite(v) && v > 0.0; }
inline bool finite_non_negative(double v) { return std::isfinite(v) && v >= 0.0; }

inline constexpr const char* kFinitePos = " must be finite and positive";
inline constexpr const char* kFiniteNonNeg = " must be finite and non-negative";

// ----------------------------------------------------------------------------
// NoC hubs and ports (docs/plans/noc-port-arbitration.md §3.1)
// ----------------------------------------------------------------------------
inline constexpr Dim kNocHubInputs = 4;   // a hub's links: two per torus dimension

inline bool known_noc_arbitration(const std::string& a) { return a == "ring_first_oldest"; }

// Empty when the device declares no NoC or a consistent one; otherwise the first problem.
// The memory controllers' clock: declared, or the default (memory.controller_ghz).
inline constexpr double kDefaultControllerGhz = 1.6;
inline double controller_ghz(const DeviceSpecification& d) {
    return d.memory.controller_ghz.value_or(kDefaultControllerGhz);
}

inline std::string noc_problem(const DeviceSpecification& d) {
    if (!d.noc) return {};
    const auto& n = *d.noc;
    if (d.topology != "checkerboard")
        return "noc applies to the checkerboard's folded torus, not the '" + d.topology +
               "' topology";
    if (n.hub_buffer_blocks < 2 * kNocHubInputs || n.hub_buffer_blocks % kNocHubInputs != 0)
        return "noc.hub_buffer_blocks (" + std::to_string(n.hub_buffer_blocks) +
               ") must be a multiple of the hub's " + std::to_string(kNocHubInputs) +
               " inputs and at least two per input: one for the block, one for the bubble";
    if (n.port.input_queue_blocks == 0)
        return "noc.port.input_queue_blocks must be at least 1: an engine needs a slot to push "
               "into before the port can inject its block";
    if (!known_noc_arbitration(n.port.arbitration))
        return "noc.port.arbitration '" + n.port.arbitration + "' is not one of ring_first_oldest";
    return {};
}

// ----------------------------------------------------------------------------
// DRAM geometry (docs/plans/dram-bank-model.md §3.1)
// ----------------------------------------------------------------------------
// The address-map field names, in no particular order; a map lists each exactly once.
inline const std::vector<std::string>& dram_map_fields() {
    static const std::vector<std::string> f = {"co", "ch", "rk", "bg", "ba", "mc", "ro"};
    return f;
}

inline bool known_dram_technology(const std::string& t) {
    return t == "lpddr5" || t == "lpddr5x" || t == "ddr5" || t == "hbm2" || t == "hbm3" ||
           t == "gddr6" || t == "gddr7";
}

inline bool power_of_two(std::uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }

inline unsigned log2_exact(std::uint64_t v) {
    unsigned n = 0;
    while (v > 1) { v >>= 1; ++n; }
    return n;
}

// The map split into its fields, or empty when a field is unknown, repeated or missing.
inline std::vector<std::string> split_dram_map(const std::string& map) {
    std::vector<std::string> out;
    std::size_t at = 0;
    while (at <= map.size()) {
        const std::size_t colon = std::min(map.find(':', at), map.size());
        out.push_back(map.substr(at, colon - at));
        at = colon + 1;
    }
    const auto& known = dram_map_fields();
    if (out.size() != known.size()) return {};
    for (const std::string& f : known)
        if (std::count(out.begin(), out.end(), f) != 1) return {};
    return out;
}

// Bit width of each map field, keyed by name, for a device whose dram is declared and whose
// counts are powers of two. `ro` may come out negative when the capacity is too small for the
// rest of the geometry, which dram_problem() refuses.
inline std::map<std::string, int> dram_field_bits(const DeviceSpecification& d) {
    const auto& m = *d.memory.dram;
    std::map<std::string, int> w;
    w["co"] = static_cast<int>(log2_exact(m.page_bytes / m.burst_bytes));
    w["ch"] = static_cast<int>(log2_exact(m.channels));
    w["rk"] = static_cast<int>(log2_exact(m.ranks));
    w["bg"] = static_cast<int>(log2_exact(m.bank_groups));
    w["ba"] = static_cast<int>(log2_exact(m.banks_per_group));
    w["mc"] = static_cast<int>(log2_exact(d.memory.controllers.value_or(1)));
    int below = static_cast<int>(log2_exact(m.burst_bytes));
    for (const auto& [k, v] : w) below += v;
    w["ro"] = static_cast<int>(log2_exact(m.capacity_bytes)) - below;
    return w;
}

// Empty when the device declares no DRAM or a consistent one; otherwise the first problem.
inline std::string dram_problem(const DeviceSpecification& d) {
    if (!d.memory.dram) return {};
    const auto& m = *d.memory.dram;
    const std::string w = "memory.dram";
    if (!known_dram_technology(m.technology))
        return w + ".technology '" + m.technology +
               "' is not one of lpddr5 | lpddr5x | ddr5 | hbm2 | hbm3 | gddr6 | gddr7";
    if (m.channel_width_bits == 0) return w + ".channel_width_bits must be non-zero";
    if (m.data_rate_mtps == 0) return w + ".data_rate_mtps must be non-zero";
    const std::pair<const char*, std::uint64_t> counts[] = {
        {"channels", m.channels},       {"ranks", m.ranks},
        {"bank_groups", m.bank_groups}, {"banks_per_group", m.banks_per_group},
        {"page_bytes", m.page_bytes},   {"burst_bytes", m.burst_bytes},
        {"capacity_bytes", m.capacity_bytes}};
    for (const auto& [name, v] : counts)
        if (!power_of_two(v))
            return w + "." + name + " (" + std::to_string(v) +
                   ") must be a non-zero power of two, because it is a bit field of the address";
    if (d.memory.controllers && !power_of_two(*d.memory.controllers))
        return "memory.controllers (" + std::to_string(*d.memory.controllers) +
               ") must be a power of two when memory.dram is declared, because the map "
               "interleaves controllers by address bits";
    if (m.page_bytes < m.burst_bytes)
        return w + ".page_bytes (" + std::to_string(m.page_bytes) +
               ") is smaller than a burst (" + std::to_string(m.burst_bytes) + ")";
    if (split_dram_map(m.map).empty())
        return w + ".map '" + m.map + "' must list each of co, ch, rk, bg, ba, mc, ro exactly "
               "once, separated by ':'";
    const auto bits = dram_field_bits(d);
    if (bits.at("ro") < 0)
        return w + ".capacity_bytes (" + std::to_string(m.capacity_bytes) +
               ") is smaller than one row across every controller, channel, rank and bank";
    if (d.dma.burst_bytes && *d.dma.burst_bytes % m.burst_bytes != 0)
        return "dma.burst_bytes (" + std::to_string(*d.dma.burst_bytes) +
               ") must be a whole number of DRAM bursts (" + std::to_string(m.burst_bytes) + ")";
    for (std::size_t i = 0; i < m.xor_folds.size(); ++i) {
        const auto& f = m.xor_folds[i];
        const std::string at = w + ".xor_folds[" + std::to_string(i) + "]";
        if (!bits.count(f.into) || !bits.count(f.from))
            return at + " names an unknown field (into '" + f.into + "', from '" + f.from + "')";
        if (f.into == f.from) return at + " folds a field into itself";
        if (f.bits == 0) return at + ".bits must be non-zero";
        // Compared in 64 bits: casting a Dim to int turns 2^32 - 1 into -1, which passes any
        // width, and from_lsb + bits in 32 bits can wrap below a width it exceeds.
        if (std::uint64_t{f.bits} > static_cast<std::uint64_t>(bits.at(f.into)))
            return at + " folds " + std::to_string(f.bits) + " bits into '" + f.into +
                   "', which has " + std::to_string(bits.at(f.into));
        if (std::uint64_t{f.from_lsb} + f.bits > static_cast<std::uint64_t>(bits.at(f.from)))
            return at + " reads bits [" + std::to_string(f.from_lsb) + ", " +
                   std::to_string(std::uint64_t{f.from_lsb} + f.bits) + ") of '" + f.from + "', which has " +
                   std::to_string(bits.at(f.from));
        // A field that is both folded into and folded from would make decode depend on the
        // order of the folds, and encode would no longer invert it.
        for (const auto& g : m.xor_folds)
            if (g.into == f.from)
                return at + " reads '" + f.from + "', which another fold writes; a field is "
                       "folded into or from, never both";
    }
    return {};
}

// ----------------------------------------------------------------------------
// The DMM mesh and its periphery (docs/plans/distributed-csp-programs.md §3.1)
// ----------------------------------------------------------------------------
inline bool known_periphery_topology(const std::string& t) { return t == "ring"; }

inline bool same_vector_unit(const std::optional<DeviceSpecification::Movers::VectorUnit>& a,
                             const std::optional<DeviceSpecification::Movers::VectorUnit>& b) {
    if (a.has_value() != b.has_value()) return false;
    return !a || (a->lanes == b->lanes && a->rate == b->rate && a->ops == b->ops);
}

// The fields L-B, L-T1, the naming map and the floorplan read, derived from a dmm_mesh's hierarchy
// (array, cluster, noc, memory.dma): one owner per resource, and these are its views. Called by the
// reader; a spec built in C++ calls it after filling the hierarchy.
inline void derive_mesh_views(DeviceSpecification& d) {
    if (d.topology != "dmm_mesh" || !d.cluster || !d.array.rows || !d.array.cols) return;
    const auto& c = *d.cluster;
    const Dim nodes = *d.array.rows * *d.array.cols;
    d.compute_tiles = nodes;
    d.l3.tiles = nodes;
    d.l3.banks = c.l3_tile.banks;
    d.l3.capacity_tiles = c.l3_tile.capacity_tiles * nodes;
    d.l2.banks_per_tile = c.compute_tile.l2.banks;
    d.l1.vectors = c.compute_tile.l1.vectors;
    d.fabric.pe_rows = c.compute_tile.fabric.pe_rows;
    d.fabric.pe_cols = c.compute_tile.fabric.pe_cols;
    d.fabric.dataflow = c.compute_tile.fabric.dataflow;
    d.macs_per_cycle = static_cast<double>(c.compute_tile.fabric.pe_rows) * c.compute_tile.fabric.pe_cols;
    d.element_bytes = c.compute_tile.fabric.element_bytes;
    d.movers.block_movers = 8 * nodes;
    d.movers.bm_bytes_per_cycle = c.l3_tile.block_movers.bytes_per_cycle;
    d.movers.bm_vector = c.l3_tile.block_movers.vector;
    d.movers.streamers = c.compute_tile.streamers.count * nodes;
    d.movers.str_bytes_per_cycle = c.compute_tile.streamers.bytes_per_cycle;
    const DeviceSpecification::MeshNoc n = d.mesh_noc.value_or(DeviceSpecification::MeshNoc{});
    d.movers.noc_bytes_per_cycle = n.link_bytes_per_cycle;
    d.movers.noc_links = 2 * (*d.array.rows * (*d.array.cols - 1) + *d.array.cols * (*d.array.rows - 1));
    d.combiner = c.compute_tile.combiner;
}

// The L2 row the data path ties to the array (#941): the array's side of the mac's operands. A deck states its
// row; cluster_problem refuses one that differs.
inline Dim l2_row_bytes_of(const DeviceSpecification::Cluster::ComputeTile::Fabric& f) {
    return f.pe_rows * ((Dim(numeric::get(f.mac).bits) + 7) / 8);
}

// The same compute tile with another MAC: its operands' width changes, and with it the L2 row the array's side
// of them takes (#941). The way to run another number system on a deck: never set the mac alone.
inline void set_mac(DeviceSpecification::Cluster::ComputeTile& k, const std::string& mac) {
    k.fabric.mac = mac;
    k.l2.row_bytes = l2_row_bytes_of(k.fabric);
}

// Empty when a dmm_mesh's cluster and NoC cluster are consistent resources, and its flat fields are
// the views derived from them; otherwise the first problem, naming the field.
inline std::string cluster_problem(const DeviceSpecification& d) {
    if (!d.cluster) return "a dmm_mesh declares its cluster: the L3 tile and the compute tile every node is made of";
    const auto& c = *d.cluster;
    const auto& t = c.l3_tile;
    const auto& k = c.compute_tile;
    if (t.capacity_tiles == 0) return "cluster.l3_tile.capacity_tiles must be non-zero";
    // The slots' sizes (#759), as the reader checks them, so a spec built in C++ is held to the same rule.
    if (t.slot_bytes == 0 || t.slot_bytes % 64 != 0)
        return "cluster.l3_tile.slot_bytes is " + std::to_string(t.slot_bytes) + "; an L3 slot is whole 64-byte beats";
    // A row is whole 64-byte beats, or (an array narrower than a beat, #993) a part of one that divides it.
    if (k.l2.rows_per_slot == 0 || k.l2.row_bytes == 0 || (k.l2.row_bytes % 64 != 0 && 64 % k.l2.row_bytes != 0))
        return "cluster.compute_tile.l2 has " + std::to_string(k.l2.rows_per_slot) + " rows of " + std::to_string(k.l2.row_bytes) +
               " bytes a slot; both non-zero, a row whole 64-byte beats or dividing one";
    // The derived totals are 32-bit: check them in 64 before they are formed.
    if (d.array.rows && d.array.cols) {
        constexpr std::uint64_t kMax = 0xFFFFFFFFull;
        const std::uint64_t nodes = std::uint64_t(*d.array.rows) * *d.array.cols;
        if (nodes * 8 > kMax) return "the mesh's " + std::to_string(nodes) + " nodes are more than the spec can count";
        if (nodes * t.capacity_tiles > kMax)
            return "cluster.l3_tile.capacity_tiles (" + std::to_string(t.capacity_tiles) + ") over " + std::to_string(nodes) +
                   " nodes is more L3 slots than the spec can count";
        if (nodes * c.compute_tile.streamers.count > kMax)
            return "cluster.compute_tile.streamers.count over the mesh is more than the spec can count";
    }
    if (t.banks == 0 || !power_of_two(t.banks)) return "cluster.l3_tile.banks must be a power of two";
    if (t.bank_ports == 0) return "cluster.l3_tile.bank_ports must be non-zero";
    if (!finite_positive(t.block_movers.bytes_per_cycle)) return std::string("cluster.l3_tile.block_movers.bytes_per_cycle") + kFinitePos;
    if (t.noc_ports != 4) return "cluster.l3_tile.noc_ports is " + std::to_string(t.noc_ports) + "; a node has one per NEWS link, 4";
    if (t.l2_ports != 4) return "cluster.l3_tile.l2_ports is " + std::to_string(t.l2_ports) + "; the feeds a, b, x and the drain make 4";
    if (k.l2.slots == 0) return "cluster.compute_tile.l2.slots must be non-zero";
    if (k.l2.banks == 0 || !power_of_two(k.l2.banks)) return "cluster.compute_tile.l2.banks must be a power of two";
    if (k.l2.sram) {   // a bank map the L2 can build (cycle/compute/l2.hpp's BANK GROUPS)
        const auto& m = *k.l2.sram;
        const std::string at = "cluster.compute_tile.l2.sram";
        if (m.macro != "1r1w")
            return at + ".macro '" + m.macro + "' must be 1r1w: the two-port macro (Design B); 1rw is not built";
        if (m.group == 0 || k.l2.banks % m.group != 0)
            return at + ".group (" + std::to_string(m.group) + ") must divide the " + std::to_string(k.l2.banks) + " banks";
        if (k.l2.rows_per_slot % m.group != 0)
            return at + ".group (" + std::to_string(m.group) + ") must divide a slot's " + std::to_string(k.l2.rows_per_slot) +
                   " rows";
        if (m.slot_groups.size() != k.l2.slots)
            return at + ".slot_groups names " + std::to_string(m.slot_groups.size()) + " slots' groups, of " +
                   std::to_string(k.l2.slots) + " slots";
        for (std::size_t s = 0; s < m.slot_groups.size(); ++s)
            if (m.slot_groups[s] >= k.l2.banks / m.group)
                return at + ".slot_groups puts slot " + std::to_string(s) + " in group " + std::to_string(m.slot_groups[s]) +
                       ", of " + std::to_string(k.l2.banks / m.group);
    }
    if (k.streamers.count == 0) return "cluster.compute_tile.streamers.count must be non-zero";
    if (!finite_positive(k.streamers.bytes_per_cycle)) return std::string("cluster.compute_tile.streamers.bytes_per_cycle") + kFinitePos;
    if (k.l1.vectors == 0) return "cluster.compute_tile.l1.vectors must be non-zero";
    if (k.fabric.pe_rows == 0 || k.fabric.pe_cols == 0) return "cluster.compute_tile.fabric's pe_rows and pe_cols must be non-zero";
    if (k.fabric.dataflow != "os" && k.fabric.dataflow != "ws" && k.fabric.dataflow != "is")
        return "cluster.compute_tile.fabric.dataflow '" + k.fabric.dataflow + "' must be os, ws or is";
    // The array's maps (#915): each one the PE links can run, and `dataflow` names one of them.
    {
        const auto maps = k.fabric.maps();
        const schedule::Vec3 held = *DeviceSpecification::Cluster::ComputeTile::Fabric::projection_of(k.fabric.dataflow);
        bool named = false;
        for (std::size_t i = 0; i < maps.size(); ++i) {
            const std::string at = k.fabric.schedules.empty()
                                       ? "cluster.compute_tile.fabric (dataflow '" + k.fabric.dataflow + "')"
                                       : "cluster.compute_tile.fabric.schedules[" + std::to_string(i) + "]";
            // The reader's bound, so a deck built in C++ writes only what it reads back.
            for (const schedule::Vec3* v : {&maps[i].tau, &maps[i].u})
                for (const int c : *v)
                    if (c < -(1 << 20) || c > (1 << 20))
                        return at + ": a component is " + std::to_string(c) + "; each is within +-2^20";
            try {
                (void)schedule::derive(schedule::SpaceTimeMap{maps[i].tau, maps[i].u, "the deck's"},
                                       schedule::Rdg::matmul(), k.fabric.pe_rows, k.fabric.pe_cols,
                                       schedule::Links::pe_array());
            } catch (const std::exception& e) {
                return at + ": " + e.what();
            }
            named = named || maps[i].u == held;
        }
        if (!named)
            return "cluster.compute_tile.fabric.dataflow '" + k.fabric.dataflow + "' names no entry of fabric.schedules: " +
                   "none has u = " + schedule::to_string(held);
    }
    if (k.fabric.element_bytes == 0) return "cluster.compute_tile.fabric.element_bytes must be non-zero";
    if (k.fabric.mac != "int8" && k.fabric.mac != "fp32")
        return "cluster.compute_tile.fabric.mac '" + k.fabric.mac + "' must be int8 or fp32";
    // The data path is fixed at design (#941; docs/01-architecture/kpu-execution-model.md, "The static data path"):
    // the Streamer reads one L2 row, a vector of one lane's operands, into an L1 stream buffer whose depth is the
    // array's side. So the array is square, and an L2 row holds the side's elements of the mac's operands. A wider
    // element (an int8 array's int32 results) takes consecutive rows; it never widens the row.
    if (k.fabric.pe_rows != k.fabric.pe_cols)
        return "cluster.compute_tile.fabric is " + std::to_string(k.fabric.pe_rows) + " x " + std::to_string(k.fabric.pe_cols) +
               "; the array is square, its side the L1 stream buffers' depth";
    {
        const Dim row = l2_row_bytes_of(k.fabric);
        if (k.l2.row_bytes != row)
            return "cluster.compute_tile.l2.row_bytes is " + std::to_string(k.l2.row_bytes) + "; an L2 row holds the " +
                   std::to_string(k.fabric.pe_rows) + "-element side of " + k.fabric.mac + " operands, " + std::to_string(row) +
                   " bytes";
    }
    if (d.mesh_noc) {
        if (!finite_positive(d.mesh_noc->link_bytes_per_cycle)) return std::string("noc.link_bytes_per_cycle") + kFinitePos;
        if (d.mesh_noc->link_queue_blocks == 0) return "noc.link_queue_blocks must be non-zero";
        if (d.mesh_noc->credit_queue == 0) return "noc.credit_queue must be non-zero";
    }
    if (d.noc) return "noc on a dmm_mesh is the mesh's NoC cluster; the folded torus's hubs and ports are the checkerboard's";
    if (d.systolic) return "systolic is the checkerboard's RTL tile; a dmm_mesh's compute tile is cluster.compute_tile";
    // The flat fields are views: they must be what the hierarchy derives.
    DeviceSpecification v = d;
    derive_mesh_views(v);
    const auto differs = [&](const char* field) {
        return std::string(field) + " disagrees with the cluster; on a dmm_mesh it is derived from the hierarchy, "
               "never written (derive_mesh_views)";
    };
    if (v.compute_tiles != d.compute_tiles) return differs("compute_tiles");
    if (v.l3.tiles != d.l3.tiles || v.l3.banks != d.l3.banks || v.l3.capacity_tiles != d.l3.capacity_tiles) return differs("l3");
    if (v.l2.banks_per_tile != d.l2.banks_per_tile) return differs("l2.banks_per_tile");
    if (v.l1.vectors != d.l1.vectors) return differs("l1.vectors");
    if (v.macs_per_cycle != d.macs_per_cycle || v.fabric.pe_rows != d.fabric.pe_rows || v.fabric.pe_cols != d.fabric.pe_cols ||
        v.fabric.dataflow != d.fabric.dataflow || v.element_bytes != d.element_bytes)
        return differs("macs_per_cycle / fabric / element_bytes");
    if (v.movers.block_movers != d.movers.block_movers || v.movers.bm_bytes_per_cycle != d.movers.bm_bytes_per_cycle ||
        v.movers.streamers != d.movers.streamers || v.movers.str_bytes_per_cycle != d.movers.str_bytes_per_cycle ||
        v.movers.noc_bytes_per_cycle != d.movers.noc_bytes_per_cycle || v.movers.noc_links != d.movers.noc_links)
        return differs("movers");
    if (!same_vector_unit(v.movers.bm_vector, d.movers.bm_vector) || !same_vector_unit(v.combiner, d.combiner))
        return differs("the vector units (movers.vector.bm, combiner)");
    return {};
}

// Empty when the device is no dmm_mesh and declares no periphery, or is a consistent one.
inline std::string mesh_problem(const DeviceSpecification& d) {
    if (d.topology != "dmm_mesh") {
        if (d.periphery)
            return "periphery applies to the dmm_mesh topology, not '" + d.topology + "'";
        if (d.cluster || d.mesh_noc)
            return "a cluster and the mesh's NoC cluster apply to the dmm_mesh topology, not '" + d.topology + "'";
        return {};
    }
    // Checked here, not only in validate(): MeshLayout::of calls this directly.
    if (!d.array.rows || !d.array.cols || *d.array.rows == 0 || *d.array.cols == 0)
        return "a dmm_mesh declares its array.rows and array.cols, both non-zero: the nodes of the mesh";
    // The hierarchy first: the flat counts below are its views.
    if (std::string bad = cluster_problem(d); !bad.empty()) return bad;
    const std::uint64_t nodes = static_cast<std::uint64_t>(*d.array.rows) * *d.array.cols;
    if (nodes != d.compute_tiles)
        return "a dmm_mesh of " + std::to_string(*d.array.rows) + "x" + std::to_string(*d.array.cols) +
               " has " + std::to_string(nodes) + " nodes, each an L3 tile with its own compute tile, "
               "but compute_tiles is " + std::to_string(d.compute_tiles);
    if (!d.l3.tiles || *d.l3.tiles != d.compute_tiles)
        return "a dmm_mesh node is an L3 tile with its own compute tile, so it declares "
               "l3.tiles = compute_tiles (" + std::to_string(d.compute_tiles) + ")";
    const DeviceSpecification::Periphery p = d.periphery.value_or(DeviceSpecification::Periphery{});
    if (!known_periphery_topology(p.topology))
        return "periphery.topology '" + p.topology + "' is not one of ring (a Clos network and "
               "others are hypotheses, #603)";
    if (p.queue_blocks < 2)
        return "periphery.queue_blocks (" + std::to_string(p.queue_blocks) + ") must be at least two: "
               "one for the block, one for the bubble that keeps the ring moving";
    // Declared, not defaulted: the naming map names controllers and their DMA engines only when
    // the count is declared, and the periphery has to place every one of them.
    if (!d.memory.controllers || *d.memory.controllers == 0)
        return "a dmm_mesh declares memory.controllers: the periphery ring joins their DMA engines "
               "to the edge ports";
    const std::uint64_t ports = 2ull * (*d.array.rows + *d.array.cols);
    const Dim mcs = *d.memory.controllers;
    if (mcs > ports)
        return std::to_string(mcs) + " memory controllers, but the periphery has only " +
               std::to_string(ports) + " edge ports to place them between";
    if (!p.mc_after_port.empty()) {
        if (p.mc_after_port.size() != mcs)
            return "periphery.mc_after_port lists " + std::to_string(p.mc_after_port.size()) +
                   " position(s), one per memory controller, of which there are " + std::to_string(mcs);
        for (std::size_t m = 0; m < p.mc_after_port.size(); ++m) {
            if (p.mc_after_port[m] >= ports)
                return "periphery.mc_after_port[" + std::to_string(m) + "] is " +
                       std::to_string(p.mc_after_port[m]) + "; the edge ports are 0.." + std::to_string(ports - 1);
            if (m && p.mc_after_port[m] <= p.mc_after_port[m - 1])
                return "periphery.mc_after_port must be strictly increasing: the controllers' order "
                       "around the ring is their index order";
        }
    }
    return {};
}

inline std::string DeploymentSpec::validate() const {
    if (devices.empty()) return "a deployment needs at least one device";
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const DeviceSpecification& d = devices[i];
        const std::string where = "device " + std::to_string(i) + " (\"" + d.name + "\")";
        if (d.name.empty()) return where + ": a device needs a name";
        // Names are how the backdoor and the naming map address a resource, so two
        // devices sharing one name would make an address ambiguous rather than merely
        // confusing.
        for (std::size_t j = 0; j < i; ++j)
            if (devices[j].name == d.name)
                return where + ": duplicate device name; a name has to identify one device";
        if (d.name.find_first_of(kAddressReservedChars) != std::string::npos)
            return where + ": a device name may not contain any of " +
                   kAddressReservedChars + ", because those characters are the resource "
                   "address grammar";
        if (!known_topology_name(d.topology))
            return where + ": unknown topology '" + d.topology +
                   "' (single | news | checkerboard | dmm_mesh)";
        if (d.compute_tiles == 0) return where + ": compute_tiles must be non-zero";
        if (d.element_bytes == 0) return where + ": element_bytes must be non-zero";
        // FINITE, not merely positive. `!(x > 0.0)` lets +inf through, and an infinite
        // bandwidth is not a fast machine -- it is a makespan of 0 or a NaN, reported as
        // a result. It is reachable: std::stod parses "inf", so `--dma-bytes-per-cycle inf`
        // reached this check and passed it.
        //
        // It also broke the round-trip the digest depends on, which is the worse half:
        // nlohmann writes a non-finite double as JSON `null`, and null is not a number, so
        // a spec this function ACCEPTED could serialize to bytes it then REFUSED to read
        // back. A validator that admits values the format cannot represent is not a
        // validator.
        if (!finite_positive(d.macs_per_cycle)) return where + ": macs_per_cycle" + kFinitePos;
        if (d.dma.engines == 0) return where + ": dma.engines must be non-zero";
        if (!finite_positive(d.dma.bytes_per_cycle))
            return where + ": dma.bytes_per_cycle" + kFinitePos;
        if (d.movers.block_movers == 0) return where + ": movers.block_movers must be non-zero";
        if (!finite_positive(d.movers.bm_bytes_per_cycle))
            return where + ": movers.bm_bytes_per_cycle" + kFinitePos;
        if (d.movers.streamers == 0) return where + ": movers.streamers must be non-zero";
        if (!finite_positive(d.movers.str_bytes_per_cycle))
            return where + ": movers.str_bytes_per_cycle" + kFinitePos;
        if (!finite_positive(d.movers.noc_bytes_per_cycle))
            return where + ": movers.noc_bytes_per_cycle" + kFinitePos;
        for (const auto& [site, v] : {std::pair{"movers.vector.bm", &d.movers.bm_vector}, std::pair{"combiner", &d.combiner}}) {
            if (!*v) continue;
            const std::string at = where + ": " + site;
            if ((*v)->lanes == 0) return at + ".lanes must be non-zero";
            if (!finite_positive((*v)->rate)) return at + ".rate" + kFinitePos;
            for (const std::string& op : (*v)->ops)
                if (std::find(kVectorOps.begin(), kVectorOps.end(), op) == kVectorOps.end())
                    return at + ".ops: '" + op + "' is not a vector operation (" + vector_op_names() + ")";
        }
        if (!finite_positive(d.analytical.bytes_per_cycle))
            return where + ": analytical.bytes_per_cycle" + kFinitePos;
        // The ENERGY coefficients were not validated at all. Zero is a legitimate modelling
        // choice -- "ignore compute energy" -- so they are finite and non-negative rather
        // than positive.
        if (!finite_non_negative(d.analytical.pj_per_mac))
            return where + ": analytical.pj_per_mac" + kFiniteNonNeg;
        if (!finite_non_negative(d.analytical.pj_per_byte))
            return where + ": analytical.pj_per_byte" + kFiniteNonNeg;
        // Zero is legal for the optional counts only in the sense that declaring zero
        // of a resource is a statement; a zero BANK count is not, since a memory with
        // no banks cannot hold anything.
        if (d.l3.banks && *d.l3.banks == 0) return where + ": l3.banks declared as zero";
        if (d.l3.tiles && *d.l3.tiles == 0) return where + ": l3.tiles declared as zero";
        if (d.l2.banks_per_tile && *d.l2.banks_per_tile == 0)
            return where + ": l2.banks_per_tile declared as zero";
        // The RTL's banks are a power of two: a row's bank is its low bits (#383, esg#14).
        if (d.l2.banks_per_tile && !power_of_two(*d.l2.banks_per_tile))
            return where + ": l2.banks_per_tile is " + std::to_string(*d.l2.banks_per_tile) +
                   "; a row's bank is its low bits, so the count must be a power of two (esg#14)";
        if (d.l1.vectors && *d.l1.vectors == 0) return where + ": l1.vectors declared as zero";
        if (d.dma.burst_bytes && *d.dma.burst_bytes == 0)
            return where + ": dma.burst_bytes declared as zero";
        if (d.dma.window && *d.dma.window == 0)
            return where + ": dma.window declared as zero; an engine needs a burst in flight";
        if (d.dma.window && !d.memory.dram)
            return where + ": dma.window needs memory.dram: a burst is the DRAM's burst, "
                           "placed by its address map";
        if (d.fabric.dataflow && *d.fabric.dataflow != "os" && *d.fabric.dataflow != "ws" && *d.fabric.dataflow != "is")
            return where + ": fabric.dataflow '" + *d.fabric.dataflow + "' must be os, ws or is";
        if (d.fabric.pe_rows.has_value() != d.fabric.pe_cols.has_value())
            return where + ": fabric.pe_rows and fabric.pe_cols are declared together or not at all";
        if (d.fabric.pe_rows) {
            if (*d.fabric.pe_rows == 0 || *d.fabric.pe_cols == 0)
                return where + ": fabric.pe_rows and fabric.pe_cols must be non-zero";
            const double pes = double(*d.fabric.pe_rows) * double(*d.fabric.pe_cols);
            if (pes != d.macs_per_cycle)
                return where + ": fabric is " + std::to_string(*d.fabric.pe_rows) + " x " +
                       std::to_string(*d.fabric.pe_cols) + " PEs, but macs_per_cycle is " +
                       std::to_string(d.macs_per_cycle) + "; one PE does one MAC a cycle, so they must agree";
        }
        if (d.systolic && d.topology == "dmm_mesh")
            return where + ": systolic is the checkerboard's RTL tile; a dmm_mesh's compute tile is cluster.compute_tile";
        if (d.systolic) {
            const auto& y = *d.systolic;
            if (y.dataflow != "output_stationary" && y.dataflow != "weight_stationary" &&
                y.dataflow != "input_stationary")
                return where + ": systolic.dataflow is '" + y.dataflow +
                       "'; one of output_stationary, weight_stationary, input_stationary";
            for (const auto& [name, v] : {std::pair{"input_bits", y.input_bits}, std::pair{"weight_bits", y.weight_bits},
                                          std::pair{"acc_bits", y.acc_bits}})
                if (v != 4 && v != 8 && v != 16 && v != 32)
                    return where + ": systolic." + name + " is " + std::to_string(v) + "; one of 4, 8, 16, 32";
            for (const auto& [name, v] :
                 {std::pair{"grid_rows", y.grid_rows}, std::pair{"grid_cols", y.grid_cols},
                  std::pair{"tile_rows", y.tile_rows}, std::pair{"tile_cols", y.tile_cols},
                  std::pair{"l2_slots", y.l2_slots}, std::pair{"acc_slots", y.acc_slots},
                  std::pair{"sp_banks", y.sp_banks}, std::pair{"sp_rows_per_bank", y.sp_rows_per_bank},
                  std::pair{"acc_banks", y.acc_banks}, std::pair{"acc_rows_per_bank", y.acc_rows_per_bank}})
                if (v == 0) return where + ": systolic." + name + " must be non-zero";
            // A row's bank is its low bits (#383, esg#14): the bank counts are powers of two.
            for (const auto& [name, v] : {std::pair{"sp_banks", y.sp_banks}, std::pair{"acc_banks", y.acc_banks}})
                if (!power_of_two(v))
                    return where + ": systolic." + name + " is " + std::to_string(v) +
                           "; a row's bank is its low bits, so the count must be a power of two (esg#14)";
            // L-CA's banked L2 takes the scratchpad's banks when both are declared (#401): a
            // different l2.banks_per_tile would be declared and silently not modelled.
            if (d.l2.banks_per_tile && *d.l2.banks_per_tile != y.sp_banks)
                return where + ": l2.banks_per_tile is " + std::to_string(*d.l2.banks_per_tile) +
                       " but systolic.sp_banks is " + std::to_string(y.sp_banks) +
                       "; L2's banks are the scratchpad's, so declare one, or the same count";
            if (y.sp_macro.empty() || y.acc_macro.empty())
                return where + ": systolic.sp_macro and systolic.acc_macro name the memories' circuit class";
            // The grouping is the fabric: one PE does one MAC a cycle.
            const double pes = double(y.grid_rows) * y.tile_rows * double(y.grid_cols) * y.tile_cols;
            if (pes != d.macs_per_cycle)
                return where + ": systolic is " + std::to_string(y.grid_rows * y.tile_rows) + " x " +
                       std::to_string(y.grid_cols * y.tile_cols) + " PEs, but macs_per_cycle is " +
                       std::to_string(d.macs_per_cycle);
            if (d.fabric.pe_rows && (*d.fabric.pe_rows != y.grid_rows * y.tile_rows ||
                                     *d.fabric.pe_cols != y.grid_cols * y.tile_cols))
                return where + ": systolic's PE grouping is not fabric.pe_rows x fabric.pe_cols";
        }
        // The physical shape. Validated only when DECLARED: an absent shape is derived where
        // it can be (array_layout.hpp), and a spec that never mentions one stays valid.
        if (d.array.rows.has_value() != d.array.cols.has_value())
            return where + ": array.rows and array.cols are declared together or not at all";
        if (d.array.rows) {
            if (*d.array.rows == 0 || *d.array.cols == 0)
                return where + ": array.rows and array.cols must be non-zero";
            if (d.topology != "checkerboard" && d.topology != "dmm_mesh")
                return where + ": an array shape applies to the checkerboard and dmm_mesh topologies, not '" +
                       d.topology + "'";
        }
        if (d.array.rows && d.topology == "checkerboard") {
            if (*d.array.rows % 2 != 0 || *d.array.cols % 2 != 0)
                return where + ": array.rows and array.cols must be even, because the folded "
                       "torus pairs rows and columns into loops";
            if (static_cast<std::uint64_t>(*d.array.rows) * *d.array.cols !=
                2ull * d.compute_tiles)
                return where + ": an alternating checkerboard of " +
                       std::to_string(*d.array.rows) + "x" + std::to_string(*d.array.cols) +
                       " holds " + std::to_string(*d.array.rows * *d.array.cols / 2) +
                       " compute tiles, but compute_tiles is " +
                       std::to_string(d.compute_tiles);
            if (d.l3.tiles && *d.l3.tiles != d.compute_tiles)
                return where + ": an alternating checkerboard has as many L3 tiles as compute "
                       "tiles, so a declared array needs l3.tiles = compute_tiles";
        }
        if (d.memory.controllers) {
            if (*d.memory.controllers == 0)
                return where + ": memory.controllers declared as zero";
            if (d.dma.engines % *d.memory.controllers != 0)
                return where + ": dma.engines (" + std::to_string(d.dma.engines) +
                       ") must divide evenly across memory.controllers (" +
                       std::to_string(*d.memory.controllers) +
                       "), because each DMA engine belongs to one memory controller";
        }
        if (d.memory.controller_ghz && !(std::isfinite(*d.memory.controller_ghz) && *d.memory.controller_ghz > 0))
            return where + ": memory.controller_ghz must be a positive, finite clock (got " +
                   std::to_string(*d.memory.controller_ghz) + ")";
        if (d.memory.write_batch && (*d.memory.write_batch < 4 || *d.memory.write_batch > 8))
            return where + ": memory.write_batch is 4 to 8 pending writes (got " + std::to_string(*d.memory.write_batch) + ")";
        if (d.memory.read_idle_clocks && *d.memory.read_idle_clocks > 15)
            return where + ": memory.read_idle_clocks is 0 to 15, four bits (got " +
                   std::to_string(*d.memory.read_idle_clocks) + ")";
        if (d.cpu.harts && *d.cpu.harts == 0) return where + ": cpu.harts declared as zero";
        if (std::string why = mesh_problem(d); !why.empty()) return where + ": " + why;
        if (std::string why = dram_problem(d); !why.empty()) return where + ": " + why;
        if (std::string why = noc_problem(d); !why.empty()) return where + ": " + why;
    }
    return {};
}

inline DeviceDescriptor DeploymentSpec::device_view(Dim i) const {
    const DeviceSpecification& s = device(i);
    DeviceDescriptor d = DeviceDescriptor::single();
    if (s.topology == "news") d = DeviceDescriptor::news();
    // A dmm_mesh projects as a board of its tiles: L-B and L-T1 see counts and bandwidths only,
    // and report the periphery as declared but not modelled.
    else if (s.topology == "checkerboard" || s.topology == "dmm_mesh") d = DeviceDescriptor::checkerboard(s.compute_tiles);

    d.compute_tiles = s.compute_tiles;
    // Aggregate lanes, for the analytical harness only — the presets above already set
    // this, but compute_tiles may have moved since.
    if (s.topology == "single") d.move_lanes = 1;
    else if (s.topology == "news") d.move_lanes = 4;
    else d.move_lanes = s.compute_tiles;

    d.fabric_macs_per_cycle = s.macs_per_cycle;
    d.pe_rows = s.fabric.pe_rows.value_or(0);
    d.pe_cols = s.fabric.pe_cols.value_or(0);
    d.dataflow = s.fabric.dataflow.value_or("os");
    d.element_bytes = static_cast<double>(s.element_bytes);
    d.l3_tiles = s.l3.capacity_tiles;            // CAPACITY, not the module count

    d.dma_engines = s.dma.engines;
    d.dma_bytes_per_cycle = s.dma.bytes_per_cycle;
    d.block_movers = s.movers.block_movers;
    d.bm_bytes_per_cycle = s.movers.bm_bytes_per_cycle;
    d.streamers = s.movers.streamers;
    d.str_bytes_per_cycle = s.movers.str_bytes_per_cycle;
    d.noc_links = s.movers.noc_links;
    d.noc_bytes_per_cycle = s.movers.noc_bytes_per_cycle;

    d.bytes_per_cycle = s.analytical.bytes_per_cycle;
    d.pj_per_mac = s.analytical.pj_per_mac;
    d.pj_per_byte = s.analytical.pj_per_byte;
    return d;
}

// ----------------------------------------------------------------------------
// The fields a level may have to admit it ignored
// ----------------------------------------------------------------------------
// Named as data so the report and the "does this level model it" table cannot drift
// apart — a table keyed on a string typed twice is a table that disagrees with itself.
enum class SpecField { L3Tiles, L3Banks, L2BanksPerTile, L1Vectors, DmaBurst, L3Capacity, Dram,
                       Noc, DmaWindow, Systolic, Periphery, ControllerClock };

inline const char* to_string(SpecField f) {
    switch (f) {
        case SpecField::L3Tiles:        return "l3.tiles";
        case SpecField::L3Banks:        return "l3.banks";
        case SpecField::L2BanksPerTile: return "l2.banks_per_tile";
        case SpecField::L1Vectors:      return "l1.vectors";
        case SpecField::DmaBurst:       return "dma.burst_bytes";
        case SpecField::DmaWindow:      return "dma.window";
        case SpecField::L3Capacity:     return "l3.capacity_tiles";
        case SpecField::Dram:           return "memory.dram";
        case SpecField::Noc:            return "noc";
        case SpecField::Systolic:       return "systolic";
        case SpecField::Periphery:      return "periphery";
        case SpecField::ControllerClock: return "memory.controller_ghz";
    }
    return "?";
}

// Was the field DECLARED? For the optional ones that is "is it set"; `l3.capacity_tiles`
// is not optional because 0 already means "unbounded", so declaring it means a non-zero
// bound.
inline bool declared(const DeviceSpecification& s, SpecField f) {
    switch (f) {
        case SpecField::L3Tiles:        return s.l3.tiles.has_value();
        case SpecField::L3Banks:        return s.l3.banks.has_value();
        case SpecField::L2BanksPerTile: return s.l2.banks_per_tile.has_value();
        case SpecField::L1Vectors:      return s.l1.vectors.has_value();
        case SpecField::DmaBurst:       return s.dma.burst_bytes.has_value();
        case SpecField::DmaWindow:      return s.dma.window.has_value();
        case SpecField::L3Capacity:     return s.l3.capacity_tiles != 0;
        case SpecField::Dram:           return s.memory.dram.has_value();
        case SpecField::Noc:            return s.noc.has_value();
        case SpecField::Systolic:       return s.systolic.has_value();
        case SpecField::Periphery:      return s.periphery.has_value();
        case SpecField::ControllerClock: return s.memory.controller_ghz.has_value();
    }
    return false;
}

inline std::string declared_value(const DeviceSpecification& s, SpecField f) {
    switch (f) {
        case SpecField::L3Tiles:        return std::to_string(s.l3.tiles.value_or(0));
        case SpecField::L3Banks:        return std::to_string(s.l3.banks.value_or(0));
        case SpecField::L2BanksPerTile: return std::to_string(s.l2.banks_per_tile.value_or(0));
        case SpecField::L1Vectors:      return std::to_string(s.l1.vectors.value_or(0));
        case SpecField::DmaBurst:       return std::to_string(s.dma.burst_bytes.value_or(0));
        case SpecField::DmaWindow:      return std::to_string(s.dma.window.value_or(0));
        case SpecField::L3Capacity:     return std::to_string(s.l3.capacity_tiles);
        case SpecField::Dram: {
            if (!s.memory.dram) return "0";
            const auto& m = *s.memory.dram;
            return m.technology + ", " + std::to_string(s.memory.controllers.value_or(1)) +
                   " mc x " + std::to_string(m.channels) + " ch x " +
                   std::to_string(m.bank_groups * m.banks_per_group) + " banks, " +
                   std::to_string(m.capacity_bytes) + " B, map " + m.map;
        }
        case SpecField::Noc: {
            if (!s.noc) return "0";
            const auto& n = *s.noc;
            return "hub " + std::to_string(n.hub_buffer_blocks) + " blocks, port in " +
                   std::to_string(n.port.input_queue_blocks) + " / out " +
                   (n.port.output_queue_blocks ? std::to_string(n.port.output_queue_blocks)
                                               : std::string("derived")) +
                   " per engine, " + n.port.arbitration;
        }
        case SpecField::Systolic: {
            if (!s.systolic) return "0";
            const auto& y = *s.systolic;
            return y.dataflow + ", int" + std::to_string(y.input_bits) + " -> int" + std::to_string(y.acc_bits) +
                   ", " + std::to_string(y.l2_slots) + " L2 / " + std::to_string(y.acc_slots) + " acc slots, " +
                   std::to_string(y.sp_banks) + " sp / " + std::to_string(y.acc_banks) + " acc banks";
        }
        case SpecField::Periphery: {
            if (!s.periphery) return "0";
            const auto& p = *s.periphery;
            std::string at;
            for (Dim k : p.mc_after_port) at += (at.empty() ? "" : ",") + std::to_string(k);
            return p.topology + ", " + std::to_string(p.queue_blocks) + " blocks per input, controllers " +
                   (at.empty() ? std::string("spread evenly") : "after ports " + at);
        }
        case SpecField::ControllerClock: {
            if (!s.memory.controller_ghz) return "0";
            char b[32];
            std::snprintf(b, sizeof b, "%g GHz", *s.memory.controller_ghz);
            return b;
        }
    }
    return "?";
}

inline const std::vector<SpecField>& all_spec_fields() {
    static const std::vector<SpecField> f = {
        SpecField::L3Tiles, SpecField::L3Banks, SpecField::L2BanksPerTile,
        SpecField::L1Vectors, SpecField::DmaBurst, SpecField::L3Capacity, SpecField::Dram,
        SpecField::Noc, SpecField::DmaWindow, SpecField::Systolic, SpecField::Periphery, SpecField::ControllerClock};
    return f;
}

} // namespace sw::kpu::program::platform
