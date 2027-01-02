#pragma once
// ============================================================================
// include/sw/kpu/cycle/mesh/l3_node.hpp
// One DMM mesh node on the cycle core (#618, step 2c; docs/plans/noc-rework-mesh-periphery.md §3.2): an
// L3 tile and its compute tile's L2, with the node's eight BlockMovers, as `cluster` describes them.
//
//   rx_N rx_E rx_S rx_W --> L3 (MeshSlots: capacity_tiles slots in `banks` banks) --> bm_N bm_E bm_S bm_W
//                              ^  |  |  |
//                     port c --+  a  b  x  (MoverPorts: one port each into the L3's arbiter)
//                              |  v  v  v
//                           bm_c  bm_a bm_b bm_x  (BlockMovers: one port each into the L2)
//                              ^  |  |  |
//                              |  v  v  v
//                           L2 (four BlockMover ports, its concurrency manager)
//
// The send movers read the L3 on ports 0..3 (N, E, S, W), the feed movers on 4..6 (a, b, x), and the
// drain writes it on the port after the four receive ports. On the L2 the feeds are BlockMover ports
// 0..2 and the drain port 3. Every port is numbered by its role, so the arbiters' rotating priorities
// do not depend on how the node was built.
//
// What the node runs is a NodeProgram: each send mover's CSP and credits, the L2 program (its Moves
// and Writebacks tagged with their BlockMover's port), and each feed/drain mover's Reads and Writes of
// the L3, in its own order. Its links to the neighbours are the caller's: connect each receive port
// and send mover (MeshLink in MeshLayout, the periphery at an edge port).
//
// THE COMPUTE TILE (#618 step 5b): a node whose program has Streamer commands also has its compute
// tile's Streamer, PE array (cluster.compute_tile.fabric: pe_rows x pe_cols) and Combiner, wired to
// the L2 as the single-tile system's (compute_machine.hpp's build_compute): the Streamer reads its
// commands' rows and feeds the array's lanes, the array's results go north to the Combiner, and the
// Combiner writes each result tile's rows into its L2 slot. A node with no commands has none.
//
// THE PANEL UNIT (docs/plans/lu-at-lca.md §3.4, step 5c): a node whose program has panel commands (getrf, for
// LU's diagonal tile) also has a panel unit beside the Combiner, on the L2's ports of the kind that wait
// (panel_unit.hpp). A node can have one without the other.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/compute/block_mover.hpp>
#include <sw/kpu/cycle/compute/combiner.hpp>
#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/compute/panel_unit.hpp>
#include <sw/kpu/cycle/compute/pe_array.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/mesh/mesh_slots.hpp>
#include <sw/kpu/cycle/mesh/mover_port.hpp>
#include <sw/kpu/cycle/mesh/receive_port.hpp>
#include <sw/kpu/cycle/mesh/send_mover.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

// The node's BlockMovers, by role: four send movers, then the feeds and the drain.
enum class NodeMover : std::uint32_t { N = 0, E, S, W, A, B, X, C };
inline constexpr std::uint32_t kSends = 4, kFeeds = 3;
// A feed's or the drain's port: on the L2 (0..3) and into the L3's read ports (4..6; the drain writes).
inline constexpr std::uint32_t l2_port(NodeMover m) { return static_cast<std::uint32_t>(m) - kSends; }
inline constexpr std::uint32_t l3_read_port(NodeMover m) { return static_cast<std::uint32_t>(m); }
// A send mover's id in its beats: its node and side (N, E, S, W = 0..3).
inline constexpr std::uint32_t sender_id(std::uint32_t node, std::uint32_t side) { return node * kSends + side; }

// The array's space-time map (#913, #915; docs/plans/space-time-schedule.md, decision Q2): the PE array and the
// Streamer run output-stationary, tau = (1, 1, 1) with u = (0, 0, 1), and nothing else. Why a deck's cluster asks for
// another map, or empty: a deck that names one, or whose fabric.schedules hold any other map (another tau the PE
// links could carry, which the Streamer does not derive its timing from until #916), is refused, never run as os.
inline std::string non_os_refusal(const program::platform::DeviceSpecification& d) {
    if (!d.cluster) return {};
    const auto& f = d.cluster->compute_tile.fabric;
    const std::string dev = "device \"" + d.name + "\": ";
    if (f.dataflow != "os")
        return dev + "cluster.compute_tile.fabric.dataflow is '" + f.dataflow +
               "'; the cycle core's PE array runs output-stationary (os) only";
    using Schedule = program::platform::DeviceSpecification::Cluster::ComputeTile::Schedule;
    const auto maps = f.maps();
    if (maps.size() != 1)   // one map: the array runs under it, a second one (even a copy) chooses nothing
        return dev + "cluster.compute_tile.fabric.schedules lists " + std::to_string(maps.size()) +
               " maps; the cycle core's PE array runs one, output-stationary, tau = (1, 1, 1), u = (0, 0, 1)";
    for (std::size_t i = 0; i < maps.size(); ++i)
        if (!(maps[i] == Schedule{}))
            return dev + "cluster.compute_tile.fabric.schedules[" + std::to_string(i) + "] is tau = " +
                   schedule::to_string(maps[i].tau) + ", u = " + schedule::to_string(maps[i].u) +
                   "; the cycle core's PE array runs output-stationary, tau = (1, 1, 1), u = (0, 0, 1), only";
    return {};
}

struct NodeConfig {
    std::uint32_t node = 0;
    std::uint32_t l3_slots = 16, l3_slot_bytes = 4096, l3_banks = 4, l3_bank_ports = 1;
    L2::Config l2{8, 16, 4, 256, 4, 2, 1, 4};
    std::uint32_t mover_bytes = 64; // cluster.l3_tile.block_movers.bytes_per_cycle: the feeds' and drain's bus
    std::size_t link_queue = 2;     // mesh_noc.link_queue_blocks
    std::size_t credit_queue = 2;   // mesh_noc.credit_queue
    std::array<bool, 4> sides{true, true, true, true};   // N, E, S, W: the sides with a link (a neighbour
                                                         // or an edge port the program uses)
    // The compute tile: its array's rows and columns, A's and B's element width, the Streamer's read
    // delay, and the Streamer's and Combiner's crossings into the L2.
    std::uint32_t fabric_rows = 16, fabric_cols = 16, element_bytes = 1, read_delay = 32;
    bool fp32_mac = false;          // the PE array's MAC (cluster.compute_tile.fabric.mac): fp32, else int8
    std::int32_t init_lead_adjust = 0;   // the Streamer's init lead, adjusted: for the init stream's tests only
    // The array's schedule (#916): the deck's map derived on the fabric (from()); empty: output-stationary on
    // fabric_rows x fabric_cols, derived by the Streamer.
    std::optional<::sw::kpu::schedule::ScheduleDerivation> array_schedule;
    std::size_t streamer_link = 32, result_link = 16;
    // Each BlockMover's crossings into and out of the L2: entries, for one row a KPU clock at the default clocks
    // (mover_crossing_entries; the machine sizes them for its own, dmm_machine.hpp).
    std::size_t mover_l2_link = mover_crossing_entries(1.0, 0.25);
    // The L1 vector buffer: rows each lane holds (#618, decision 7). From a deck, the array's side: an L1 stream
    // buffer is as deep as the side it feeds (#941, the static data path).
    std::size_t vector_rows = 16;
    // The panel unit (step 5c): its lanes (the largest diagonal tile), its latencies, and its crossings' entries.
    // From a deck, its lanes are the fp32 words of one L2 row: a panel row is an L2 row (#941).
    std::uint32_t panel_lanes = 16, panel_fma_latency = 4, panel_div_latency = 12;
    std::size_t panel_link = 16;
    // The device's name, the structure record's block ids' prefix (`<device>/l3[n]`, ...;
    // docs/plans/debug-server-hierarchy-views.md §3.1). Empty: the node names no blocks.
    std::string device;

    // The node's Streamer, as the node builds it (below).
    [[nodiscard]] Streamer::Config streamer_config() const {
        return Streamer::Config{fabric_rows, fabric_cols, l2.slots,  l2.rows_per_slot, l2.row_bytes, element_bytes,
                                read_delay,  0,           0,         init_lead_adjust, -1,          array_schedule};
    }

    // From a dmm_mesh's cluster: its L3 tile's slots and banks, its compute tile's L2 slots and banks.
    static NodeConfig from(const program::platform::DeviceSpecification& d, std::uint32_t node) {
        if (!d.cluster) throw std::invalid_argument("cycle::NodeConfig: device \"" + d.name + "\" has no cluster");
        NodeConfig c;
        c.node = node;
        c.device = d.name;
        const auto& k = *d.cluster;
        if (std::string why = non_os_refusal(d); !why.empty())   // #913: never run another map as os
            throw std::invalid_argument("cycle::NodeConfig: " + why);
        // The slots' sizes, from the deck (#759): before the movers' bus is checked against the L2's row.
        c.l3_slot_bytes = k.l3_tile.slot_bytes;
        c.l2.rows_per_slot = k.compute_tile.l2.rows_per_slot;
        c.l2.row_bytes = k.compute_tile.l2.row_bytes;
        // The feed and drain movers' bus: the declared rate, in whole 64-byte beats of the L3, dividing
        // the L2's row, or (a row narrower than the bus, #993) a whole number of its rows (the BlockMover's own check).
        const double rate = k.l3_tile.block_movers.bytes_per_cycle;
        const auto bus = static_cast<std::uint32_t>(rate);
        if (rate != bus || bus == 0 || bus % kMeshBeatBytes != 0 || (c.l2.row_bytes % bus != 0 && bus % c.l2.row_bytes != 0))
            throw std::invalid_argument("cycle::NodeConfig: device \"" + d.name +
                                        "\": cluster.l3_tile.block_movers.bytes_per_cycle is " + std::to_string(rate) +
                                        "; the cycle core's movers need whole " + std::to_string(kMeshBeatBytes) +
                                        "-byte beats dividing the L2's " + std::to_string(c.l2.row_bytes) +
                                        "-byte row, or a whole number of its rows");
        c.mover_bytes = bus;
        c.l3_slots = k.l3_tile.capacity_tiles;
        c.l3_banks = k.l3_tile.banks;
        c.l3_bank_ports = k.l3_tile.bank_ports;
        c.l2.slots = k.compute_tile.l2.slots;
        c.fabric_rows = static_cast<std::uint32_t>(k.compute_tile.fabric.pe_rows);
        c.fabric_cols = static_cast<std::uint32_t>(k.compute_tile.fabric.pe_cols);
        c.fp32_mac = k.compute_tile.fabric.mac == "fp32";
        {   // the deck's one map (non_os_refusal, above), derived on the fabric (#916)
            const auto map = k.compute_tile.fabric.maps().front();
            c.array_schedule = ::sw::kpu::schedule::derive(::sw::kpu::schedule::SpaceTimeMap{map.tau, map.u, "the deck's"},
                                                           ::sw::kpu::schedule::Rdg::matmul(), c.fabric_rows, c.fabric_cols,
                                                           ::sw::kpu::schedule::Links::pe_array());
        }
        c.element_bytes = c.fp32_mac ? 4 : 1;   // the array's operands: fp32 words, or int8
        // The L1 depth and the panel's lanes follow from the data path, fixed at design (#941): never knobs of their own.
        c.vector_rows = c.fabric_rows;          // the array is square (cluster_problem)
        c.panel_lanes = c.l2.row_bytes / 4;     // fp32 words to a row
        c.l2.banks = k.compute_tile.l2.banks;
        c.l2.movers = 4;
        // A deck built of two-port macros in bank groups (l2.hpp's BANK GROUPS): one read and one write a bank a clock,
        // each slot in its group. Without it, the L2's default ports and the slot-major interleave.
        if (const auto& m = k.compute_tile.l2.sram) {
            c.l2.read_ports = c.l2.write_ports = 1;
            c.l2.group = m->group;
            c.l2.slot_groups.assign(m->slot_groups.begin(), m->slot_groups.end());
        }
        if (d.mesh_noc) {
            c.link_queue = d.mesh_noc->link_queue_blocks;
            c.credit_queue = d.mesh_noc->credit_queue;
        }
        return c;
    }
};

struct NodeProgram {
    std::array<std::vector<SendMover::Send>, kSends> sends;
    std::array<std::vector<std::uint32_t>, kSends> send_credits;   // the neighbours' slots each channel owns
    L2Program l2;                                                  // Moves and Writebacks on ports 0..3
    StreamerProgram commands;                                      // the compute tile's, if it computes
    PanelProgram panel;                                            // the panel unit's, if it factors (step 5c)
    std::array<std::vector<MoverPort::Read>, kFeeds + 1> l3_reads;   // a, b, x, c
    std::array<std::vector<MoverPort::Write>, kFeeds + 1> l3_writes;
};

class L3Node {
public:
    L3Node(Simulator& sim, Domain& kpu, Domain& l2d, const NodeConfig& c, const NodeProgram& p) : cfg_(c) {
        // The PE array runs output-stationary alone, as non_os_refusal holds a deck to: a NodeConfig built directly
        // is held to it too, before the Streamer reads on another map's clocks into an array that cannot meet them.
        if (c.array_schedule && (c.array_schedule->map.tau != ::sw::kpu::schedule::Vec3{1, 1, 1} ||
                                 c.array_schedule->map.proj != ::sw::kpu::schedule::Vec3{0, 0, 1}))
            throw std::invalid_argument("cycle::L3Node: its schedule is tau = " +
                                        ::sw::kpu::schedule::to_string(c.array_schedule->map.tau) + ", u = " +
                                        ::sw::kpu::schedule::to_string(c.array_schedule->map.proj) +
                                        "; the cycle core's PE array runs output-stationary, tau = (1, 1, 1), "
                                        "u = (0, 0, 1), only");
        if (c.l2.movers != kFeeds + 1)
            throw std::invalid_argument("cycle::L3Node: an L2 of " + std::to_string(c.l2.movers) +
                                        " BlockMover ports; a node's are its feeds a, b, x and its drain");
        for (std::size_t i = 0; i < p.l2.size(); ++i) {
            const L2Action& a = p.l2[i];
            if (a.kind != L2Action::Kind::Writeback) continue;
            if (a.mover != l2_port(NodeMover::C))
                throw std::invalid_argument("cycle::L3Node: a Writeback on L2 port " + std::to_string(a.mover) +
                                            "; the drain (port 3) writes back");
            // The drain produces into an L3 slot under that slot's credit: its Writeback names the slot.
            if (!a.l3_slot || *a.l3_slot >= c.l3_slots)
                throw std::invalid_argument("cycle::L3Node: action " + std::to_string(i) +
                                            ", the drain's Writeback, names no L3 slot of the node's " +
                                            std::to_string(c.l3_slots) + " (l3_slot): it would write without the slot's credit");
        }
        const std::string n = "node" + std::to_string(c.node);
        // Each component's block in the structure record: the L3 tile's and the compute tile's.
        const std::string l3b = c.device + "/l3[" + std::to_string(c.node) + "]", cfb = c.device + "/cf[" + std::to_string(c.node) + "]";
        const auto block = [&](Component& x, const std::string& id, const char* kind) {
            if (!c.device.empty()) x.set_block(id, kind);
        };
        l3_ = &sim.add<MeshSlots>(n + ".l3", kpu,
                                  MeshSlots::Config{c.node, c.l3_slots, c.l3_slot_bytes, kSends + 1, c.l3_banks, c.l3_bank_ports});
        block(*l3_, l3b, "l3_tile");
        static const char* side[] = {"N", "E", "S", "W"};
        for (std::uint32_t k = 0; k < kSends; ++k) {
            if (!c.sides[k]) {
                if (!p.sends[k].empty())
                    throw std::invalid_argument("cycle::L3Node " + n + ": sends on side " + side[k] + ", which has no link");
                continue;
            }
            rx_[k] = &sim.add<ReceivePort>(n + ".rx_" + side[k], kpu, *l3_, k);
            // Its id, in its beats and their credits: node and side, so two movers of one node differ.
            tx_[k] = &sim.add<SendMover>(n + ".bm_" + side[k], kpu, *l3_, k, p.sends[k], p.send_credits[k],
                                         sender_id(c.node, k));
            block(*rx_[k], l3b + "/rx[" + side[k] + "]", "receive_port");
            block(*tx_[k], l3b + "/bm[" + std::to_string(k) + "]", "block_mover");   // MoverRole N, E, S, W
        }
        l2_ = &sim.add<L2>(n + ".l2", l2d, c.l2, p.l2);
        block(*l2_, cfb + "/l2", "l2");
        static const char* role[] = {"a", "b", "x", "c"};
        for (std::uint32_t k = 0; k <= kFeeds; ++k) {
            const NodeMover m = static_cast<NodeMover>(kSends + k);
            BlockMover::Config b{c.l2.slots, c.l2.rows_per_slot, c.l2.row_bytes, c.mover_bytes, 2, 8};
            b.port = l2_port(m);
            bm_[k] = &sim.add<BlockMover>(n + ".bm_" + role[k], kpu, b, p.l2);
            MoverPort::Config pc;
            pc.read_port = l3_read_port(m);
            if (m == NodeMover::C) pc.write_port = kSends;
            pc.source = c.node;
            pc.bus_bytes = c.mover_bytes;
            port_[k] = &sim.add<MoverPort>(n + ".l3." + role[k], kpu, *l3_, pc, p.l3_reads[k], p.l3_writes[k]);
            block(*bm_[k], l3b + "/bm[" + std::to_string(kSends + k) + "]", "block_mover");   // MoverRole a, b, x, c
            block(*port_[k], l3b + "/port[" + role[k] + "]", "mover_port");
            const std::string w = n + "." + role[k];
            auto& l3_reads = sim.link<L3RowRead>(w + " l3 reads", *bm_[k], *port_[k], 2);
            auto& l3_data = sim.link<Beat>(w + " l3 data", *port_[k], *bm_[k], 2);
            auto& l3_writes = sim.link<Beat>(w + " l3 writes", *bm_[k], *port_[k], 2);
            auto& w2 = sim.crossing<L2RowWrite>(w + " l2 writes", *bm_[k], *l2_, c.mover_l2_link);
            auto& r2 = sim.crossing<L2RowRead>(w + " l2 reads", *bm_[k], *l2_, c.mover_l2_link);
            auto& d2 = sim.crossing<L2RowData>(w + " l2 data", *l2_, *bm_[k], c.mover_l2_link);
            auto& cr = sim.crossing<SlotCredit>(w + " l2 credits", *l2_, *bm_[k], c.l2.slots, 2, 2);
            bm_[k]->connect(l3_reads, l3_data, l3_writes, w2, r2, d2, cr);
            l2_->connect_mover(l2_port(m), w2, r2, d2, cr);
            Link<SlotCredit>* l3_credits = nullptr;
            if (m == NodeMover::C) {
                // The drain holds at the start the credits of the L3 slots it is the first to fill.
                std::vector<bool> held(c.l3_slots, false);
                for (const MoverPort::Write& x : p.l3_writes[k]) held.at(x.slot) = true;
                l3_credits = &sim.link<SlotCredit>(w + " l3 credits", *port_[k], *bm_[k], c.l3_slots);
                bm_[k]->connect_l3_credits(*l3_credits, held);
            }
            port_[k]->connect(&l3_reads, &l3_data, &l3_writes, l3_credits);
        }
        std::vector<BlockMover*> movers(bm_.begin(), bm_.end());
        L2* l2 = l2_;
        if (!p.commands.empty() || !p.panel.empty())   // the lanes' depths are the schedule's (#916; os: R and C)
            check_feeds(p.commands, p.panel, p.l2, c.array_schedule ? c.array_schedule->lane_depth('A') : c.fabric_rows,
                        c.array_schedule ? c.array_schedule->lane_depth('B') : c.fabric_cols, c.l2.row_bytes);
        if (!p.panel.empty()) {
            pu_ = &sim.add<PanelUnit>(n + ".panel", kpu,
                                      PanelUnit::Config{c.panel_lanes, c.panel_fma_latency, c.panel_div_latency, c.l2.slots,
                                                        c.l2.row_bytes},
                                      p.panel, p.l2);
            // No structure-record block yet: the record (kpu-structure) has no panel unit to name.
            auto& pu_reads = sim.crossing<L2RowRead>(n + " panel reads", *pu_, *l2_, c.panel_link);
            auto& pu_data = sim.crossing<L2RowData>(n + " panel data", *l2_, *pu_, c.panel_link);
            auto& pu_ready = sim.crossing<SlotReady>(n + " l2 panel tile-ready", *l2_, *pu_, 4);
            auto& pu_credits = sim.crossing<SlotCredit>(n + " l2 panel credits", *l2_, *pu_, c.l2.slots, 2, 2);
            auto& pu_writes = sim.crossing<L2RowWrite>(n + " panel->l2", *pu_, *l2_, c.panel_link);
            l2_->connect_panel(pu_reads, pu_data, pu_ready, pu_credits, pu_writes);
            pu_->connect(pu_reads, pu_data, pu_ready, pu_credits, pu_writes);
            PanelUnit* pu = pu_;
            sim.add_invariant(n + " l2 panel credits", [movers, pu, l2] {
                for (const BlockMover* bm : movers) check_l2_slot_credits(*bm, *pu, *l2);
            });
        }
        if (!p.commands.empty()) {
            const std::uint32_t R = c.fabric_rows, C = c.fabric_cols;
            st_ = &sim.add<Streamer>(n + ".st", kpu, c.streamer_config(), p.commands, p.l2);
            array_ = &sim.add<PEArray>(n + ".array", kpu, PEArray::Config{R, C, c.element_bytes, false, c.fp32_mac});
            combiner_ = &sim.add<Combiner>(n + ".combiner", kpu, Combiner::Config{C, C, c.l2.row_bytes, c.fp32_mac, c.element_bytes},
                                             p.commands);
            block(*st_, cfb + "/streamer", "streamer");
            block(*array_, cfb + "/array", "pe_array");
            block(*combiner_, cfb + "/combiner", "combiner");
            auto& st_reads = sim.crossing<L2RowRead>(n + " st reads", *st_, *l2_, c.streamer_link);
            auto& st_data = sim.crossing<L2RowData>(n + " st data", *l2_, *st_, c.streamer_link);
            auto& ready = sim.crossing<SlotReady>(n + " l2 tile-ready", *l2_, *st_, 4);
            auto& st_credits = sim.crossing<SlotCredit>(n + " l2 result credits", *l2_, *st_, c.l2.slots, 2, 2);
            auto& results = sim.crossing<L2RowWrite>(n + " combiner->l2", *combiner_, *l2_, c.result_link);
            // The Combiner's reads of the partials it merges into (an L2 accumulator), and their rows.
            auto& merge_reads = sim.crossing<L2RowRead>(n + " combiner->l2 reads", *combiner_, *l2_, c.streamer_link);
            auto& merge_data = sim.crossing<L2RowData>(n + " l2->combiner", *l2_, *combiner_, c.streamer_link);
            auto& merge_staged = sim.link<SlotCredit>(n + " combiner->st staged", *combiner_, *st_, 4);
            std::vector<Link<L1Element>*> a, b;
            std::vector<Link<ArrayResult>*> north;
            for (std::uint32_t m = 0; m < R; ++m)
                a.push_back(&sim.link<L1Element>(n + " A lane " + std::to_string(m), *st_, *array_, 2));
            for (std::uint32_t m = 0; m < C; ++m) {
                b.push_back(&sim.link<L1Element>(n + " B lane " + std::to_string(m), *st_, *array_, 2));
                north.push_back(&sim.link<ArrayResult>(n + " north " + std::to_string(m), *array_, *combiner_, 2));
            }
            l2_->connect_streamer(st_reads, st_data, ready, &st_credits);
            l2_->connect_combiner(results);
            l2_->connect_combiner_reads(merge_reads, merge_data);
            combiner_->connect_merge(merge_reads, merge_data, merge_staged);
            st_->connect_merge_staged(merge_staged);
            // The L1 vector buffer: two lanes, the Streamer's rows of a vector command into the Combiner.
            auto& va = sim.link<VectorRow>(n + " L1 vector A", *st_, *combiner_, c.vector_rows);
            auto& vb = sim.link<VectorRow>(n + " L1 vector B", *st_, *combiner_, c.vector_rows);
            auto& vc = sim.link<VectorRow>(n + " L1 vector C", *st_, *combiner_, c.vector_rows);   // a box pass's second halo
            st_->connect_vector(va, vb, &vc);
            combiner_->connect_vector(va, vb, &vc);
            st_->connect(st_reads, st_data, ready, a, b, &st_credits);
            array_->connect(a, b, north);
            // The init stream (docs/plans/lu-at-lca.md, step 2): the south edge's links, one a column, only for a
            // program with an init, so every other node's structure is as it was.
            if (std::any_of(p.commands.begin(), p.commands.end(), [](const StreamerCommand& k) { return k.init.lanes > 0; })) {
                std::vector<Link<InitElement>*> init;
                for (std::uint32_t j = 0; j < C; ++j)
                    init.push_back(&sim.link<InitElement>(n + " init " + std::to_string(j), *st_, *array_, 2));
                st_->connect_init(init);
                array_->connect_init(init);
            }
            // The east receiving buffer (#962, step 6b): a pass's rows leave the array's east edge into the Combiner,
            // one link a row, only for a program with a pass, so every other node's structure is as it was.
            if (std::any_of(p.commands.begin(), p.commands.end(), [](const StreamerCommand& k) { return k.pass.has_value(); })) {
                std::vector<Link<L1Element>*> east;
                for (std::uint32_t i = 0; i < R; ++i)
                    east.push_back(&sim.link<L1Element>(n + " east " + std::to_string(i), *array_, *combiner_, 2));
                array_->connect_east(east);
                combiner_->connect_east(east);
            }
            combiner_->connect(north, results);
            Streamer* st = st_;
            PanelUnit* pu = pu_;
            sim.add_invariant(n + " l2 slot credits", [movers, st, pu, l2] {
                check_l2_slot_credits(movers, *st, *l2);
                if (pu) check_l2_slot_credits(*st, *pu, *l2);
            });
        } else {
            sim.add_invariant(n + " l2 slot credits", [movers, l2] { check_l2_slot_credits(movers, *l2); });
        }
    }

    [[nodiscard]] MeshSlots& l3() const { return *l3_; }
    [[nodiscard]] L2& l2() const { return *l2_; }
    [[nodiscard]] ReceivePort& rx(std::uint32_t side) const { return *checked(rx_.at(side), side); }
    [[nodiscard]] SendMover& tx(std::uint32_t side) const { return *checked(tx_.at(side), side); }
    [[nodiscard]] BlockMover& mover(NodeMover m) const { return *bm_.at(l2_port(m)); }
    [[nodiscard]] MoverPort& port(NodeMover m) const { return *port_.at(l2_port(m)); }
    [[nodiscard]] const NodeConfig& config() const { return cfg_; }
    [[nodiscard]] PEArray* array() const { return array_; }      // null: a node that does not compute
    [[nodiscard]] Combiner* combiner() const { return combiner_; }
    [[nodiscard]] Streamer* streamer() const { return st_; }
    [[nodiscard]] PanelUnit* panel() const { return pu_; }       // null: a node with no panel commands

private:
    template <class T>
    T* checked(T* x, std::uint32_t side) const {
        if (!x) throw std::logic_error("cycle::L3Node node" + std::to_string(cfg_.node) + ": side " + std::to_string(side) +
                                       " has no link");
        return x;
    }
    NodeConfig cfg_;
    MeshSlots* l3_ = nullptr;
    L2* l2_ = nullptr;
    std::array<ReceivePort*, kSends> rx_{};
    std::array<SendMover*, kSends> tx_{};
    std::array<BlockMover*, kFeeds + 1> bm_{};
    std::array<MoverPort*, kFeeds + 1> port_{};
    Streamer* st_ = nullptr;
    PEArray* array_ = nullptr;
    Combiner* combiner_ = nullptr;
    PanelUnit* pu_ = nullptr;
};

}  // namespace sw::kpu::cycle
