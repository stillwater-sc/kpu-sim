#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/compute_machine.hpp
// One compute tile on the cycle core: L3 -> BlockMover -> L2 -> Streamer -> L1 lanes -> PE array -> north FIFOs ->
// Combiner -> L2 -> BlockMover -> L3, in the KPU's domain (1 GHz) with the L2 in its own (250 MHz). build_compute
// wires the path to any L3; ComputeMachine is it with the stand-in L3 (l3_standin.hpp), the rig the Combiner's and
// the panel unit's tests drive. It came out of the flat compute subsystem (compute_subsystem.hpp, since deleted), which ran a flat
// program's compute traffic, when the flat format retired (the one-format migration, M6-2).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/compute/block_mover.hpp>
#include <sw/kpu/cycle/compute/combiner.hpp>
#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/l3_standin.hpp>
#include <sw/kpu/cycle/compute/panel_unit.hpp>
#include <sw/kpu/cycle/compute/pe_array.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/cycle/trace.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

// The compute subsystem's components and links, the BlockMover's L3 side left to its L3: what the
// compute machine below (with the stand-in L3) and the joined machine (#548, with the memory
// subsystem's L3 tile) both built, so there is one wiring of the path.
struct ComputeOptions {
    L2::Config l2{6, 64, 4, 16, 4, 2, 1};   // 16-byte rows: a vector of 4 int8 a row (64 rows a slot), 4 int32 a result row
    std::uint32_t lanes = 4;                 // R: the array's rows
    std::uint32_t cols = 0;                  // C: its columns (0: R)
    std::uint32_t fifo_depth = 0;            // the north FIFOs' (0: C)
    bool log = true;                         // the array's MAC and launch log
    std::uint32_t read_delay = 32;
    std::int32_t drain_adjust = 0;
    std::int64_t phase_flip = -1;            // the command whose phase bit is inverted, for the receiver's tests (#891)
    std::uint32_t bus_bytes = 16;
    double kpu_ghz = 1.0;
    double l2_ghz = 0.25;
    std::size_t streamer_link = 32;
    std::size_t result_link = 16;           // the Combiner -> L2 crossing's entries
    // The panel unit's commands (docs/plans/lu-at-lca.md §3.4, step 5b): none, and no panel unit is built.
    PanelProgram panel{};
    std::uint32_t panel_lanes = 16;
    std::uint32_t panel_fma_latency = 4;
    std::uint32_t panel_div_latency = 12;
    std::size_t panel_link = 16;            // its crossings' entries
    Tracer* tracer = nullptr;
};

struct ComputeParts {
    BlockMover* bm = nullptr;
    L2* l2 = nullptr;
    Streamer* st = nullptr;
    PEArray* array = nullptr;
    Combiner* combiner = nullptr;
    PanelUnit* panel = nullptr;             // when the options have panel commands
    // The BlockMover's L3 side, for its L3 to connect: its read requests, the beats back, its writes.
    Link<L3RowRead>* l3_reads = nullptr;
    Link<Beat>* l3_data = nullptr;
    Link<Beat>* l3_writes = nullptr;
};

// Adds the BlockMover, the L2, the Streamer, the array and the Combiner to `sim`, the BlockMover's
// L3 links to `l3`, and wires everything but the L3's end of those links. Registers the three-way
// L2 slot-credit check.
inline ComputeParts build_compute(Simulator& sim, Domain& kpu, Domain& l2d, Component& l3, const L2Program& program,
                                  const StreamerProgram& commands, const ComputeOptions& o) {
    const std::uint32_t cols = o.cols ? o.cols : o.lanes;
    ComputeParts p;
    p.bm = &sim.add<BlockMover>("bm", kpu, BlockMover::Config{o.l2.slots, o.l2.rows_per_slot, o.l2.row_bytes, o.bus_bytes, 2, 8},
                                program);
    p.l2 = &sim.add<L2>("l2", l2d, o.l2, program);
    p.st = &sim.add<Streamer>("st", kpu,
                              Streamer::Config{o.lanes, cols, o.l2.slots, o.l2.rows_per_slot, o.l2.row_bytes, 1,
                                               o.read_delay, 0, o.drain_adjust, 0, o.phase_flip},
                              commands, program);
    p.array = &sim.add<PEArray>("array", kpu, PEArray::Config{o.lanes, cols, 1, o.log});
    p.combiner = &sim.add<Combiner>("combiner", kpu, Combiner::Config{cols, o.fifo_depth ? o.fifo_depth : cols, o.l2.row_bytes},
                                    commands);
    if (!o.panel.empty())
        p.panel = &sim.add<PanelUnit>("panel", kpu,
                                      PanelUnit::Config{o.panel_lanes, o.panel_fma_latency, o.panel_div_latency,
                                                        o.l2.slots, o.l2.row_bytes},
                                      o.panel, program);
    check_feeds(commands, o.panel, program, o.lanes, cols, o.l2.row_bytes);   // a result row over N rows (#941)
    BlockMover& bm = *p.bm;
    L2& l2 = *p.l2;
    Streamer& st = *p.st;
    PEArray& array = *p.array;
    Combiner& combiner = *p.combiner;
    p.l3_reads = &sim.link<L3RowRead>("bm->l3 reads", bm, l3, 2);
    p.l3_data = &sim.link<Beat>("l3->bm", l3, bm, 2);
    p.l3_writes = &sim.link<Beat>("bm->l3 writes", bm, l3, 2);
    auto& l2_writes = sim.crossing<L2RowWrite>("bm->l2 writes", bm, l2, 4);
    auto& l2_reads = sim.crossing<L2RowRead>("bm->l2 reads", bm, l2, 4);
    auto& l2_data = sim.crossing<L2RowData>("l2->bm", l2, bm, 4);
    auto& credits = sim.crossing<SlotCredit>("l2 credits", l2, bm, o.l2.slots, 2, 2);
    auto& st_reads = sim.crossing<L2RowRead>("st->l2 reads", st, l2, o.streamer_link);
    auto& st_data = sim.crossing<L2RowData>("l2->st", l2, st, o.streamer_link);
    auto& ready = sim.crossing<SlotReady>("l2 tile-ready", l2, st, 4);
    auto& st_credits = sim.crossing<SlotCredit>("l2 result credits", l2, st, o.l2.slots, 2, 2);
    auto& results = sim.crossing<L2RowWrite>("combiner->l2", combiner, l2, o.result_link);
    std::vector<Link<L1Element>*> a, b;
    std::vector<Link<ArrayResult>*> c;
    for (std::uint32_t m = 0; m < o.lanes; ++m)
        a.push_back(&sim.link<L1Element>("A lane " + std::to_string(m), st, array, 2));
    for (std::uint32_t m = 0; m < cols; ++m) {
        b.push_back(&sim.link<L1Element>("B lane " + std::to_string(m), st, array, 2));
        c.push_back(&sim.link<ArrayResult>("north " + std::to_string(m), array, combiner, 2));
    }
    bm.connect(*p.l3_reads, *p.l3_data, *p.l3_writes, l2_writes, l2_reads, l2_data, credits);
    l2.connect(l2_writes, l2_reads, l2_data, credits);
    l2.connect_streamer(st_reads, st_data, ready, &st_credits);
    l2.connect_combiner(results);
    st.connect(st_reads, st_data, ready, a, b, &st_credits);
    array.connect(a, b, c);
    combiner.connect(c, results);
    sim.add_invariant("l2 slot credits", [&bm, &st, &l2] { check_l2_slot_credits(bm, st, l2); });
    if (PanelUnit* pu = p.panel) {
        auto& pu_reads = sim.crossing<L2RowRead>("panel->l2 reads", *pu, l2, o.panel_link);
        auto& pu_data = sim.crossing<L2RowData>("l2->panel", l2, *pu, o.panel_link);
        auto& pu_ready = sim.crossing<SlotReady>("l2 panel tile-ready", l2, *pu, 4);
        auto& pu_credits = sim.crossing<SlotCredit>("l2 panel credits", l2, *pu, o.l2.slots, 2, 2);
        auto& pu_writes = sim.crossing<L2RowWrite>("panel->l2", *pu, l2, o.panel_link);
        l2.connect_panel(pu_reads, pu_data, pu_ready, pu_credits, pu_writes);
        pu->connect(pu_reads, pu_data, pu_ready, pu_credits, pu_writes);
        sim.add_invariant("l2 panel credits", [&bm, &st, pu, &l2] {
            check_l2_slot_credits(bm, *pu, l2);
            check_l2_slot_credits(st, *pu, l2);
        });
    }
    return p;
}

// The whole path with the stand-in L3 (step 2d's rig, #545, made the library's: kpu-run and the
// tests build the same machine).
struct ComputeMachine {
    using Options = ComputeOptions;

    std::uint32_t cols;
    Simulator sim;
    Domain& kpu;
    Domain& l2d;
    L3Standin& l3;
    ComputeParts parts;
    BlockMover& bm;
    L2& l2;
    Streamer& st;
    PEArray& array;
    Combiner& combiner;

    ComputeMachine(const L2Program& program, const StreamerProgram& commands, const Options& o)
        : cols(o.cols ? o.cols : o.lanes),
          kpu(traced(sim, o.tracer).add_domain(Domain::from_ghz("kpu", o.kpu_ghz))),
          l2d(sim.add_domain(Domain::from_ghz("l2", o.l2_ghz))),
          l3(sim.add<L3Standin>("l3", kpu, o.bus_bytes)),
          parts(build_compute(sim, kpu, l2d, l3, program, commands, o)),
          bm(*parts.bm),
          l2(*parts.l2),
          st(*parts.st),
          array(*parts.array),
          combiner(*parts.combiner) {
        l3.connect(*parts.l3_reads, *parts.l3_data, *parts.l3_writes);
    }

private:
    static Simulator& traced(Simulator& s, Tracer* t) {
        if (t) s.attach(*t);
        return s;
    }
};

}  // namespace sw::kpu::cycle
