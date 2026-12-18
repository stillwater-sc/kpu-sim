#pragma once
// ============================================================================
// tests/cycle/l2_bm_rig.hpp
// L3 -> BlockMover -> L2 and back, for step 2a's tests (#542): the BlockMover in the KPU's domain
// (1 GHz by default), the L2 in its own (250 MHz by default), a crossing each way between them; and
// a stand-in for L3 in the KPU's domain.
//
// THE STAND-IN L3 holds bytes at addresses, loaded directly (plan §5.2: "the L3s start with A and B
// in the slots the program places them in ... or the same state loaded directly"). It serves the
// BlockMover's row reads in order, one beat of the bus a clock, and takes its writeback one beat a
// clock. Phase 1's L3Tile gets the BlockMover's ports at the join (step 3), where their contention
// with the DMA engine's can be measured; until then this stand-in is the BlockMover's L3.
//
// The rig registers check_l2_slot_credits as an invariant, so it holds every cycle of every run.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/compute/block_mover.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/l3_standin.hpp>
#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/simulator.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle::test {

// One vector an L2 row (block-algebra-programs.md step 1b): a command's operand of `lanes` lanes of k elements
// takes (nv − 1)·depth + lanes rows, lane m's vector v in row v·depth + m (l2_program.hpp).
inline std::uint32_t vector_rows(std::uint32_t lanes, std::uint32_t k, std::uint32_t depth) {
    return static_cast<std::uint32_t>(L2Action::dense_l2_rows(lanes, k, depth));
}
// Lays one command's lanes into L3 at `at` as the L2 rows a strided Move copies, `row_bytes` apart: lane m's
// vector v (its elements [v·depth, (v + 1)·depth), `element_bytes` each) at the start of row v·depth + m, the rest
// of the row and the rows no lane fills zero.
inline void load_vectors(L3Standin& l3, std::uint64_t at, const std::vector<std::vector<std::uint8_t>>& lanes,
                         std::uint32_t depth, std::uint32_t row_bytes, std::uint32_t element_bytes = 1) {
    const auto n = static_cast<std::uint32_t>(lanes.empty() ? 0 : lanes[0].size() / element_bytes);
    const std::uint32_t d = L2Action::dense_vectors(n, depth) > 1 ? depth : n;
    std::vector<std::vector<std::uint8_t>> rows(vector_rows(static_cast<std::uint32_t>(lanes.size()), n, depth),
                                                std::vector<std::uint8_t>(row_bytes, 0));
    for (std::size_t m = 0; m < lanes.size(); ++m)
        for (std::uint32_t k = 0; k < n; ++k)
            for (std::uint32_t i = 0; i < element_bytes; ++i)
                rows[(k / d) * depth + m][std::size_t(k % d) * element_bytes + i] = lanes[m][std::size_t(k) * element_bytes + i];
    for (std::size_t r = 0; r < rows.size(); ++r) l3.load(at + std::uint64_t(r) * row_bytes, rows[r]);
}

using sw::kpu::cycle::L3Standin;

struct L2BmRig {
    struct Options {
        L2::Config l2{};
        std::uint32_t bus_bytes = 64;
        std::uint32_t row_buffers = 2;
        std::uint32_t read_window = 8;
        double kpu_ghz = 1.0;
        double l2_ghz = 0.25;
        std::size_t l3_link = 2;     // the L3 links' credits
        std::size_t l2_link = 4;     // the crossings' entries
        Cycle credit_sync = 2;       // the edges of the mover's clock before it sees a slot credit
        Tracer* tracer = nullptr;
    };

    Simulator sim;
    Domain& kpu;
    Domain& l2d;
    L3Standin& l3;
    BlockMover& bm;
    L2& l2;
    Link<L3RowRead>& l3_reads;
    Link<Beat>& l3_data;
    Link<Beat>& l3_writes;
    Link<L2RowWrite>& l2_writes;
    Link<L2RowRead>& l2_reads;
    Link<L2RowData>& l2_data;
    Link<SlotCredit>& credits;

    L2BmRig(const L2Program& program, const Options& o)
        : kpu(traced(sim, o.tracer).add_domain(Domain::from_ghz("kpu", o.kpu_ghz))),
          l2d(sim.add_domain(Domain::from_ghz("l2", o.l2_ghz))),
          l3(sim.add<L3Standin>("l3", kpu, o.bus_bytes)),
          bm(sim.add<BlockMover>("bm", kpu,
                                 BlockMover::Config{o.l2.slots, o.l2.rows_per_slot, o.l2.row_bytes, o.bus_bytes,
                                                    o.row_buffers, o.read_window},
                                 program)),
          l2(sim.add<L2>("l2", l2d, o.l2, program)),
          l3_reads(sim.link<L3RowRead>("bm->l3 reads", bm, l3, o.l3_link)),
          l3_data(sim.link<Beat>("l3->bm", l3, bm, o.l3_link)),
          l3_writes(sim.link<Beat>("bm->l3 writes", bm, l3, o.l3_link)),
          l2_writes(sim.crossing<L2RowWrite>("bm->l2 writes", bm, l2, o.l2_link)),
          l2_reads(sim.crossing<L2RowRead>("bm->l2 reads", bm, l2, o.l2_link)),
          l2_data(sim.crossing<L2RowData>("l2->bm", l2, bm, o.l2_link)),
          credits(sim.crossing<SlotCredit>("l2 credits", l2, bm, o.l2.slots, o.credit_sync, 2)) {
        l3.connect(l3_reads, l3_data, l3_writes);
        bm.connect(l3_reads, l3_data, l3_writes, l2_writes, l2_reads, l2_data, credits);
        l2.connect(l2_writes, l2_reads, l2_data, credits);
        sim.add_invariant("l2 slot credits", [this] { check_l2_slot_credits(bm, l2); });
    }

private:
    static Simulator& traced(Simulator& s, Tracer* t) {
        if (t) s.attach(*t);
        return s;
    }
};

}  // namespace sw::kpu::cycle::test
