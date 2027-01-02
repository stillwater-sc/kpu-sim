#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/combiner.hpp
// The north result FIFOs and the Combiner on the cycle core (#545; docs/plans/cycle-based-kpu-
// prototype.md §5.1, step 2d; the RTL's result path, embodied-ai-soc-generator b57c881,
// tiles/systolic/controller/result_path.py): the array's results into the result's L2 slot.
//
// THE RECEIVING L1 STREAM BUFFER (#891, docs/plans/result-path.md §3.3) takes the result each column of the
// array drives out of its north edge, and turns the columns back into rows. Two tiles' results interleave in a
// column when the second reduction ends an odd gap after the first (the Streamer's drain rule, #890), and they
// have opposite PHASES (the bit on the wire, the parity of the reduction's end: streamer.hpp). So each column has
// TWO FIFOs, one a phase, and a word goes into its phase's. It is steered by the bit and by order alone:
//   - two tiles of one phase never share a column, and a tile's words reach column 0 before any other column, in
//     the order the reductions end, which is the program's. So when column 0 takes a phase's word with no tile of
//     that phase open, the word opens the next result tile in program order for that phase;
//   - every column takes h words of each tile (a column past the tile's takes padded ones, counted and dropped),
//     so a column moves on to its phase's next tile after h words, and a word's row is its count.
// A ROW LEAVES when every column of its tile holds its element at the head of its phase's FIFO; when both phases
// have one, the older tile's goes first. A phase holds at most THREE tiles in the receiver (kPhaseTiles): equal
// tiles need one, and a tile finishing in the far columns with the next of its phase starting in column 0 two, but
// the rows are written one a clock, older first, so a tile can stay longer behind another's. A fourth is an
// L1Fault, and a program that can need one is refused before it runs (receiver_refusal, below; decided 2026-12-16). The fabric has no flow control, so results never wait: a FIFO past its depth is
// an L1Fault, and so is a result with no result tile to go to (the RTL's RESULT_WITHOUT_COMMAND). A program whose
// results come faster than the L2 takes them, on the fastest schedule, is refused before it runs too
// (receiver_drain_refusal, below, #1018).
// The wire's shadow fields (ArrayResult's command and row) are never read to steer: each word is CHECKED against
// the tile and row the receiver gave it, and a mismatch (a wrong phase bit) is an L1Fault.
//
// THE COMBINER writes each row as it leaves into the result tile's L2 slot (a Result, l2_program.hpp),
// applying the tile's epilogue: bias[j] added to column j, then ReLU. A row is the tile's w int32
// results, little-endian, in the L2's row; a row wider than the L2's is its N consecutive rows (#941, the
// static data path: the row never widens), all N written in the one clock. The tile's first row ACQUIREs the slot in the L2 and its
// last SIGNALs it READY. RESULT is the clock the Combiner writes the tile's last row: the slot is
// then the BlockMover's to write back. The Combiner's write port has the L2's banks first. An array
// tile's whole row waits in the FIFOs while the crossing into the L2 is full (write_waits): two tiles'
// rows come up to one a clock, more than the L2's banks may take. A vector tile's row cannot wait: one
// the L2 does not take at once is an L1Fault. (The merge of partials is below.)
//
// THE MERGE OF A PARTIAL (#618; docs/01-architecture/combiner.md): a result tile whose command says
// `merge` is added into the tile its slot holds, an L2 accumulator's read-modify-write. As the tile comes
// STAGED before it runs: the Combiner reads the next merge's partial into its buffer (connect_merge: its
// own read port; the L2 serves it once the slot holds the residency the merge follows with every consumer
// of it done), then sends the Streamer a token (connect_merge_ready). The Streamer fires a merging command
// only on its token, so the merge's results never wait for their partial: the FIFOs cannot overflow on a
// merge. One partial is staged at a time, in the commands' order. A row of the merge leaves as its results
// do; it is the partial plus the array's results, int32 with wrap, the epilogue not applied (it is the
// first tile's), and its first row REACQUIREs the slot.
//
// THE EAST RECEIVING BUFFER (#962, docs/plans/streamer-combiner-instructions.md step 6b) takes a pass's elements as
// they leave the array's east edge, a link a row, in order (pe_array.hpp). A pass tile's row m is the receiver's row
// first + m: once it holds the tile's k elements, the Combiner writes them, at the array's operand width and with the
// tile's ReLU, into the slot's row m, one row a clock, in the program's tile order as a vector tile's. An element of
// another command, or out of order, where the row's belongs is an L1Fault.
//
// The result tiles are the Streamer program's (streamer.hpp): each reduction-ending command that
// names one, in command order, as the rows arrive.
//
// COUNTERS. A result tile is an item: it arrives with its first result and completes at `result`.
// The Combiner is busy in a clock a FIFO holds a result or it writes a row.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/compute/array_observer.hpp>
#include <sw/kpu/cycle/compute/block_mover.hpp>
#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/pe_array.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/link.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

class Combiner : public Component {
public:
    struct Config {
        std::uint32_t cols = 4;         // C: the array's columns, one FIFO each
        std::uint32_t fifo_depth = 4;   // results each of a column's two phase FIFOs holds
        std::uint32_t row_bytes = 16;   // the L2's row: at least 4 bytes a column of a tile
        // The PE array's MAC is fp32 (fused): its result words pass through as they are. A merge into an L2
        // partial, and the int32 epilogue, are refused on its results: L-B fuses each product of a reduction
        // into C, and a merge would add a separately rounded sum (docs/plans/lu-at-lca.md, Q5).
        bool fp32 = false;
        // The array's operands' width (1: int8, 4: fp32): a pass's result row is its elements at it (#962).
        std::uint32_t element_bytes = 1;
    };
    // A result tile's clocks: each row's write, and `result`.
    struct Record {
        std::uint32_t command = 0;
        std::vector<Cycle> rows;
        std::optional<Cycle> result;
    };

    Combiner(std::string name, Domain& d, Config cfg, const StreamerProgram& program)
        : Component(std::move(name), d), config_(cfg) {
        if (cfg.cols == 0 || cfg.fifo_depth == 0 || cfg.row_bytes == 0)
            throw std::invalid_argument("cycle::Combiner " + this->name() +
                                        ": the columns, the FIFO depth and the row must be positive");
        for (std::size_t i = 0; i < program.size(); ++i) {
            const StreamerCommand& c = program[i];
            if (!c.result) continue;
            if (c.pass) {   // its rows from the east receiver: k elements a row, at the operands' width (#962)
                if (!c.result->epilogue.bias.empty() || c.result->merge ||
                    std::uint64_t(c.k) * cfg.element_bytes > cfg.row_bytes || (c.result->epilogue.relu && cfg.fp32))
                    throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                                "'s pass result: " + std::to_string(c.k) + " elements of " +
                                                std::to_string(cfg.element_bytes) + " bytes into a " +
                                                std::to_string(cfg.row_bytes) + "-byte row, overwritten, with ReLU on "
                                                "an int8 operand at most");
                Tile t{static_cast<std::uint32_t>(i), c.result->slot, c.result->tile, c.a.lanes, c.k, c.result->epilogue,
                       false, std::nullopt, 1};
                t.pass = c.pass->first;
                tiles_.push_back(t);
                continue;
            }
            if (c.vector) {   // its rows come from the L1 vector buffer: k words a row
                const bool epilogue = !c.result->epilogue.bias.empty() || c.result->epilogue.relu;
                if (epilogue && (c.vector->fp32 || c.result->merge || c.vector->op == StreamerCommand::Vector::Op::BoxH ||
                                 c.vector->op == StreamerCommand::Vector::Op::BoxV))
                    throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                                "'s epilogue (an int32 bias and ReLU) on a vector result it does not apply to");
                if (!c.result->epilogue.bias.empty() && c.result->epilogue.bias.size() != c.k)
                    throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                                "'s bias of " + std::to_string(c.result->epilogue.bias.size()) + " for " +
                                                std::to_string(c.k) + " columns");
                // A vector row wider than the L2's row is N consecutive rows (#941), of whole words: its operands' as
                // the Streamer reads them, its result's as it is written.
                if (cfg.row_bytes < 4 ||
                    (std::uint64_t(std::max(c.k, c.vector->in_cols)) * 4 > cfg.row_bytes && cfg.row_bytes % 4 != 0))
                    throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                                "'s vector rows are " + std::to_string(std::max(c.k, c.vector->in_cols)) +
                                                " words, in a " + std::to_string(cfg.row_bytes) + "-byte row");
                tiles_.push_back({static_cast<std::uint32_t>(i), c.result->slot, c.result->tile, c.a.lanes, c.k,
                                  c.result->epilogue, c.result->merge, c.vector,
                                  L2Action::lane_rows_of(c.k, 4, cfg.row_bytes)});
                continue;
            }
            if (cfg.fp32 && (c.result->merge || !c.result->epilogue.bias.empty() || c.result->epilogue.relu))
                throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                            (c.result->merge ? " merges into an L2 partial" : " has an int32 epilogue") +
                                            ", and the PE array's MAC is fp32: a reduction stays in the array's chain, "
                                            "each product fused into its accumulator, as L-B computes it");
            // A result row of w int32 wider than the L2's row takes N consecutive rows (#941): the row never widens.
            // Its words never straddle two rows: a row over several holds whole words.
            if (c.b.lanes > cfg.cols || cfg.row_bytes < 4 ||
                (std::uint64_t(c.b.lanes) * 4 > cfg.row_bytes && cfg.row_bytes % 4 != 0))
                throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                            "'s result tile is " + std::to_string(c.b.lanes) + " columns, for " +
                                            std::to_string(cfg.cols) + " FIFOs and a " +
                                            std::to_string(cfg.row_bytes) + "-byte row");
            tiles_.push_back({static_cast<std::uint32_t>(i), c.result->slot, c.result->tile, c.a.lanes, c.b.lanes,
                              c.result->epilogue, c.result->merge, std::nullopt,
                              L2Action::lane_rows_of(c.b.lanes, 4, cfg.row_bytes)});
        }
        clear();
    }

    // The merges' reads of their partials, and the rows back (#618), and the tokens that tell the
    // Streamer a merge's partial is staged. A program with no merge needs none.
    void connect_merge(Link<L2RowRead>& reads, Link<L2RowData>& data, Link<SlotCredit>& staged) {
        merge_reads_ = &reads;
        merge_data_ = &data;
        merge_staged_ = &staged;
    }
    // The L1 vector buffer's two lanes, from the Streamer (#618): the vector commands' A and B rows.
    void connect_vector(Link<VectorRow>& a, Link<VectorRow>& b, Link<VectorRow>* c = nullptr) {
        vector_in_[0] = &a;
        vector_in_[1] = &b;
        vector_in_[2] = c;
    }
    // The east receiving buffer's links, one per array row (#962, step 6b): a pass's elements, out of the array's east
    // edge. A program with no pass needs none.
    void connect_east(std::vector<Link<L1Element>*> east) {
        east_in_ = std::move(east);
        east_.assign(east_in_.size(), {});
    }
    // north: one link per column, from the array; writes: the result rows into the L2.
    void connect(std::vector<Link<ArrayResult>*> north, Link<L2RowWrite>& writes) {
        if (north.size() != config_.cols)
            throw std::invalid_argument("cycle::Combiner " + name() + ": " + std::to_string(north.size()) +
                                        " north links for " + std::to_string(config_.cols) + " columns");
        // A result row's N L2 rows go into the crossing in one clock: it must hold them, or the row never goes.
        for (const Tile& t : tiles_)
            if (t.span > writes.capacity())
                throw std::invalid_argument("cycle::Combiner " + name() + ": command " + std::to_string(t.command) +
                                            "'s result rows take " + std::to_string(t.span) + " L2 rows each, and the "
                                            "crossing into the L2 holds " + std::to_string(writes.capacity()));
        north_ = std::move(north);
        writes_ = &writes;
    }

    void evaluate(Cycle now) override {
        if (!writes_) throw std::logic_error(where(now) + ": not connected");
        bool moved = false;
        // Each column's results into its phase's FIFO, steered by the bit and by order (above).
        for (std::uint32_t j = 0; j < config_.cols; ++j)
            while (north_[j]->can_pop(now)) {
                take(now, j, north_[j]->pop(now));
                moved = true;
            }
        // The east receiving buffer (#962): each row's elements, in order, as they leave the array's east edge.
        for (std::size_t i = 0; i < east_in_.size(); ++i)
            while (east_in_[i]->can_pop(now)) {
                east_[i].push_back(east_in_[i]->pop(now));
                if (observer_)
                    observer_->on_east_in(now, static_cast<std::uint32_t>(i), east_[i].back().command, east_[i].back().k);
                moved = true;
            }
        // The next merge's partial, staged: its rows read and taken as they come back, then its token.
        if (stage_ < tiles_.size()) {
            const Tile& t = tiles_[stage_];
            if (!merge_reads_ || !merge_data_ || !merge_staged_)
                throw std::logic_error(where(now) + ": " + t.tile.to_string() + " merges into slot " +
                                       std::to_string(t.slot) + ", and the Combiner's merge links are not connected");
            const std::uint32_t l2_rows = t.l2_rows();   // a result row's N L2 rows each (#941)
            while (asked_ < l2_rows && merge_reads_->can_push(now)) {
                L2RowRead q{++id_, t.slot, asked_, t.tile, asked_ == 0, asked_ + 1 == l2_rows, std::nullopt, true, {}};
                merge_reads_->push(now, q);
                ++asked_;
                moved = true;
            }
            while (merge_data_->can_pop(now)) {
                L2RowData d = merge_data_->pop(now);
                if (d.slot != t.slot || d.row >= l2_rows || partial_[d.row])   // the staged merge's
                    throw std::logic_error(where(now) + ": a partial's row " + std::to_string(d.row) + " of slot " +
                                           std::to_string(d.slot) + ", not one " + t.tile.to_string() + " awaits");
                partial_[d.row] = std::move(d.bytes);
                partial_by_ = d.by;   // the partial's writer (cause.hpp): the merging command's slot gate names it
                ++partial_in_;
                moved = true;
            }
            if (partial_in_ == l2_rows && !token_sent_ && merge_staged_->can_push(now)) {
                merge_staged_->push(now, SlotCredit{++id_, t.slot, partial_by_});
                token_sent_ = true;
                moved = true;
            }
        }
        // A vector row over N L2 rows (#941) goes a row a clock, the L2's write rate (a write port a bank): its
        // rows after the first, before the tile's next row.
        if (!vout_.empty()) {
            vector_part(now, moved);
        } else if (head_ < tiles_.size() && tiles_[head_].vector) {   // its rows from the vector buffer, element by element
            vector_tile(now, moved);
        } else if (head_ < tiles_.size() && tiles_[head_].pass) {   // its rows from the east receiver
            east_row(now, moved);
        } else if (head_ < tiles_.size()) {
            array_row(now, moved);
        }
        bool held = false;
        for (const auto& f : fifos_) held = held || !f[0].empty() || !f[1].empty();
        for (const auto& e : east_) held = held || !e.empty();
        if (moved || held) counters().busy();
        if (observer_) {   // the FIFOs at the end of the clock, for the record (aflow version 4); sized in observe()
            for (std::uint32_t j = 0; j < config_.cols; ++j)
                for (std::uint32_t p = 0; p < 2; ++p)
                    occupancy_[2 * j + p] = static_cast<std::uint16_t>(fifos_[j][p].size());
            observer_->on_fifos(now, occupancy_);
        }
    }

    // The receiving buffer's observer (array_observer.hpp): null, the default, observes nothing. The frame it is
    // given each clock is sized here, before the observer is set, so a clock allocates nothing (an allocation that
    // fails, fails the attach, not the run).
    void observe(CombinerObserver* o) {
        if (o) occupancy_.resize(std::size_t(config_.cols) * 2);
        observer_ = o;
    }

    [[nodiscard]] bool idle() const override {
        for (const auto& f : fifos_)
            if (!f[0].empty() || !f[1].empty()) return false;
        for (const auto& e : east_)
            if (!e.empty()) return false;
        // No partial's read still out, and no staged partial's token still to send.
        const bool unsent = stage_ < tiles_.size() && partial_in_ == tiles_[stage_].l2_rows() && !token_sent_;
        return asked_ == partial_in_ && !unsent && vout_.empty();
    }

    void check(Cycle now) const override {
        for (std::uint32_t j = 0; j < config_.cols; ++j)
            for (std::uint32_t p = 0; p < 2; ++p)
                if (fifos_[j][p].size() > config_.fifo_depth)
                    throw std::logic_error(where(now) + ": column " + std::to_string(j) + "'s phase-" + std::to_string(p) +
                                           " FIFO holds " + std::to_string(fifos_[j][p].size()) + " results");
        for (std::uint32_t p = 0; p < 2; ++p)
            if (live(p) > kPhaseTiles)
                throw std::logic_error(where(now) + ": phase " + std::to_string(p) + " holds " + std::to_string(live(p)) +
                                       " tiles");
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        std::string d = head_ < tiles_.size()
                            ? "result tile " + std::to_string(head_) + " of " + std::to_string(tiles_.size()) + " (" +
                                  tiles_[head_].tile.to_string() + " in slot " + std::to_string(tiles_[head_].slot) +
                                  ": " + std::to_string(records_[head_].rows.size()) + " of " +
                                  std::to_string(tiles_[head_].rows) + " rows written)"
                            : "all " + std::to_string(tiles_.size()) + " result tiles written";
        d += "; FIFOs (phase 0/1):";
        for (const auto& f : fifos_) d += " " + std::to_string(f[0].size()) + "/" + std::to_string(f[1].size());
        return d;
    }

    [[nodiscard]] const Config& config() const { return config_; }
    // Its north FIFOs, two phases a column, each fifo_depth results; and, when the array's east edge feeds it, the
    // east receiver, a row a link (#1023).
    [[nodiscard]] std::vector<Station> stations() const override {
        std::vector<Station> s{{"north", "result_buffer", {{"count", 2ull * config_.cols}, {"depth", config_.fifo_depth}}}};
        if (!east_in_.empty()) s.push_back({"east", "result_buffer", {{"count", east_in_.size()}}});
        return s;
    }
    [[nodiscard]] const std::vector<Record>& records() const { return records_; }
    [[nodiscard]] std::uint64_t dropped() const { return dropped_; }
    // Clocks an array tile's whole row waited in the FIFOs for room in the crossing into the L2.
    [[nodiscard]] std::uint64_t write_waits() const { return write_waits_; }
    // Column j's FIFOs: the results they hold now, and the most they held at once; and each phase's alone.
    [[nodiscard]] std::size_t fifo(std::uint32_t j) const { return fifos_.at(j)[0].size() + fifos_.at(j)[1].size(); }
    [[nodiscard]] std::size_t fifo_max(std::uint32_t j) const { return fifo_max_.at(j); }
    [[nodiscard]] std::size_t fifo(std::uint32_t j, std::uint32_t phase) const { return fifos_.at(j).at(phase).size(); }
    [[nodiscard]] std::size_t fifo_max(std::uint32_t j, std::uint32_t phase) const { return phase_max_.at(j).at(phase); }
    // The most result tiles a phase held in the receiver at once (at most kPhaseTiles).
    [[nodiscard]] std::size_t phase_tiles_max(std::uint32_t phase) const { return live_max_[phase & 1]; }
    // The result tiles a phase holds: a queue entry each (its slot, rows and epilogue). 600 random sequences on an
    // 8 x 8 array needed at most 3 (docs/plans/result-path.md §3.3).
    static constexpr std::size_t kPhaseTiles = 3;

private:
    struct Tile {
        std::uint32_t command, slot;
        TileID tile;
        std::uint32_t rows, cols;
        StreamerCommand::Epilogue epilogue;
        bool merge = false;   // into the partial the slot holds
        std::optional<StreamerCommand::Vector> vector;   // a vector command's: rows from the vector buffer
        std::uint32_t span = 1;   // the L2 rows of one result row: N consecutive rows, for a row wider than the L2's
        [[nodiscard]] std::uint32_t l2_rows() const { return rows * span; }
        std::optional<std::uint32_t> pass{};   // a pass's (#962): its rows from the east receiver, row m from row pass + m
    };
    // A word in a phase FIFO: its value, and the tile and row the receiver gave it (its own counts, not the wire's).
    struct Word {
        std::int32_t value = 0;
        std::size_t tile = 0;
        std::uint32_t row = 0;
    };
    // Where column j is in a phase: the index of its tile in that phase's order, and the words of it taken.
    struct Place {
        std::size_t at = 0;
        std::uint32_t taken = 0;
    };
    // The tiles a phase holds in the receiver: opened, not yet written.
    [[nodiscard]] std::size_t live(std::uint32_t p) const { return order_[p].size() - written_[p]; }

    // Column j's result `r`, steered by its phase bit and the column's count (above), checked against the shadow.
    void take(Cycle now, std::uint32_t j, const ArrayResult& r) {
        const std::uint32_t p = r.phase ? 1 : 0;
        const std::string from = "a result from PE(" + std::to_string(r.row) + "," + std::to_string(j) + ") for command " +
                                 std::to_string(r.command);
        const auto no_tile = [&] {
            return L1Fault(where(now) + ": " + from + ", which produces no result tile still to write");
        };
        // The bit against the clock (result-path.md §3.2): a word of phase p reaches column j in a clock of parity
        // p + j + the path's latency, the same for every word. The first word sets it; a word whose bit disagrees
        // is a wrong bit, even on a tile that shares its column with none (where steering by order would not notice).
        const std::uint32_t parity = static_cast<std::uint32_t>((now + j + p) & 1);
        if (!parity_) parity_ = parity;
        if (parity != *parity_)
            throw L1Fault(where(now) + ": " + from + " carries phase bit " + std::to_string(p) +
                          ", which disagrees with the clock it reached column " + std::to_string(j) + " in");
        Place& at = place_[j][p];
        if (at.at == order_[p].size()) {   // the column has no tile of this phase open
            if (j != 0)
                throw L1Fault(where(now) + ": " + from + ", phase " + std::to_string(p) + ", reached column " +
                              std::to_string(j) + " before any reached column 0");
            while (next_ < tiles_.size() && (tiles_[next_].vector || tiles_[next_].pass)) ++next_;
            if (next_ == tiles_.size()) throw no_tile();
            order_[p].push_back(next_++);
            live_max_[p] = std::max(live_max_[p], live(p));
            if (live(p) > kPhaseTiles)
                throw L1Fault(where(now) + ": " + from + " opens tile " + std::to_string(live(p)) + " of phase " +
                              std::to_string(p) + " in the receiving buffer, which holds " + std::to_string(kPhaseTiles) +
                              " a phase");
        }
        const std::size_t n = order_[p][at.at];
        const Tile& t = tiles_[n];
        const std::uint32_t row = at.taken;
        if (++at.taken == t.rows) {
            ++at.at;
            at.taken = 0;
        }
        // The shadow check: the tile and row the bit and the count gave the word are its own.
        if (r.command != t.command || r.row != row) {
            const auto it = by_command_.find(r.command);
            if (it == by_command_.end() || done_[it->second]) throw no_tile();
            throw L1Fault(where(now) + ": " + from + " was steered by its phase bit (" + std::to_string(p) + ") to row " +
                          std::to_string(row) + " of command " + std::to_string(t.command) + "'s tile");
        }
        if (observer_) observer_->on_word_in(now, j, p, t.command, row, r.padded);
        if (r.padded) {   // a column past the tile's: counted, and dropped
            ++dropped_;
            return;
        }
        if (j >= t.cols)
            throw std::logic_error(where(now) + ": " + from + ", past its " + std::to_string(t.rows) + " x " +
                                   std::to_string(t.cols) + " tile");
        if (!started_[n]) {
            started_[n] = true;
            counters().accept();
        }
        fifos_[j][p].push_back(Word{r.value, n, row});
        phase_max_[j][p] = std::max(phase_max_[j][p], fifos_[j][p].size());
        fifo_max_[j] = std::max(fifo_max_[j], fifo(j));
        if (fifos_[j][p].size() > config_.fifo_depth)
            throw L1Fault(where(now) + ": column " + std::to_string(j) + "'s north FIFO overflows its " +
                          std::to_string(config_.fifo_depth) + " results (phase " + std::to_string(p) + ")");
    }
    static std::uint32_t word(const std::vector<std::uint8_t>& b, std::size_t j) {
        std::uint32_t v = 0;
        for (std::uint32_t k = 0; k < 4; ++k) v |= std::uint32_t(b[j * 4 + k]) << (8 * k);
        return v;
    }
    // x + y in the tile's number system: fp32 as a float add, int32 with wrap.
    static std::uint32_t plus(bool fp32, std::uint32_t x, std::uint32_t y) {
        if (!fp32) return x + y;
        float a = 0, b = 0;
        std::memcpy(&a, &x, 4);
        std::memcpy(&b, &y, 4);
        const float c = a + b;
        std::uint32_t r = 0;
        std::memcpy(&r, &c, 4);
        return r;
    }
    // The head vector tile: take its rows as they come, and write row r once A's (and B's) row r is in
    // (and, a merge, its whole partial). add: A + B; sum: A; merged: partial + A (+ B), in that order,
    // as L-B adds (merge_tile).
    void vector_tile(Cycle now, bool& moved) {
        const Tile& t = tiles_[head_];
        using VOp = StreamerCommand::Vector::Op;
        const VOp op = t.vector->op;
        const bool box = op == VOp::BoxH || op == VOp::BoxV;
        const bool binary = (op == VOp::Add && !t.vector->b_is_a) || (box && (t.vector->before || t.vector->after));
        const bool both = box && t.vector->before && t.vector->after;   // B before the centre, C after
        for (std::size_t side = 0; side < (both ? 3u : binary ? 2u : 1u); ++side) {
            Link<VectorRow>* in = vector_in_[side];
            if (!in) throw std::logic_error(where(now) + ": a vector tile, and no L1 vector buffer connected");
            while (in->can_pop(now) && in->peek(now).command == t.command) {
                VectorRow r = in->pop(now);
                // A vertical halo's one row comes as row 0 of its lane, whichever row of its tile it is.
                if (op == VOp::BoxV && side >= 1) r.row = 0;
                if (r.row >= t.rows || vrows_[side].count(r.row))
                    throw std::logic_error(where(now) + ": vector row " + std::to_string(r.row) + " of command " +
                                           std::to_string(t.command) + ", twice or past its tile");
                vrows_[side][r.row] = std::move(r.bytes);
                moved = true;
            }
        }
        Record& rec = records_[head_];
        const std::uint32_t row = static_cast<std::uint32_t>(rec.rows.size());
        if (op == VOp::BoxV) {   // row r needs the centre's rows r - 1, r and r + 1 (the line buffer), and the halo
            if (!vrows_[0].count(row) || (row + 1 < t.rows && !vrows_[0].count(row + 1)) ||
                (binary && !vrows_[1].count(0)) || (both && !vrows_[2].count(0)))
                return;
        } else if (!vrows_[0].count(row) || (binary && !vrows_[1].count(row)) || (both && !vrows_[2].count(row))) {
            return;
        }
        if (t.merge && !(stage_ == head_ && partial_in_ == t.l2_rows())) return;
        std::vector<std::uint8_t> bytes(std::size_t(config_.row_bytes) * t.span, 0);   // over its N L2 rows (#941)
        if (box) {
            box_row(t, row, bytes);
            write_vector_row(now, t, row, std::move(bytes), moved);
            // The line buffer keeps the rows the next output still needs.
            if (op == VOp::BoxV && row > 0) vrows_[0].erase(row - 1);
            if (op == VOp::BoxH) {
                vrows_[1].erase(row);
                vrows_[2].erase(row);
            }
            return;
        }
        const bool rowsum = t.vector->op == StreamerCommand::Vector::Op::Rowsum;
        for (std::uint32_t j = 0; j < t.cols; ++j) {
            // A rowsum's one word: its operand row summed left to right, from zero, each addition in the
            // result's number system (L-B's).
            std::uint32_t a = 0;
            if (rowsum)
                for (std::uint32_t e = 0, in = t.vector->in_cols ? t.vector->in_cols : t.cols; e < in; ++e)
                    a = plus(t.vector->fp32, a, word(vrows_[0][row], e));
            else
                a = word(vrows_[0][row], j);
            std::uint32_t v = t.merge ? plus(t.vector->fp32, partial_word(t, row, j), a) : a;
            if (binary) v = plus(t.vector->fp32, v, word(vrows_[1][row], j));
            else if (t.vector->b_is_a) v = plus(t.vector->fp32, v, a);   // + A again: A + A, or (partial + A) + A
            if (!t.merge) {   // an overwrite's epilogue, as the array's: bias[j], then ReLU (int32)
                std::int64_t e = static_cast<std::int32_t>(v);
                if (!t.epilogue.bias.empty()) e += t.epilogue.bias[j];
                std::int32_t out = static_cast<std::int32_t>(static_cast<std::uint32_t>(e));
                if (t.epilogue.relu) out = std::max<std::int32_t>(out, 0);
                if (!t.epilogue.bias.empty() || t.epilogue.relu) v = static_cast<std::uint32_t>(out);
            }
            for (std::uint32_t k = 0; k < 4; ++k) bytes[std::size_t(j) * 4 + k] = static_cast<std::uint8_t>(v >> (8 * k));
        }
        vrows_[1].erase(row);
        write_vector_row(now, t, row, std::move(bytes), moved);
        vrows_[0].erase(row);
    }
    // A box filter's pass, row r: (lo + centre) + hi per element, each addition in the tile's number
    // system, a missing neighbour zero (L-B's).
    void box_row(const Tile& t, std::uint32_t row, std::vector<std::uint8_t>& bytes) {
        using VOp = StreamerCommand::Vector::Op;
        const bool h = t.vector->op == VOp::BoxH, before = t.vector->before, after = t.vector->after;
        const auto& c = vrows_[0][row];
        // The halos' lanes: one halo on B, before or after; both, before on B and after on C.
        auto& lo_halo = vrows_[1];
        auto& hi_halo = before && after ? vrows_[2] : vrows_[1];
        for (std::uint32_t j = 0; j < t.cols; ++j) {
            std::uint32_t lo = 0, hi = 0;
            if (h) {
                lo = j > 0 ? word(c, j - 1) : before ? word(lo_halo[row], t.cols - 1) : 0;
                hi = j + 1 < t.cols ? word(c, j + 1) : after ? word(hi_halo[row], 0) : 0;
            } else {
                lo = row > 0 ? word(vrows_[0][row - 1], j) : before ? word(lo_halo[0], j) : 0;
                hi = row + 1 < t.rows ? word(vrows_[0][row + 1], j) : after ? word(hi_halo[0], j) : 0;
            }
            const std::uint32_t v = plus(t.vector->fp32, plus(t.vector->fp32, lo, word(c, j)), hi);
            for (std::uint32_t k = 0; k < 4; ++k) bytes[std::size_t(j) * 4 + k] = static_cast<std::uint8_t>(v >> (8 * k));
        }
    }
    // Word j of a merge's partial row `row`: over its N L2 rows (#941), row·N + 4j / row_bytes, at 4j % row_bytes.
    [[nodiscard]] std::uint32_t partial_word(const Tile& t, std::uint32_t row, std::uint32_t j) const {
        const std::uint32_t rb = config_.row_bytes, at = j * 4;
        const auto& part = *partial_[std::size_t(row) * t.span + at / rb];
        std::uint32_t v = 0;
        for (std::uint32_t k = 0; k < 4; ++k) v |= std::uint32_t(part[at % rb + k]) << (8 * k);
        return v;
    }
    // Its rows' writer (cause.hpp): the command whose result tile they are, so the slot's READY names it.
    [[nodiscard]] static EventRef by(const Tile& t) { return {EventRef::Unit::Combiner, 0, t.command}; }
    // A vector row: rows row·N .. row·N + N − 1 of its tile (#941), the first now, the rest a clock each (vector_part).
    void write_vector_row(Cycle now, const Tile& t, std::uint32_t row, std::vector<std::uint8_t> bytes, bool& moved) {
        const std::size_t rb = config_.row_bytes;
        for (std::uint32_t c = 0; c < t.span; ++c)
            vout_.push_back(L2RowWrite{0, t.slot, row * t.span + c, t.l2_rows(), t.tile,
                                       std::vector<std::uint8_t>(bytes.begin() + std::ptrdiff_t(c * rb),
                                                                 bytes.begin() + std::ptrdiff_t((c + 1) * rb)),
                                       t.merge, by(t)});
        vout_row_ = row;
        vector_part(now, moved);
    }
    // The vector row's next L2 row; its last one finishes the row.
    void vector_part(Cycle now, bool& moved) {
        const Tile& t = tiles_[head_];
        const std::uint32_t row = vout_row_;
        if (!writes_->can_push(now))
            throw L1Fault(where(now) + ": the L2 did not take row " + std::to_string(row) + " of " + t.tile.to_string() +
                          " (the result path cannot wait)");
        L2RowWrite w = std::move(vout_.front());
        vout_.pop_front();
        w.id = ++id_;
        writes_->push(now, std::move(w));
        moved = true;
        if (!vout_.empty()) return;
        Record& rec = records_[head_];
        if (row == 0) counters().accept();
        rec.rows.push_back(now);
        moved = true;
        if (rec.rows.size() == t.rows) {
            rec.result = now;
            counters().complete();
            const bool merged = t.merge;
            vrows_[0].clear();
            vrows_[1].clear();
            vrows_[2].clear();
            done_[head_] = true;
            const std::size_t at = head_;
            advance();
            if (merged) start_partial(at + 1);
        }
    }

    // An array tile's next row: phase p's oldest open tile's, when every column of the tile holds its element at the
    // head of its phase-p FIFO (and, a merge, its whole partial is in). Both phases ready: the older tile's first. A
    // tile behind a vector tile not yet written waits (the L2 program is in order). One row a clock goes to the L2.
    void array_row(Cycle now, bool& moved) {
        std::optional<std::uint32_t> pick;
        for (std::uint32_t p = 0; p < 2; ++p) {
            if (front_[p] == order_[p].size()) continue;
            const std::size_t n = order_[p][front_[p]];
            const Tile& t = tiles_[n];
            bool behind_vector = false;
            for (std::size_t m = head_; m < n && !behind_vector; ++m)
                behind_vector = (tiles_[m].vector || tiles_[m].pass) && !done_[m];
            if (behind_vector) continue;
            if (t.merge && !(stage_ == n && partial_in_ == t.l2_rows())) continue;
            const std::uint32_t row = static_cast<std::uint32_t>(records_[n].rows.size());
            bool whole = true;
            for (std::uint32_t j = 0; j < t.cols && whole; ++j) {
                const auto& f = fifos_[j][p];
                whole = !f.empty() && f.front().tile == n;
                if (whole && f.front().row != row)
                    throw std::logic_error(where(now) + ": column " + std::to_string(j) + "'s phase-" + std::to_string(p) +
                                           " FIFO holds row " + std::to_string(f.front().row) + " of command " +
                                           std::to_string(t.command) + " first, row " + std::to_string(row) + " expected");
            }
            if (whole && (!pick || n < order_[*pick][front_[*pick]])) pick = p;
        }
        if (!pick) return;
        // The row waits in the FIFOs while the crossing into the L2 is full: two tiles' rows can come one a clock,
        // faster than the L2's banks take them. A FIFO past its depth is still a fault. A result row wider than the
        // L2's row goes as its N consecutive rows in one clock (#941), so it waits for room for all N.
        const std::uint32_t p = *pick;
        const std::size_t n = order_[p][front_[p]];
        const Tile& t = tiles_[n];
        if (writes_->credits(now) < t.span) {
            ++write_waits_;
            return;
        }
        Record& rec = records_[n];
        const std::uint32_t row = static_cast<std::uint32_t>(rec.rows.size());
        const std::uint32_t rb = config_.row_bytes;
        std::vector<std::uint8_t> bytes(std::size_t(rb) * t.span, 0);   // the result row over its N L2 rows
        for (std::uint32_t j = 0; j < t.cols; ++j) {
            const Word w = fifos_[j][p].front();
            fifos_[j][p].pop_front();
            std::int64_t v = w.value;
            std::uint32_t u = 0;
            if (t.merge) {   // the partial plus the result, int32 with wrap
                u = partial_word(t, row, j) + static_cast<std::uint32_t>(v);
            } else {
                if (!t.epilogue.bias.empty()) v += t.epilogue.bias[j];
                std::int32_t out = static_cast<std::int32_t>(static_cast<std::uint32_t>(v));
                if (t.epilogue.relu) out = std::max<std::int32_t>(out, 0);
                u = static_cast<std::uint32_t>(out);
            }
            for (std::uint32_t b = 0; b < 4; ++b) bytes[std::size_t(j) * 4 + b] = static_cast<std::uint8_t>(u >> (8 * b));
        }
        for (std::uint32_t c = 0; c < t.span; ++c)
            writes_->push(now, L2RowWrite{++id_, t.slot, row * t.span + c, t.l2_rows(), t.tile,
                                          std::vector<std::uint8_t>(bytes.begin() + std::size_t(c) * rb,
                                                                    bytes.begin() + std::size_t(c + 1) * rb),
                                          t.merge, by(t)});
        if (observer_) observer_->on_row_written(now, t.command, row, p, t.slot, t.merge);
        rec.rows.push_back(now);
        moved = true;
        if (rec.rows.size() == t.rows) {
            rec.result = now;   // `result`: the tile's last row is written
            counters().complete();
            done_[n] = true;
            ++front_[p];
            ++written_[p];
            advance();
            if (t.merge) start_partial(n + 1);
        }
    }
    // A pass tile's next row (#962): when the east receiver's row `pass + row` holds its k elements, of this command,
    // in order, the Combiner writes them, at the operands' width and with ReLU, into the slot's row, one a clock. The
    // row waits in the receiver while the crossing into the L2 is full.
    void east_row(Cycle now, bool& moved) {
        const Tile& t = tiles_[head_];
        Record& rec = records_[head_];
        const std::uint32_t row = static_cast<std::uint32_t>(rec.rows.size());
        const std::uint32_t lane = *t.pass + row;
        if (lane >= east_.size())
            throw std::logic_error(where(now) + ": command " + std::to_string(t.command) + " passes row " +
                                   std::to_string(lane) + ", and no east receiver is connected for it");
        auto& in = east_[lane];
        for (std::size_t e = 0; e < in.size() && e < t.cols; ++e)
            if (in[e].command != t.command || in[e].k != e)
                throw L1Fault(where(now) + ": the east receiver's row " + std::to_string(lane) + " holds command " +
                              std::to_string(in[e].command) + "'s element " + std::to_string(in[e].k) + " where command " +
                              std::to_string(t.command) + "'s element " + std::to_string(e) + " belongs");
        if (in.size() < t.cols) return;
        if (writes_->credits(now) < 1) {
            ++write_waits_;
            return;
        }
        const std::uint32_t w = config_.element_bytes, bits = 8 * w;
        std::vector<std::uint8_t> bytes(config_.row_bytes, 0);
        for (std::uint32_t e = 0; e < t.cols; ++e) {
            std::uint32_t v = in.front().bits;
            in.pop_front();
            // ReLU on the operand's signed element: a negative one is zero.
            const bool negative = bits < 32 ? ((v >> (bits - 1)) & 1u) != 0 : (v >> 31) != 0;
            if (t.epilogue.relu && negative) v = 0;
            for (std::uint32_t b = 0; b < w; ++b) bytes[std::size_t(e) * w + b] = static_cast<std::uint8_t>(v >> (8 * b));
        }
        writes_->push(now, L2RowWrite{++id_, t.slot, row, t.l2_rows(), t.tile, std::move(bytes), false, by(t)});
        if (observer_) observer_->on_east_written(now, t.command, row, lane, t.slot);
        if (row == 0) counters().accept();
        rec.rows.push_back(now);
        moved = true;
        if (rec.rows.size() == t.rows) {
            rec.result = now;
            counters().complete();
            done_[head_] = true;
            advance();
        }
    }

    // The head past every tile written.
    void advance() {
        while (head_ < tiles_.size() && done_[head_]) ++head_;
    }

    // The next merge at or after `from`: its partial to stage, its rows asked for and in.
    void start_partial(std::size_t from = 0) {
        stage_ = from;
        while (stage_ < tiles_.size() && !tiles_[stage_].merge) ++stage_;
        asked_ = partial_in_ = 0;
        partial_by_ = {};
        vout_.clear();
        token_sent_ = false;
        partial_.assign(stage_ < tiles_.size() ? tiles_[stage_].l2_rows() : 0, std::nullopt);
    }

    [[nodiscard]] std::string where(Cycle now) const { return "cycle::Combiner " + name() + " at cycle " + std::to_string(now); }

    void clear() {
        fifos_.assign(config_.cols, {});
        east_.assign(east_in_.size(), {});
        fifo_max_.assign(config_.cols, 0);
        phase_max_.assign(config_.cols, {0, 0});
        place_.assign(config_.cols, {});
        for (std::uint32_t p = 0; p < 2; ++p) {
            order_[p].clear();
            front_[p] = written_[p] = 0;
            live_max_[p] = 0;
        }
        next_ = 0;
        parity_.reset();
        records_.assign(tiles_.size(), Record{});
        started_.assign(tiles_.size(), false);
        done_.assign(tiles_.size(), false);
        by_command_.clear();
        for (std::size_t i = 0; i < tiles_.size(); ++i) {
            records_[i].command = tiles_[i].command;
            by_command_[tiles_[i].command] = i;
        }
        head_ = 0;
        id_ = 0;
        dropped_ = 0;
        write_waits_ = 0;
        vrows_[0].clear();
        vrows_[1].clear();
        vrows_[2].clear();
        start_partial();
    }

    Config config_;
    std::vector<Tile> tiles_;
    std::map<std::uint32_t, std::size_t> by_command_;   // a command's result tile
    std::vector<std::array<std::deque<Word>, 2>> fifos_;   // per column, one FIFO a phase
    std::vector<Link<L1Element>*> east_in_;                // the east receiving buffer's links, one a row (#962)
    std::vector<std::deque<L1Element>> east_;              // its rows' elements, in order
    std::vector<std::size_t> fifo_max_;                     // per column, both phases' at once
    std::vector<std::array<std::size_t, 2>> phase_max_;
    std::vector<std::array<Place, 2>> place_;               // per column, where it is in each phase
    std::vector<std::size_t> order_[2];                     // each phase's tiles, in the order column 0 opened them
    std::size_t front_[2] = {0, 0};                         // each phase's oldest tile not yet written
    std::size_t written_[2] = {0, 0};
    std::size_t live_max_[2] = {0, 0};
    std::size_t next_ = 0;                                  // the next result tile a phase may open
    std::optional<std::uint32_t> parity_;                   // (clock + column + phase) mod 2, set by the first word
    std::vector<Record> records_;
    std::vector<bool> started_, done_;   // by tile: its first result in; its last row written
    std::size_t head_ = 0;
    std::uint64_t id_ = 0, dropped_ = 0, write_waits_ = 0;
    std::vector<Link<ArrayResult>*> north_;
    Link<L2RowWrite>* writes_ = nullptr;
    Link<L2RowRead>* merge_reads_ = nullptr;
    Link<L2RowData>* merge_data_ = nullptr;
    Link<VectorRow>* vector_in_[3] = {nullptr, nullptr, nullptr};   // the L1 vector buffer's lanes A, B, C
    std::map<std::uint32_t, std::vector<std::uint8_t>> vrows_[3];   // the head vector tile's rows, by row
    Link<SlotCredit>* merge_staged_ = nullptr;
    CombinerObserver* observer_ = nullptr;
    std::vector<std::uint16_t> occupancy_;   // on_fifos' frame, kept so a clock allocates nothing
    std::size_t stage_ = 0;            // the merge whose partial is staged (or being staged)
    bool token_sent_ = false;
    std::uint32_t asked_ = 0, partial_in_ = 0;
    EventRef partial_by_{};   // the staged partial's writer, from its rows
    std::deque<L2RowWrite> vout_;   // a vector row's L2 rows still to write, a clock each (#941)
    std::uint32_t vout_row_ = 0;    // their row
    std::vector<std::optional<std::vector<std::uint8_t>>> partial_;
};

// Whether a Streamer program can put more tiles of one phase in the receiving buffer than it holds (#891;
// docs/plans/result-path.md §3.3): empty when it cannot, else why. Checked from the commands alone, before anything
// runs, as a bound every schedule meets (the Streamer's rules give the least gaps; memory only widens them):
//   - command m ends at E_m = F_m + lead_m + K_m and the next fires at F_m + lead_m + I_m or later, I_m = max(K, h, w)
//     at least; so E_n - E_m >= S(m, n) = I_m + ... + I_(n-1) + K_n - K_m (the leads only add);
//   - result tile X (h x w) is in the receiver from its end until its last row is written: w + 2h - 3 clocks for the
//     row to be whole at its far column, and then the rows ahead of it, written one a clock, older first, which the
//     bound allows h / 2 clocks (rounded up). The sweep in test_cycle_combiner.cpp runs random sequences through the
//     receiver and finds every one that needs a fourth tile refused, with this term or none; a full h would refuse a
//     ragged edge with a short K (16 x 16, 16 x 4, 4 x 16, 4 x 4 at K = 4, then 16 x 16);
//   - the next kPhaseTiles tiles of its phase end an even gap after X and after each other, each at least the drain
//     rule's 2h - 1 of the one before: G_1 = even(max(2h_X - 1, S(X, Y_1))), G_k = G_(k-1) + even(max(2h_(Y_(k-1))
//     - 1, S(Y_(k-1), Y_k))), and at least even(S(X, Y_k)).
//   - a VECTOR result ahead of X holds X's rows until it is written (the receiver writes no array row behind an
//     unwritten vector tile): its rows load one a clock from its fire, D + 1 + m (the Streamer faults on a late one),
//     and it is written only after every result tile before it, then its rows one a clock. So it is written by
//     max(pos_V - K_V, the earlier tiles' stays) + rows_V + 2 in the same frame, and X stays until then and its own
//     rows after, 2h + h / 2 more (CodeRabbit's local reviews on #891 step 2);
//   - the write port is one for both phases, older tile first, so X is not written before every older tile is, and
//     then its own h rows: X stays until the latest older tile's write, plus h (CodeRabbit on #899).
// If the last of them can open while X is there, the program is refused. A wait for the L2 can still stretch X's
// stay (the L2's banks are the placement's to keep free: §3.4): receiver_drain_refusal, below, bounds the L2's own
// write rate (#1018), and the receiver's fault stays the guard for the rest.
inline std::string receiver_refusal(const StreamerProgram& cmds) {
    constexpr std::size_t kHeld = Combiner::kPhaseTiles;
    const std::size_t n = cmds.size();
    std::vector<std::int64_t> pos(n);   // E_m's lower bound, up to a constant: the intervals before it, plus K_m
    std::int64_t before = 0;
    for (std::size_t m = 0; m < n; ++m) {
        const StreamerCommand& c = cmds[m];
        pos[m] = before + std::int64_t(c.k);
        // A stream's interval is its one read (streamer.hpp, #962): the bound stays a lower one.
        before += c.stream ? 1 : std::int64_t(std::max({c.k, c.a.lanes, c.b.lanes}));
    }
    std::vector<std::size_t> tiles;   // the array's result tiles, in command order
    for (std::size_t m = 0; m < n; ++m)
        if (cmds[m].result && !cmds[m].vector && !cmds[m].pass && cmds[m].last) tiles.push_back(m);
    const auto even = [](std::int64_t g) { return g % 2 == 0 ? g : g + 1; };
    const auto rows = [&](std::size_t i) { return std::int64_t(cmds[tiles[i]].a.lanes); };
    const auto shape = [&](std::size_t i) {
        const StreamerCommand& c = cmds[tiles[i]];
        return std::to_string(c.a.lanes) + " x " + std::to_string(c.b.lanes) + ", K = " + std::to_string(c.k);
    };
    // Each array tile's stay, in command order: its own, or until the last vector result ahead of it is written, and
    // its rows after. A vector tile is written only once every result tile before it is (the receiver takes tiles in
    // order), and then its rows one a clock: so it is written by the later of its own rows' loads and the earlier
    // tiles' stays, plus its rows (CodeRabbit's second local review).
    constexpr std::int64_t kNone = std::numeric_limits<std::int64_t>::min();
    std::vector<std::int64_t> stays(tiles.size());
    std::int64_t vector_written = kNone, all_written = kNone;
    for (std::size_t m = 0, x = 0; m < n; ++m) {
        const StreamerCommand& c = cmds[m];
        if (!c.result) continue;
        if (c.vector || c.pass) {   // a pass's rows, from the east receiver, are written in order as a vector tile's
            const std::int64_t rv = c.a.lanes;
            std::int64_t done = pos[m] - std::int64_t(c.k) + rv + 2;
            if (all_written != kNone) done = std::max(done, all_written + rv);
            vector_written = std::max(vector_written, done);
            all_written = std::max(all_written, done);
            continue;
        }
        if (!c.last) continue;
        const std::int64_t hx = c.a.lanes;
        std::int64_t stay = std::int64_t(c.b.lanes) + 2 * hx - 3 + (hx + 1) / 2;
        if (vector_written != kNone) stay = std::max(stay, vector_written - pos[m] + 2 * hx + (hx + 1) / 2);
        // One write port for both phases, older first: X's rows can wait behind every older tile's rows still unwritten,
        // so X is written by the last of them plus its own h (CodeRabbit on #899: an 8 x 8 and a 5 x 1 tile ahead hold
        // a run of 1 x 1 tiles).
        if (all_written != kNone) stay = std::max(stay, all_written - pos[m] + hx);
        stays[x++] = stay;
        all_written = std::max(all_written, pos[m] + stay);
    }
    for (std::size_t x = 0; x < tiles.size(); ++x) {
        const std::int64_t stay = stays[x];
        // The later tiles of X's phase, chosen in order, each within X's stay: a depth-first search, bounded by the
        // stay (every tile ends at least a clock after the one before).
        std::vector<std::size_t> chosen{x};
        std::vector<std::int64_t> at{0};
        const std::function<std::string(std::size_t)> grow = [&](std::size_t from) -> std::string {
            if (chosen.size() == kHeld + 1) {
                std::string names, shapes;
                for (std::size_t i = 0; i < chosen.size(); ++i) {
                    names += (i ? i + 1 == chosen.size() ? " and " : ", " : "") + std::to_string(tiles[chosen[i]]);
                    shapes += (i ? "; " : "") + shape(chosen[i]);
                }
                return "commands " + names + " (result tiles " + shapes + ") can be in the receiving buffer in one phase at "
                       "once, the last ending " + std::to_string(at.back()) + " clocks after the first, within its " +
                       std::to_string(stay) + " clocks there: the receiver holds " + std::to_string(kHeld) +
                       " tiles a phase (docs/plans/result-path.md §3.3)";
            }
            for (std::size_t y = from; y < tiles.size() && pos[tiles[y]] - pos[tiles[x]] <= stay; ++y) {
                const std::size_t prev = chosen.back();
                const std::int64_t g = std::max(at.back() + even(std::max(2 * rows(prev) - 1, pos[tiles[y]] - pos[tiles[prev]])),
                                                even(pos[tiles[y]] - pos[tiles[x]]));
                if (g > stay) continue;
                chosen.push_back(y);
                at.push_back(g);
                if (std::string why = grow(y + 1); !why.empty()) return why;
                chosen.pop_back();
                at.pop_back();
            }
            return {};
        };
        if (std::string why = grow(x + 1); !why.empty()) return why;
    }
    return {};
}

// What the drain of the result path is, for receiver_drain_refusal (#1018): the Combiner's north FIFOs, the L2's row,
// the crossing into the L2, and how fast the L2 takes rows out of it and serves a merge's partial.
struct ResultDrain {
    std::uint32_t fifo_depth = 0;          // results each of a column's two phase FIFOs holds (the array's C)
    std::uint32_t row_bytes = 0;           // the L2's row: a w-wide int32 result row is its N = 4w / row_bytes rows
    std::size_t crossing = 0;              // the Combiner -> L2 crossing's L2 rows (NodeConfig::result_link)
    std::uint32_t banks = 0, write_ports = 0;   // the L2's: a row is in bank (slot x rows_per_slot + row) mod banks
    std::uint32_t rows_per_slot = 0;
    double l2_per_kpu = 0;                 // L2 clocks a KPU clock: l2_ghz / kpu_ghz
    bool bank_skew = false;                // L2::Config::bank_skew: slot s's rows start at bank s mod banks
    std::uint32_t read_ports = 2;          // the L2's, a bank: a merge's partial is read back at most this fast
    std::uint32_t sync = 2, credit_sync = 2;   // the crossing's synchronizers (Simulator::crossing's)
    std::uint32_t group = 0;                   // L2::Config::group: banks a group, 0 none (l2.hpp's BANK GROUPS)
    std::vector<std::uint32_t> slot_groups{};  // L2::Config::slot_groups: each slot's group, with `group`
};

// Whether a Streamer program's results can come faster than the L2 takes them, so that a north FIFO passes its depth
// (#1018; #953): empty when they cannot, else why. Results never wait, so a FIFO past its depth is an L1Fault mid-run;
// this finds it before anything runs. It replays the Streamer's firing and column 0's FIFOs (its words wait longest
// for their row to be whole), clock by clock, at the fastest the machine allows:
//   - a command fires once the last one's interval has passed (`timing`, when given: Streamer::timing, the machine's
//     own, with its init lead, read spans and init spacing; else max(K, h, w), a stream's 1, a pass's K), once its
//     operands can be in the L2 (`ready`, when given: run_distributed.hpp's operand_ready, rounded up to the next L2
//     edge + sync, where their tile-ready token can reach the Streamer), and, a merge, once its partial can be staged:
//     the Combiner stages one partial at a time, in the commands' order, after the merge before it is written and the
//     slot's last result is, reading the partial's rows back at the L2's read ports. A reduction-ending command waits
//     while the drain rule forbids its end (an even gap of 2..2h - 2 after a reduction still draining), and its phase is
//     its end's parity, as the Streamer writes it;
//   - result tile m's row i reaches column 0 at E_m + 2i (E_m: its fire + Streamer::timing's `first`, lead + K + D + 4;
//     its fire + K when no timing is given), and is whole at the far column at E_m + 2i + w - 1;
//   - the Combiner writes one whole row a clock, the oldest tile's first, and only while the crossing has room for its
//     N L2 rows. A vector or pass tile's rows go one L2 row a clock from its fire + `first` (a vector's lead + D + 2, a
//     pass's 2; 2 when no timing is given), and hold every array tile behind them (the receiver writes in order);
//   - the crossing is link.hpp's, its synchronizers included, and the L2 takes its rows in order at each edge of its own
//     while the head row's bank has a write port left (l2.hpp's try_write). Where the L2's edges fall among the
//     array's clocks is the run's, not the commands': every alignment is replayed.
// Each alignment is replayed twice: at the fastest, and with every reduction in the phase of the one before it, at the
// earliest clock the drain rule then allows (the fastest schedule is not the worst; `same`, below). A FIFO that holds
// more than its depth is refused. Other writers of the L2's banks (the BlockMovers' moves), the
// L3's and DRAM's delays only slow the machine down, so a program can still fault mid-run; that fault stays the guard.
// Refusing a program that runs is allowed, as for receiver_refusal: the replay is the fastest the rules allow.
inline std::string receiver_drain_refusal(const StreamerProgram& cmds, const ResultDrain& d,
                                          const std::vector<std::int64_t>& ready = {},
                                          const std::vector<Streamer::Timing>& timing = {}) {
    if (d.fifo_depth == 0 || d.row_bytes == 0 || d.crossing == 0 || d.banks == 0 || d.write_ports == 0 ||
        d.rows_per_slot == 0 || d.read_ports == 0 || !(d.l2_per_kpu > 0))
        return {};   // no drain stated: nothing to bound
    const std::size_t n = cmds.size();
    const auto reduction_end = [&](const StreamerCommand& c) { return c.last && !c.vector && !c.stream && !c.pass; };
    const auto array_tile = [&](const StreamerCommand& c) { return c.result && reduction_end(c); };
    const auto span_of = [&](const StreamerCommand& c) {
        return c.pass ? 1u : L2Action::lane_rows_of(c.vector ? c.k : c.b.lanes, 4, d.row_bytes);
    };
    bool any = false;
    for (const StreamerCommand& c : cmds) {
        if (!c.result) continue;
        if (!c.vector && !c.pass && !reduction_end(c)) continue;
        if (array_tile(c) && span_of(c) > d.crossing) return {};   // the Combiner refuses it when it is built
        any = true;
    }
    if (!any) return {};
    if (!timing.empty() && timing.size() != n)
        throw std::invalid_argument("cycle::receiver_drain_refusal: " + std::to_string(timing.size()) + " timings for " +
                                    std::to_string(n) + " commands");
    // A command's clocks from its fire: the interval before the next, and its end.
    const auto interval_of = [&](std::size_t i) {
        const StreamerCommand& c = cmds[i];
        if (!timing.empty()) return timing[i].interval;
        return c.stream ? 1 : c.pass ? std::int64_t(c.k) : std::int64_t(std::max({c.k, c.a.lanes, c.b.lanes}));
    };
    const auto end_of = [&](std::size_t i) { return timing.empty() ? std::int64_t(cmds[i].k) : timing[i].end; };
    // Its first result row's clock at the Combiner, from its fire (no timing: an array tile's at its end, K; a vector
    // or pass tile's at 2).
    const auto first_of = [&](std::size_t i) {
        if (!timing.empty()) return timing[i].first;
        return array_tile(cmds[i]) ? std::int64_t(cmds[i].k) : std::int64_t(2);
    };
    // Array clocks an L2 clock, rounded up when the ratio is not whole: the replay's L2 then has no more edges than the
    // machine's, so its drain is never the faster (CodeRabbit on #1020).
    const std::int64_t P = std::max<std::int64_t>(1, std::int64_t(std::ceil(1.0 / d.l2_per_kpu - 1e-9)));
    const bool whole = std::abs(1.0 / d.l2_per_kpu - double(P)) < 1e-9;
    // A result tile's rows are in its slot's banks: all of them, or (bank groups) its group's.
    const std::uint32_t per_l2_clock = (d.group ? d.group : d.banks) * d.write_ports;
    const double per_clock = double(per_l2_clock) * d.l2_per_kpu;
    const double reads_per_clock = double(d.banks) * d.read_ports * d.l2_per_kpu;
    const auto rate = [](double r) {   // rows a clock, to two places
        const long hundredths = std::lround(r * 100);
        std::string s = std::to_string(hundredths / 100);
        if (hundredths % 100) s += (hundredths % 100 < 10 ? ".0" : ".") + std::to_string(hundredths % 100);
        return s;
    };
    const auto bank = [&](std::uint32_t slot, std::uint32_t row) {
        return l2_bank_of(slot, row, d.rows_per_slot, d.banks, d.bank_skew, d.group, d.slot_groups);
    };
    constexpr std::int64_t kNever = std::numeric_limits<std::int64_t>::max();
    struct Tile {
        std::size_t command;
        std::uint32_t slot;
        bool array;                 // an array tile, from the north FIFOs; else a vector or pass tile's rows
        bool merge;
        std::int64_t end;           // an array tile's E; a vector tile's first row's clock
        std::uint32_t rows, cols, span, phase;
        std::uint32_t written = 0;  // rows (an array tile) or L2 rows (a vector tile) written
        [[nodiscard]] std::uint32_t total() const { return array ? rows : rows * span; }
    };
    // `same`: every reduction ends in the phase of the one before it, at the earliest clock the drain rule allows (an
    // even gap, so 2h or more while that one drains). The fastest schedule is not the worst: a tile whose fastest end
    // falls in the drain rule's window slips a clock into the other phase's FIFO, while a fill or an L3 read a little
    // later ends it past the window in the same phase, behind the tile before it (the BlockMover's second tile buffer
    // showed it: 64 x 128 x 128 with K's tile 64 on kpu_dmm_1x1). So the replay runs both ways.
    const auto replay = [&](std::int64_t offset, bool same) -> std::string {
        const std::int64_t origin = -offset;   // an L2 edge
        std::vector<Tile> ts;
        ts.reserve(n);
        std::size_t next = 0;                      // the next command to fire
        std::int64_t free_at = 0;                  // the clock the last command's interval has passed
        struct Draining {
            std::int64_t end, rows;
        };
        std::vector<Draining> draining;
        std::map<std::uint32_t, std::int64_t> slot_written;   // each slot's last result tile: the clock it was written
        std::map<std::uint32_t, std::size_t> slot_open;       // result tiles into the slot not yet written
        std::int64_t merge_done = 0;               // the last merge tile's write (the staging of the next starts then)
        std::size_t merges_open = 0;               // merge tiles fired and not yet written
        std::int64_t staged = kNever;              // the clock the next merge's partial can be staged
        std::array<std::int64_t, 2> held{0, 0};    // column 0's words, each phase
        std::optional<std::int64_t> last_end;      // the last reduction's end (`same`: each after it in its phase)
        std::size_t done = 0, arriving = 0;
        std::deque<std::pair<std::int64_t, std::uint32_t>> pushed;   // the crossing's rows: the clock pushed, the bank
        std::deque<std::int64_t> returning;                           // the clocks the taken rows' credits are back
        std::vector<std::uint32_t> writes(d.banks);
        // A command its operands gate fires as their tile-ready token arrives: the L2 pushes it at one of its edges,
        // and the Streamer sees it at the sync-th of its own edges after, so at an L2 edge + sync. `ready` bounds the
        // operands' last L2 write, no later than that token: the first such clock at or after it bounds the fire too.
        // Only when the L2's clock divides the array's, so that its edges fall on the array's clocks.
        const auto token_at = [&](std::int64_t r) {
            if (!whole) return r;
            const std::int64_t u = r - origin - std::int64_t(d.sync);   // origin + kP + sync >= r: k >= u / P
            const std::int64_t k = u >= 0 ? (u + P - 1) / P : -((-u) / P);
            return origin + k * P + std::int64_t(d.sync);
        };
        const auto credits = [&](std::int64_t t) {
            while (!returning.empty() && returning.front() <= t) returning.pop_front();
            return std::int64_t(d.crossing) - std::int64_t(pushed.size()) - std::int64_t(returning.size());
        };
        std::uint64_t guard = 0;
        for (std::int64_t now = 0; next < n || done < ts.size(); ++now) {
            if (++guard > (std::uint64_t(1) << 32)) return {};   // a bound that does not end bounds nothing
            // The L2's edge: it takes the rows it sees.
            if ((now - origin) % P == 0) {
                std::fill(writes.begin(), writes.end(), 0u);
                while (!pushed.empty()) {
                    const std::int64_t t = pushed.front().first - origin;   // seen at the sync-th edge strictly after t
                    if (now - origin < (t / P + std::int64_t(d.sync)) * P) break;
                    if (writes[pushed.front().second] == d.write_ports) break;   // its bank's port is taken: the clock's done
                    ++writes[pushed.front().second];
                    pushed.pop_front();
                    returning.push_back(now + std::int64_t(d.credit_sync));
                }
            }
            // The Streamer fires its next command, if it can.
            if (next < n) {
                const StreamerCommand& c = cmds[next];
                // A pass waits for its lanes' vectors, held, not for a slot's token.
                bool can = now >= free_at && (next >= ready.size() || now >= (c.pass ? ready[next] : token_at(ready[next])));
                if (can && c.result && c.result->merge) {
                    // Its partial: staged once the merge before it is written and the slot's last result is, then read.
                    if (staged == kNever && merges_open == 0 && slot_open[c.result->slot] == 0) {
                        const std::int64_t from = std::max(merge_done, slot_written[c.result->slot]);
                        const double l2_rows = double(c.a.lanes) * span_of(c);
                        staged = from + std::int64_t(std::ceil(l2_rows / reads_per_clock));
                    }
                    can = staged != kNever && now >= staged;
                }
                const std::int64_t e = now + end_of(next);
                if (can && reduction_end(c)) {
                    for (const Draining& r : draining) {
                        const std::int64_t g = e - r.end;
                        if (g >= 2 && g <= 2 * r.rows - 2 && g % 2 == 0) can = false;
                    }
                    if (same && last_end && (e - *last_end) % 2 != 0) can = false;
                }
                if (can) {
                    if (reduction_end(c)) {
                        last_end = e;
                        std::erase_if(draining, [&](const Draining& r) { return e - r.end > 2 * r.rows - 2; });
                        draining.push_back(Draining{e, std::int64_t(c.a.lanes)});
                    }
                    if (c.result && (c.vector || c.pass || reduction_end(c))) {
                        const bool arr = array_tile(c);
                        ts.push_back(Tile{next, c.result->slot, arr, c.result->merge, now + first_of(next),
                                          c.a.lanes, arr ? c.b.lanes : 0, span_of(c), arr ? std::uint32_t(e & 1) : 0});
                        ++slot_open[c.result->slot];
                        if (c.result->merge) {
                            ++merges_open;
                            staged = kNever;
                        }
                    }
                    free_at = now + interval_of(next);
                    ++next;
                }
            }
            // Column 0's words come in.
            while (arriving < ts.size() && (!ts[arriving].array || now >= ts[arriving].end + 2 * std::int64_t(ts[arriving].rows)))
                ++arriving;
            for (std::size_t i = arriving; i < ts.size(); ++i) {
                const Tile& t = ts[i];
                if (!t.array || now < t.end) continue;
                const std::int64_t g = now - t.end;
                if (g % 2 != 0 || g / 2 >= t.rows) continue;
                if (++held[t.phase] > d.fifo_depth) {
                    const StreamerCommand& c = cmds[t.command];
                    return "command " + std::to_string(t.command) + "'s result tile (" + std::to_string(c.a.lanes) + " x " +
                           std::to_string(c.b.lanes) + ", K = " + std::to_string(c.k) + ") can put " +
                           std::to_string(held[t.phase]) + " results in column 0's phase-" + std::to_string(t.phase) +
                           " north FIFO, which holds " + std::to_string(d.fifo_depth) + ": its rows come faster than the "
                           "L2 takes them: a result row is " + std::to_string(t.span) + " L2 rows, and the L2 takes " +
                           std::to_string(per_l2_clock) + " rows an L2 clock, " + rate(per_clock) +
                           " a clock of the array's, so the rows of the tiles before it are still held (#1018)" +
                           (same ? "; with each tile in the phase of the one before it, as a later fire can put it" : "");
                }
            }
            // The Combiner writes a row: the oldest tile's that can go.
            const auto finished = [&](Tile& t) {
                slot_written[t.slot] = now;
                --slot_open[t.slot];
                if (t.merge) {
                    merge_done = now;
                    --merges_open;
                }
            };
            while (done < ts.size() && ts[done].written == ts[done].total()) ++done;
            if (done < ts.size()) {
                if (!ts[done].array) {   // a vector or pass tile: one L2 row a clock, in order
                    Tile& v = ts[done];
                    if (now >= v.end + std::int64_t(v.written / v.span) && credits(now) >= 1) {
                        pushed.emplace_back(now, bank(v.slot, v.written));
                        if (++v.written == v.total()) finished(v);
                    }
                } else {
                    // Each phase's oldest open array tile, ahead of the next vector tile.
                    std::optional<std::size_t> pick;
                    for (std::uint32_t p = 0; p < 2; ++p) {
                        for (std::size_t i = done; i < ts.size(); ++i) {
                            const Tile& t = ts[i];
                            if (!t.array) break;   // behind an unwritten vector tile
                            if (t.phase != p || t.written == t.rows) continue;
                            if (now >= t.end + 2 * std::int64_t(t.written) + std::int64_t(t.cols) - 1 && (!pick || i < *pick))
                                pick = i;
                            break;
                        }
                    }
                    if (pick && credits(now) >= std::int64_t(ts[*pick].span)) {
                        Tile& t = ts[*pick];
                        for (std::uint32_t r = 0; r < t.span; ++r) pushed.emplace_back(now, bank(t.slot, t.written * t.span + r));
                        --held[t.phase];
                        if (++t.written == t.rows) finished(t);
                    }
                }
            }
        }
        return {};
    };
    for (const bool same : {false, true})
        for (std::int64_t offset = 0; offset < P; ++offset)
            if (std::string why = replay(offset, same); !why.empty()) return why;
    return {};
}

// The slots' credits, every cycle: each slot's is held by the BlockMover or the Streamer, never
// both, and by neither while the L2's slot is live.
inline void check_l2_slot_credits(const BlockMover& bm, const Streamer& st, const L2& l2) {
    check_l2_slot_credits(bm, l2);
    for (std::uint32_t s = 0; s < l2.config().slots; ++s) {
        if (!st.holds_credit(s)) continue;
        if (bm.holds(s) || l2.live(s))
            throw std::logic_error("check_l2_slot_credits: " + st.name() + " holds slot " + std::to_string(s) +
                                   "'s credit while " +
                                   (bm.holds(s) ? bm.name() + " holds it too"
                                                : l2.name() + "'s slot is " +
                                                      sw::kpu::timing::SlotPool::name(l2.state(s))));
    }
}

// The same over an L2's BlockMover ports (#618): each of them as above, and no slot's credit with two.
inline void check_l2_slot_credits(const std::vector<BlockMover*>& bms, const Streamer& st, const L2& l2) {
    check_l2_slot_credits(bms, l2);
    for (const BlockMover* bm : bms) check_l2_slot_credits(*bm, st, l2);
}

}  // namespace sw::kpu::cycle
