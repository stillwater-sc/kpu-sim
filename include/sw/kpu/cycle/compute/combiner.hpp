#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/combiner.hpp
// The north result FIFOs and the Combiner on the cycle core (#545; docs/plans/cycle-based-kpu-
// prototype.md §5.1, step 2d; the RTL's result path, embodied-ai-soc-generator b57c881,
// tiles/systolic/controller/result_path.py): the array's results into the result's L2 slot.
//
// THE NORTH FIFOs, one per column, take the result each column of the array drives out of its north
// edge. A ROW LEAVES when every column of its tile has its element: the FIFOs turn the array's
// columns back into rows. Two tiles' results interleave in a column when the second reduction ends
// an odd gap after the first (the Streamer's drain rule, #890), so a FIFO keeps its results by tile,
// and a later tile's row may leave before an earlier tile's last; the FIFO's depth counts them all. A padded result (a column past the tile's, pe_array.hpp) is dropped. The
// fabric has no flow control, so results never wait: a FIFO past its depth is an L1Fault, and so
// is a result for a command that produces no result tile (the RTL's RESULT_WITHOUT_COMMAND).
//
// THE COMBINER writes each row as it leaves into the result tile's L2 slot (a Result, l2_program.hpp),
// applying the tile's epilogue: bias[j] added to column j, then ReLU. A row is the tile's w int32
// results, little-endian, in the L2's row. The tile's first row ACQUIREs the slot in the L2 and its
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
#include <sw/kpu/cycle/compute/block_mover.hpp>
#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/pe_array.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/link.hpp>

#include <algorithm>
#include <cstring>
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
        std::uint32_t fifo_depth = 4;   // results a FIFO holds
        std::uint32_t row_bytes = 16;   // the L2's row: at least 4 bytes a column of a tile
        // The PE array's MAC is fp32 (fused): its result words pass through as they are. A merge into an L2
        // partial, and the int32 epilogue, are refused on its results: L-B fuses each product of a reduction
        // into C, and a merge would add a separately rounded sum (docs/plans/lu-at-lca.md, Q5).
        bool fp32 = false;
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
                if (std::uint64_t(std::max(c.k, c.vector->in_cols)) * 4 > cfg.row_bytes)
                    throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                                "'s vector rows are " + std::to_string(c.k) + " words, past a " +
                                                std::to_string(cfg.row_bytes) + "-byte row");
                tiles_.push_back({static_cast<std::uint32_t>(i), c.result->slot, c.result->tile, c.a.lanes, c.k,
                                  c.result->epilogue, c.result->merge, c.vector});
                continue;
            }
            if (cfg.fp32 && (c.result->merge || !c.result->epilogue.bias.empty() || c.result->epilogue.relu))
                throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                            (c.result->merge ? " merges into an L2 partial" : " has an int32 epilogue") +
                                            ", and the PE array's MAC is fp32: a reduction stays in the array's chain, "
                                            "each product fused into its accumulator, as L-B computes it");
            if (c.b.lanes > cfg.cols || std::uint64_t(c.b.lanes) * 4 > cfg.row_bytes)
                throw std::invalid_argument("cycle::Combiner " + this->name() + ": command " + std::to_string(i) +
                                            "'s result tile is " + std::to_string(c.b.lanes) + " columns, for " +
                                            std::to_string(cfg.cols) + " FIFOs and a " +
                                            std::to_string(cfg.row_bytes) + "-byte row");
            tiles_.push_back({static_cast<std::uint32_t>(i), c.result->slot, c.result->tile, c.a.lanes, c.b.lanes,
                              c.result->epilogue, c.result->merge, std::nullopt});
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
    // north: one link per column, from the array; writes: the result rows into the L2.
    void connect(std::vector<Link<ArrayResult>*> north, Link<L2RowWrite>& writes) {
        if (north.size() != config_.cols)
            throw std::invalid_argument("cycle::Combiner " + name() + ": " + std::to_string(north.size()) +
                                        " north links for " + std::to_string(config_.cols) + " columns");
        north_ = std::move(north);
        writes_ = &writes;
    }

    void evaluate(Cycle now) override {
        if (!writes_) throw std::logic_error(where(now) + ": not connected");
        bool moved = false;
        // Each column's result into its FIFO; a padded one is dropped.
        for (std::uint32_t j = 0; j < config_.cols; ++j)
            while (north_[j]->can_pop(now)) {
                const ArrayResult r = north_[j]->pop(now);
                moved = true;
                if (r.padded) {
                    ++dropped_;
                    continue;
                }
                const auto it = by_command_.find(r.command);
                if (it == by_command_.end() || done_[it->second])
                    throw L1Fault(where(now) + ": a result from PE(" + std::to_string(r.row) + "," +
                                  std::to_string(j) + ") for command " + std::to_string(r.command) +
                                  ", which produces no result tile still to write");
                const Tile& t = tiles_[it->second];
                if (j >= t.cols || r.row >= t.rows)
                    throw std::logic_error(where(now) + ": a result from PE(" + std::to_string(r.row) + "," +
                                           std::to_string(j) + ") for command " + std::to_string(r.command) +
                                           ", past its " + std::to_string(t.rows) + " x " + std::to_string(t.cols) +
                                           " tile");
                if (!started_[it->second]) {
                    started_[it->second] = true;
                    counters().accept();
                }
                fifos_[j].push_back(r);
                fifo_max_[j] = std::max(fifo_max_[j], fifos_[j].size());
                if (fifos_[j].size() > config_.fifo_depth)
                    throw L1Fault(where(now) + ": column " + std::to_string(j) + "'s north FIFO overflows its " +
                                  std::to_string(config_.fifo_depth) + " results");
            }
        // The next merge's partial, staged: its rows read and taken as they come back, then its token.
        if (stage_ < tiles_.size()) {
            const Tile& t = tiles_[stage_];
            if (!merge_reads_ || !merge_data_ || !merge_staged_)
                throw std::logic_error(where(now) + ": " + t.tile.to_string() + " merges into slot " +
                                       std::to_string(t.slot) + ", and the Combiner's merge links are not connected");
            while (asked_ < t.rows && merge_reads_->can_push(now)) {
                L2RowRead q{++id_, t.slot, asked_, t.tile, asked_ == 0, asked_ + 1 == t.rows, std::nullopt, true};
                merge_reads_->push(now, q);
                ++asked_;
                moved = true;
            }
            while (merge_data_->can_pop(now)) {
                L2RowData d = merge_data_->pop(now);
                if (d.slot != t.slot || d.row >= t.rows || partial_[d.row])   // the staged merge's
                    throw std::logic_error(where(now) + ": a partial's row " + std::to_string(d.row) + " of slot " +
                                           std::to_string(d.slot) + ", not one " + t.tile.to_string() + " awaits");
                partial_[d.row] = std::move(d.bytes);
                ++partial_in_;
                moved = true;
            }
            if (partial_in_ == t.rows && !token_sent_ && merge_staged_->can_push(now)) {
                merge_staged_->push(now, SlotCredit{++id_, t.slot});
                token_sent_ = true;
                moved = true;
            }
        }
        // A vector tile at the head: its rows from the vector buffer, element by element.
        if (head_ < tiles_.size() && tiles_[head_].vector) {
            vector_tile(now, moved);
        } else if (head_ < tiles_.size()) {
            array_row(now, moved);
        }
        bool held = false;
        for (const auto& f : fifos_) held = held || !f.empty();
        if (moved || held) counters().busy();
    }

    [[nodiscard]] bool idle() const override {
        for (const auto& f : fifos_)
            if (!f.empty()) return false;
        // No partial's read still out, and no staged partial's token still to send.
        const bool unsent = stage_ < tiles_.size() && partial_in_ == tiles_[stage_].rows && !token_sent_;
        return asked_ == partial_in_ && !unsent;
    }

    void check(Cycle now) const override {
        for (std::uint32_t j = 0; j < config_.cols; ++j)
            if (fifos_[j].size() > config_.fifo_depth)
                throw std::logic_error(where(now) + ": column " + std::to_string(j) + "'s FIFO holds " +
                                       std::to_string(fifos_[j].size()) + " results");
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        std::string d = head_ < tiles_.size()
                            ? "result tile " + std::to_string(head_) + " of " + std::to_string(tiles_.size()) + " (" +
                                  tiles_[head_].tile.to_string() + " in slot " + std::to_string(tiles_[head_].slot) +
                                  ": " + std::to_string(records_[head_].rows.size()) + " of " +
                                  std::to_string(tiles_[head_].rows) + " rows written)"
                            : "all " + std::to_string(tiles_.size()) + " result tiles written";
        d += "; FIFOs:";
        for (const auto& f : fifos_) d += " " + std::to_string(f.size());
        return d;
    }

    [[nodiscard]] const Config& config() const { return config_; }
    [[nodiscard]] const std::vector<Record>& records() const { return records_; }
    [[nodiscard]] std::uint64_t dropped() const { return dropped_; }
    // Clocks an array tile's whole row waited in the FIFOs for room in the crossing into the L2.
    [[nodiscard]] std::uint64_t write_waits() const { return write_waits_; }
    // Column j's FIFO: the results it holds now, and the most it held.
    [[nodiscard]] std::size_t fifo(std::uint32_t j) const { return fifos_.at(j).size(); }
    [[nodiscard]] std::size_t fifo_max(std::uint32_t j) const { return fifo_max_.at(j); }

private:
    struct Tile {
        std::uint32_t command, slot;
        TileID tile;
        std::uint32_t rows, cols;
        StreamerCommand::Epilogue epilogue;
        bool merge = false;   // into the partial the slot holds
        std::optional<StreamerCommand::Vector> vector;   // a vector command's: rows from the vector buffer
    };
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
        if (t.merge && !(stage_ == head_ && partial_in_ == t.rows)) return;
        std::vector<std::uint8_t> bytes(config_.row_bytes, 0);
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
            std::uint32_t v = t.merge ? plus(t.vector->fp32, word(*partial_[row], j), a) : a;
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
    void write_vector_row(Cycle now, const Tile& t, std::uint32_t row, std::vector<std::uint8_t> bytes, bool& moved) {
        Record& rec = records_[head_];
        if (!writes_->can_push(now))
            throw L1Fault(where(now) + ": the L2 did not take row " + std::to_string(row) + " of " + t.tile.to_string() +
                          " (the result path cannot wait)");
        writes_->push(now, L2RowWrite{++id_, t.slot, row, t.rows, t.tile, std::move(bytes), t.merge});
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

    // An array tile's next row, when every column of the tile has its element (and, a merge, its whole partial is
    // in): the oldest tile's that has one, among the head and the array tiles behind it up to the next vector tile.
    // Two tiles' results interleave in a column (streamer.hpp's drain rule, #890), so a column's FIFO keeps them
    // by tile, each tile's in row order, and a later tile's row may be written before an earlier tile's last.
    // One row a clock goes to the L2.
    void array_row(Cycle now, bool& moved) {
        for (std::size_t n = head_; n < tiles_.size() && !tiles_[n].vector; ++n) {
            if (done_[n]) continue;
            const Tile& t = tiles_[n];
            Record& rec = records_[n];
            const std::uint32_t row = static_cast<std::uint32_t>(rec.rows.size());
            if (t.merge && !(stage_ == n && partial_in_ == t.rows)) continue;
            // Each column's first result of this tile's.
            std::vector<std::deque<ArrayResult>::iterator> at(t.cols);
            bool whole = true;
            for (std::uint32_t j = 0; j < t.cols && whole; ++j) {
                at[j] = std::find_if(fifos_[j].begin(), fifos_[j].end(),
                                     [&](const ArrayResult& r) { return r.command == t.command; });
                whole = at[j] != fifos_[j].end();
            }
            if (!whole) continue;
            // The row waits in the FIFOs while the crossing into the L2 is full: two tiles' rows can come one a
            // clock, faster than the L2's banks take them. A FIFO past its depth is still a fault.
            if (!writes_->can_push(now)) {
                ++write_waits_;
                return;
            }
            std::vector<std::uint8_t> bytes(config_.row_bytes, 0);
            for (std::uint32_t j = 0; j < t.cols; ++j) {
                const ArrayResult r = *at[j];
                if (r.row != row)
                    throw std::logic_error(where(now) + ": column " + std::to_string(j) + "'s FIFO holds PE(" +
                                           std::to_string(r.row) + ")'s result for command " + std::to_string(r.command) +
                                           " first, row " + std::to_string(row) + " expected");
                fifos_[j].erase(at[j]);
                std::int64_t v = r.value;
                std::uint32_t u = 0;
                if (t.merge) {   // the partial plus the result, int32 with wrap
                    std::uint32_t p = 0;
                    for (std::uint32_t b = 0; b < 4; ++b) p |= std::uint32_t((*partial_[row])[std::size_t(j) * 4 + b]) << (8 * b);
                    u = p + static_cast<std::uint32_t>(v);
                } else {
                    if (!t.epilogue.bias.empty()) v += t.epilogue.bias[j];
                    std::int32_t out = static_cast<std::int32_t>(static_cast<std::uint32_t>(v));
                    if (t.epilogue.relu) out = std::max<std::int32_t>(out, 0);
                    u = static_cast<std::uint32_t>(out);
                }
                for (std::uint32_t b = 0; b < 4; ++b) bytes[std::size_t(j) * 4 + b] = static_cast<std::uint8_t>(u >> (8 * b));
            }
            writes_->push(now, L2RowWrite{++id_, t.slot, row, t.rows, t.tile, std::move(bytes), t.merge});
            rec.rows.push_back(now);
            moved = true;
            if (rec.rows.size() == t.rows) {
                rec.result = now;   // `result`: the tile's last row is written
                counters().complete();
                done_[n] = true;
                advance();
                if (t.merge) start_partial(n + 1);
            }
            return;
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
        token_sent_ = false;
        partial_.assign(stage_ < tiles_.size() ? tiles_[stage_].rows : 0, std::nullopt);
    }

    [[nodiscard]] std::string where(Cycle now) const { return "cycle::Combiner " + name() + " at cycle " + std::to_string(now); }

    void clear() {
        fifos_.assign(config_.cols, {});
        fifo_max_.assign(config_.cols, 0);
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
    std::vector<std::deque<ArrayResult>> fifos_;
    std::vector<std::size_t> fifo_max_;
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
    std::size_t stage_ = 0;            // the merge whose partial is staged (or being staged)
    bool token_sent_ = false;
    std::uint32_t asked_ = 0, partial_in_ = 0;
    std::vector<std::optional<std::vector<std::uint8_t>>> partial_;
};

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
