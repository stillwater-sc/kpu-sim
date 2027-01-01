#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/streamer.hpp
// The Streamer on the cycle core (#543; docs/plans/cycle-based-kpu-prototype.md §5.1, step 2b;
// docs/plans/systolic-tile-at-lca.md §3.2): a command queue. An OS COMPUTE reads its two operands
// from L2, one A vector and one B vector per clock, and loads each returning vector into its L1 lane buffer
// (l1_lanes.hpp), which streams it into the array. It signals `completed` when its last read lands.
//
// A COMMAND names its A and B operands (a slot, its tile, the first row, and the lanes: h A rows, w
// B rows, B pre-arranged in L2 by its columns), and `k`, the elements each lane streams over the
// command's sequence of tiles (its vectors' rows within the slot). A sequence may also run as a chain of
// commands; only the chain's first command marks its elements `first` and only its last marks them `last`
// (cmd_chain MORE/CONTINUES).
//
// THE VECTORS (block-algebra-programs.md §3.1, decisions A1 and A10): an L1 lane is as deep as its side of
// the array, an A lane R elements (`lane_depth`) and a B lane C. A command consumes a sequence of tiles, and
// lane m streams row m of each A tile (column m of each B tile) in turn: one VECTOR a tile, one L2 read of
// `depth` elements (a partial tile's may be shorter), each written into the lane as the one before it leaves.
// ONE VECTOR AN L2 ROW (block-algebra-programs.md step 1b, A12, A13): the BlockMover wrote lane m's vector v
// into the slot's row `row` + v·depth + m (l2_program.hpp), its elements first and the rest of the row zero. So
// the read of lane m's vector v is one L2 read of that row, and the vector is the row's first elements.
//
// WHEN A COMMAND FIRES (streamer.py:408-414), at clock a:
//   - the Streamer holds the tile-ready tokens of both its operands (SlotReady, from the L2: the tag
//     CAM): it waits for its tiles, never reads early. A token admits its residency's Feeds, one per
//     command, and is dropped when they are spent: it never admits a later residency of the tile;
//   - the previous command's interval has passed: a >= a_prev + I_prev, I = max(K, h, w). This is
//     what keeps the L1 credit: lane m's next block lands in the clock its last element leaves;
//   - a command that produces a result tile (#545) holds its result slot's credit, and spends it as
//     it starts: the RTL's ACQUIRE as the COMPUTE starts. The L2 returns the credit when the slot
//     is released, and the Combiner writes the tile's rows (combiner.hpp);
//   - a command that ends a reduction (and so launches results north) keeps the DRAIN RULE, exactly
//     (#890). Its reduction ends at e = fired + lead + K, and its row i launches at PE(i, j) at e + i + j
//     (plus the read pipeline, the same for every command); row i' passes PE(i, j) at e + j + 2i' - i.
//     A later reduction ending at e' collides with it only when e' - e = 2(i' - i) for some i < i' < h,
//     h the earlier tile's rows: an EVEN gap from 2 to 2h - 2. So a reduction-ending command fires in
//     no clock that puts its end an even gap of 2..2h - 2 after a reduction still draining, and any odd
//     gap, or one of 2h - 1 or more, is free. (The RTL's rule, streamer.py, waited 2R - 1 for every
//     gap: K = 16 on a 16 x 16 array took 31 clocks a tile, where the exact rule takes 17.) Results of
//     two tiles then interleave on a column's north link, and the Combiner takes both (combiner.hpp).
//
// THE PHASE (#891, docs/plans/result-path.md §3.2): a reduction-ending command's results reach column j's north
// edge at e + j + 2i, every one in a clock of the same parity, so the Streamer writes p = parity(e) on the command's
// A elements (L1Element::phase), and the PE copies it into each result on `last`. Two reductions of one phase are an
// even gap apart, which the drain rule makes 2h - 1 or more: one has left a column before the other reaches it. So
// two tiles interleaved on a column always have opposite phases, and the receiving L1 stream buffer sorts by the
// bit. A bit that toggled per tile would not do: unequal tiles can put tiles n and n + 2 on a column at once.
//
// ITS SCHEDULE is the array's space-time map's (#916; Config::schedule, schedule/schedule_derivation.hpp): the read
// clocks, lane depths, interval span and drain rule are the derivation's, and under output-stationary, tau = (1, 1, 1)
// with u = (0, 0, 1), they are the RTL's, built as state: the read of lane m's vector v (A if m < h, B if m < w) goes
// to L2 at a + 1 + m + v d, d the side's lane depth: one A read and one B read a clock, R reads in flight
// on the A side and C on the B side. Each vector returns through the Streamer's read pipeline, `read_delay`
// (D) clocks deep, and loads into its lane at a + 1 + D + m + v d, whole, in the clock its vector v - 1's
// last element leaves; the lane streams from the next clock, one element a clock, so element k of lane m's
// stream leaves at a + 2 + D + m + k and the lanes' stagger is the array's skew. `completed` is the clock
// the last vector loads: the operands' slots can be released then, before the array has finished. A
// partial last tile's short vector still takes a read slot, so a command's reads span
// (lanes - 1) + (vectors - 1) d + 1 clocks, which can be more than its elements a lane: the interval keeps
// the span, so two commands' reads never share a clock on one side. The L2's latency is not fixed (its own clock, its banks' ports, the crossings): a row
// that returns early waits in the pipeline, and a row not back by its load clock is an L1Fault, as a
// row loaded into a lane without its credit is. The hardware cannot wait, so neither does this.
// What D a configuration needs is measured: max_round_trip().
//
// THE L1 STATIONS' COMMANDS (#962, docs/plans/streamer-combiner-instructions.md step 6): a STREAM reads one L2 row into
// one lane, which HOLDS the vector (l1_lanes.hpp); a PASS starts the vectors its A lanes hold, marked `pass`, and the
// array hands them east, into the east receiving buffer (combiner.hpp). Neither reads under the drain rule: a stream's
// interval is its one read, a pass's its k elements.
//
// THE OBSERVER (#836, the PE-array dataflow view): an optional StreamerObserver (array_observer.hpp) is told each
// L2 row's transaction where the Streamer does each step (read, return, write into its stream buffer), each element
// the stream buffers stream, and the buffers at the end of each clock; and each command's firing, with the clock each
// of its gates first held (#879: what the command waited on). Null, the default, costs one test a step.
//
// COUNTERS. A command is an item: it arrives when it fires and completes at `completed`. The
// Streamer is busy in a clock it has a command in flight or a lane streaming; otherwise it is
// stalled waiting for its next command's tiles (no data).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/compute/array_observer.hpp>
#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/panel_program.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>
#include <sw/kpu/schedule/schedule_derivation.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

struct StreamerCommand {
    struct Operand {
        std::uint32_t slot = 0;
        TileID tile{};
        std::uint32_t row = 0;     // lane m reads the slot's row `row + m` (`row + m·span + c`, c < span)
        std::uint32_t lanes = 0;   // h for A, w for B
        // Every lane reads row `row` (#759): an init's bias row, one L2 row broadcast down the result's rows.
        bool repeat = false;
        // A vector or init lane of 32-bit words wider than the L2's row is N consecutive rows (#941): the residency's
        // span (l2_program.hpp), read whole. An array operand's lanes are read in vectors, one an L2 row: span 1.
        std::uint32_t span = 1;
        // The slot's rows the lanes read: one lane's when they repeat it.
        [[nodiscard]] std::uint32_t rows_read() const { return (repeat ? 1 : lanes) * span; }
    };
    // What the Combiner applies as it writes a result row (combiner.hpp): bias[j] added to column j
    // (none if empty), then ReLU.
    struct Epilogue {
        std::vector<std::int32_t> bias;
        bool relu = false;
    };
    // The command's result tile: h x w int32, into slot `slot` as `tile`.
    struct Result {
        std::uint32_t slot = 0;
        TileID tile{};
        Epilogue epilogue{};
        // The Combiner merges the tile into the partial the slot holds (an L2 accumulator, #618): the
        // slot is the residency's already, so the command spends no credit for it.
        bool merge = false;
    };
    Operand a, b;
    std::uint32_t k = 0;                // elements per lane
    bool first = true, last = true;     // the reduction chain's first and last command
    std::optional<Result> result;       // a reduction-ending command's tile, written by the Combiner
    // A VECTOR command (#618, decision 7: the Combiner as the vector engine): the Streamer reads its
    // operands' rows as an array command's, but loads them into the L1 vector buffer, which feeds the
    // Combiner instead of the array; the Combiner computes `op` element by element and writes the
    // result (`k` elements a row, 32-bit words; `a.lanes` rows). `add` reads A and B; `sum` and `rowsum`
    // only A (b.lanes 0). `rowsum` sums each of A's rows, `in_cols` words, into its result row's one
    // word, left to right. Its own chain: first and last.
    // `box_h` and `box_v` are P2's box filters' passes: each element summed with its left and right
    // (or upper and lower) neighbours, (lo + centre) + hi, a missing neighbour zero. A is the centre;
    // B, if any, the one halo tile: before it (w / n) or after (e / s). A pass with both halos (P2's
    // interior nodes) has B before and `halo2` after, on the vector buffer's third lane, C (the user's,
    // 2026-11-29). A horizontal halo streams all its rows beside the centre's; a vertical one only its
    // edge row (lanes 1), and the Combiner keeps a two-row line buffer of the centre's rows.
    struct Vector {
        enum class Op : std::uint8_t { Add, Sum, Rowsum, BoxH, BoxV } op = Op::Add;
        bool fp32 = false;              // the elements' number system: fp32, else int32 (with wrap)
        std::uint32_t in_cols = 0;      // a rowsum's operand row, in words (0: k)
        bool before = false, after = false;   // a box filter's halo: before the centre (w / n), after (e / s)
        bool b_is_a = false;            // an add of a tile with itself (P4's G + G): A streamed once, b.lanes 0
    };
    std::optional<Vector> vector = std::nullopt;
    Operand halo2{};   // a box pass's halo after the centre, when it has both (lane C); else lanes 0
    // (docs/plans/lu-at-lca.md, step 2) INIT: on a chain's first command, the tile its accumulators start
    // from (lanes 0: none), h rows of w 32-bit words in an L2 slot: the Streamer reads its rows first and
    // streams them into the array's south edge (pe_array.hpp), then A's and B's after a lead of R clocks, so
    // every init lands before its reduction starts. NEGATE: the MAC's sign bit, each product subtracted.
    Operand init{};
    bool negate = false;
    // A STREAM (#962, docs/plans/streamer-combiner-instructions.md step 6a): the program's `stream`, one L2 row (A's
    // `row`, one lane) of `k` elements into one L1 lane of `side`, which HOLDS the vector (l1_lanes.hpp): the array
    // takes nothing from it until its consumer starts it. One read and one load: its own chain, with no result.
    struct Stream {
        char side = 'A';
        std::uint32_t lane = 0;
    };
    std::optional<Stream> stream = std::nullopt;
    // A PASS (#962, step 6b): the identity recurrence. It starts the vectors A lanes [first, first + lanes) hold (each
    // a stream's, `k` elements), marked `pass`: the array hands them east unchanged, and the east receiver takes row m
    // of the result from lane first + m, which the Combiner writes into the result's slot (`a.lanes` rows of `k`
    // elements, the array's operand width, with the epilogue's ReLU). It reads no L2 row: its own chain.
    struct Pass {
        std::uint32_t first = 0, lanes = 0;
    };
    std::optional<Pass> pass = std::nullopt;
};

// One operand row, Streamer -> Combiner, through the L1 vector buffer: side A, B or C of its command.
struct VectorRow {
    std::uint64_t id = 0;
    std::uint32_t command = 0;
    char side = 'A';
    std::uint32_t row = 0;
    std::vector<std::uint8_t> bytes;    // the L2's row
};
using StreamerProgram = std::vector<StreamerCommand>;

class Streamer : public Component {
public:
    struct Config {
        std::uint32_t a_lanes = 4;        // R: the array's rows
        std::uint32_t b_lanes = 4;        // C: its columns
        std::uint32_t slots = 2;          // the L2's
        std::uint32_t rows_per_slot = 16;
        std::uint32_t row_bytes = 16;     // the L2's row
        std::uint32_t element_bytes = 1;  // 1, 2 or 4
        std::uint32_t read_delay = 32;    // D: clocks from a read to its row's load into L1
        // Added to every interval, for the tests of the credit only: a negative value fires commands
        // early, and the lanes must fault.
        std::int32_t interval_adjust = 0;
        // Added to each gap the drain rule checks, for the tests of the north drain only: 1 makes
        // every colliding (even) gap look odd, so commands fire into a collision and the array must fault.
        std::int32_t drain_adjust = 0;
        // Added to an init's lead (R clocks), for the tests of the init stream only: below -2 an init
        // reaches PE(0, 0) after its reduction starts, and the array must fault.
        std::int32_t init_lead_adjust = 0;
        // The command whose phase is written inverted, for the tests of the receiver only (#891): its results reach
        // the receiving buffer with the other tile's bit, and the receiver must fault (-1: none).
        std::int64_t phase_flip = -1;
        // The array's schedule (#916; docs/plans/space-time-schedule.md, step 4): its lane skews, lane depths, read
        // clocks and drain rule are the Streamer's. Empty: output-stationary on a_lanes x b_lanes, derived when the
        // Streamer is built. It must hold C on an a_lanes x b_lanes array, and stream an element a clock (stride 1).
        std::optional<::sw::kpu::schedule::ScheduleDerivation> schedule{};
    };
    // A command's clocks: when it fired and when its last row loaded.
    struct Record {
        Cycle accepted = 0;
        std::optional<Cycle> completed;
        // A reduction-ending command's phase (#891): the parity of its end clock, written on its A elements.
        bool phase = false;
        // What opened its gates as it fired (cause.hpp), for every command, observed or not (#1023, decision 3): the
        // gates of its AflowFire that are the command's, each with the item that opened it, when its token named one:
        //   order, interval   the previous command (Order);
        //   a, b, init, halo  the writer that made the operand's slot READY, from its tile-ready token (Data); a pass's
        //                     A, its held lanes as a whole, names none;
        //   lane              a pass's, once a lane: the stream command whose vector the lane holds, opened as that
        //                     stream's read landed (Data, #1023 step 5), so a pass's result follows its lanes to L2;
        //   slot              its result slot's credit, from the Release that freed it (Credit); a merge's, its
        //                     staged partial, from the partial's writer (Data: the Combiner's earlier result);
        //   drain, buffer     the drain rule (Order) and the L1 vector buffer's room (Credit) name none.
        // `fired`, the clock it fired, is the latest of them.
        std::vector<Cause> causes;
    };
    // One read to L2.
    struct Issue {
        Cycle at;
        char side;   // 'A', 'B' or 'C' (a box pass's second halo, the vector buffer's third lane)
        std::uint32_t lane, command;
        std::uint32_t v = 0;   // an A or B read's vector in its lane
    };

    // `l2`: the L2's program, which says the result slots whose credit the Streamer holds at the
    // start (those whose first producer is a Result).
    Streamer(std::string name, Domain& d, Config cfg, StreamerProgram program, const L2Program& l2 = {})
        : Component(std::move(name), d),
          config_(cfg),
          program_(std::move(program)),
          a_("A", cfg.a_lanes ? cfg.a_lanes : 1, cfg.a_lanes ? cfg.a_lanes : 1),
          b_("B", cfg.b_lanes ? cfg.b_lanes : 1, cfg.b_lanes ? cfg.b_lanes : 1) {
        if (cfg.a_lanes == 0 || cfg.b_lanes == 0 || cfg.slots == 0 || cfg.rows_per_slot == 0 || cfg.read_delay == 0)
            throw std::invalid_argument("cycle::Streamer " + this->name() +
                                        ": the lanes, slots, rows and the read delay must be positive");
        if (!config_.schedule)
            config_.schedule = ::sw::kpu::schedule::derive(::sw::kpu::schedule::SpaceTimeMap::output_stationary(), ::sw::kpu::schedule::Rdg::matmul(),
                                                cfg.a_lanes, cfg.b_lanes, ::sw::kpu::schedule::Links::pe_array());
        const ::sw::kpu::schedule::ScheduleDerivation& s = *config_.schedule;
        if (!s.holds_c() || s.rows != cfg.a_lanes || s.cols != cfg.b_lanes)
            throw std::invalid_argument("cycle::Streamer " + this->name() + ": its schedule (" + s.map.name +
                                        ") must hold C on its " + std::to_string(cfg.a_lanes) + " x " +
                                        std::to_string(cfg.b_lanes) + " array");
        if (s.element_stride() != 1)
            throw std::invalid_argument("cycle::Streamer " + this->name() + ": its schedule (" + s.map.name +
                                        ") has an element stride of " + std::to_string(s.element_stride()) +
                                        "; the L1 lanes stream one element a clock");
        validate(program_);
        pass_fills_ = fills_of(program_);
        takes_init_ = std::any_of(program_.begin(), program_.end(), [](const StreamerCommand& c) { return c.init.lanes > 0; });
        initial_.assign(cfg.slots, false);
        for (std::uint32_t s = 0; s < cfg.slots; ++s) initial_[s] = streamer_holds_at_start(l2, s);
        clear();
    }

    // reads: row requests to L2; data: the rows back; ready: L2's tile-ready tokens; a_out, b_out:
    // one link per lane into the array; credits: the result slots' credits back from L2.
    void connect(Link<L2RowRead>& reads, Link<L2RowData>& data, Link<SlotReady>& ready,
                 std::vector<Link<L1Element>*> a_out, std::vector<Link<L1Element>*> b_out,
                 Link<SlotCredit>* credits = nullptr) {
        if (a_out.size() != config_.a_lanes || b_out.size() != config_.b_lanes)
            throw std::invalid_argument("cycle::Streamer " + name() + ": " + std::to_string(a_out.size()) + " A and " +
                                        std::to_string(b_out.size()) + " B lane links, for " +
                                        std::to_string(config_.a_lanes) + " and " + std::to_string(config_.b_lanes) +
                                        " lanes");
        reads_ = &reads;
        data_ = &data;
        ready_ = &ready;
        a_out_ = std::move(a_out);
        b_out_ = std::move(b_out);
        credits_ = credits;
    }
    // The L1 vector buffer's two lanes, into the Combiner (#618): the vector commands' A and B rows.
    void connect_vector(Link<VectorRow>& a, Link<VectorRow>& b, Link<VectorRow>* c = nullptr) {
        vector_out_[0] = &a;
        vector_out_[1] = &b;
        vector_out_[2] = c;
    }
    // The array's south edge, one link a column: the accumulator inits' stream (step 2).
    void connect_init(std::vector<Link<InitElement>*> init_out) {
        if (init_out.size() != config_.b_lanes)
            throw std::invalid_argument("cycle::Streamer " + name() + ": " + std::to_string(init_out.size()) +
                                        " init links, for " + std::to_string(config_.b_lanes) + " columns");
        init_out_ = std::move(init_out);
    }
    // The Combiner's tokens: a merge's partial is staged, so the merging command may fire (#618).
    void connect_merge_staged(Link<SlotCredit>& staged) { merge_staged_ = &staged; }
    // The observer of its rows and stream buffers (null: none). It must outlive the run, or be detached first.
    void observe(StreamerObserver* o) { observer_ = o; }

    void evaluate(Cycle now) override {
        if (!reads_ || !data_ || !ready_) throw std::logic_error(where(now) + ": not connected");
        if (takes_init_ && init_out_.empty())
            throw std::logic_error(where(now) + ": a command streams an init, and the array's init links are not connected "
                                                "(connect_init)");
        bool moved = false;

        // The tile-ready tokens: a slot's latest tile.
        while (ready_->can_pop(now)) {
            const SlotReady t = ready_->pop(now);
            if (t.slot >= config_.slots || t.feeds == 0 || tokens_[t.slot])
                throw std::logic_error(where(now) + ": a token for slot " + std::to_string(t.slot) + " (" +
                                       t.tile.to_string() + ", " + std::to_string(t.feeds) + " Feeds)" +
                                       (tokens_.size() > t.slot && tokens_[t.slot]
                                            ? ", which still holds " + tokens_[t.slot]->tile.to_string() + "'s"
                                            : std::string()));
            tokens_[t.slot] = Token{t.tile, t.feeds, now, t.by};
        }
        // The result slots' credits, back from their Releases.
        while (merge_staged_ && merge_staged_->can_pop(now)) {
            // Each staged partial is held as its arrival clock: their count admits the merges, the oldest is the
            // observer's slot gate (#879). One record, so the count and the clocks cannot disagree.
            const SlotCredit k = merge_staged_->pop(now);
            staged_[k.slot].push_back(now);
            staged_by_[k.slot].push_back(k.by);   // the partial's writer, the merge's slot cause (cause.hpp)
        }
        while (credits_ && credits_->can_pop(now)) {
            const SlotCredit c = credits_->pop(now);
            if (c.slot >= config_.slots || held_[c.slot])
                throw std::logic_error(where(now) + ": a credit for slot " + std::to_string(c.slot) + ", which " +
                                       (c.slot >= config_.slots ? "does not exist" : "it already holds"));
            held_[c.slot] = true;
            held_at_[c.slot] = now;
            held_by_[c.slot] = c.by;
        }
        // Rows back from L2, in the order they were asked for, into the read pipeline.
        while (data_->can_pop(now)) {
            L2RowData d = data_->pop(now);
            // (a repeated init row's copies await no row from L2: they load the one their lane 0 read)
            auto it = std::find_if(awaited_.begin(), awaited_.end(), [](const Awaited& w) { return !w.bytes && !w.copy; });
            if (it == awaited_.end() || it->id != d.id || d.bytes.size() != config_.row_bytes)
                throw std::logic_error(where(now) + ": a row from L2 (read " + std::to_string(d.id) + ", " +
                                       d.tile.to_string() + " row " + std::to_string(d.row) + "), " +
                                       (it == awaited_.end() ? std::string("with no read awaiting one")
                                                             : "expected read " + std::to_string(it->id)));
            it->bytes = std::move(d.bytes);
            max_round_trip_ = std::max(max_round_trip_, now - it->issued);
            if (observer_) observer_->on_return(now, it->rec);
        }
        // The lanes stream, before this clock's loads: a lane's last element leaves as its next
        // block loads.
        stream(now, a_, a_out_, moved);
        stream(now, b_, b_out_, moved);
        // The rows due now load into their lanes.
        while (!awaited_.empty() && awaited_.front().load_at <= now) {
            Awaited& w = awaited_.front();
            if (w.load_at < now) throw std::logic_error(where(now) + ": read " + std::to_string(w.id) + " never loaded");
            if (w.copy) {   // a repeated init row: the row its lane 0 read
                const auto held = repeated_.find(w.command);
                if (held == repeated_.end())
                    throw std::logic_error(where(now) + ": command " + std::to_string(w.command) + "'s repeated init row was not read");
                w.bytes = held->second;
                if (w.lane + 1 == program_[w.command].init.lanes) repeated_.erase(held);   // its last lane
            }
            if (!w.bytes)
                throw L1Fault(where(now) + ": the row for " + std::string(1, w.side) + " lane " + std::to_string(w.lane) +
                              " of command " + std::to_string(w.command) + " is not back from L2 by its load, " +
                              std::to_string(config_.read_delay) + " clocks after its read (the read delay)");
            const StreamerCommand& c = program_[w.command];
            // A lane over N rows (#941) loads whole: its rows before the last are held, in order, until the last is in.
            if (w.parts > 1) {
                std::vector<std::uint8_t>& lane = assembling_[{w.command, w.side, w.lane}];
                if (lane.size() != std::size_t(w.part) * config_.row_bytes)
                    throw std::logic_error(where(now) + ": row " + std::to_string(w.part) + " of command " +
                                           std::to_string(w.command) + "'s " + std::string(1, w.side) + " lane " +
                                           std::to_string(w.lane) + " out of order");
                if (observer_) {
                    const std::uint32_t words = config_.row_bytes / 4, all = c.vector ? (c.vector->in_cols ? c.vector->in_cols : c.k)
                                                                                      : c.b.lanes;
                    const std::uint32_t n = std::min(words, all - std::min(all, w.part * words));
                    if (c.vector) observer_->on_write(now, w.rec, n, false, {}, 0);
                    else observer_->on_write(now, w.rec, n, false, *w.bytes, 4);
                }
                lane.insert(lane.end(), w.bytes->begin(), w.bytes->end());
                if (w.part + 1 < w.parts) {
                    if (--loads_left_[w.command] == 0) {   // never: the lane's last row is still to load
                        records_[w.command].completed = now;
                        counters().complete();
                    }
                    awaited_.pop_front();
                    moved = true;
                    continue;
                }
                w.bytes = std::move(lane);
                assembling_.erase({w.command, w.side, w.lane});
            }
            if (c.stream) {   // its vector, held in its lane: the row's first k elements
                std::vector<std::uint32_t> block(c.k);
                for (std::uint32_t k = 0; k < c.k; ++k) {
                    std::uint32_t v = 0;
                    for (std::uint32_t i = 0; i < config_.element_bytes; ++i)
                        v |= std::uint32_t((*w.bytes)[std::size_t(k) * config_.element_bytes + i]) << (8 * i);
                    block[k] = v;
                }
                (w.side == 'A' ? a_ : b_).hold(now, w.lane, std::move(block), w.command);
                if (observer_)
                    observer_->on_write(now, w.rec, c.k, false,
                                        std::span<const std::uint8_t>(*w.bytes).first(std::size_t(c.k) * config_.element_bytes),
                                        config_.element_bytes);
                if (--loads_left_[w.command] == 0) {
                    records_[w.command].completed = now;
                    counters().complete();
                }
                awaited_.pop_front();
                moved = true;
                continue;
            }
            if (c.vector) {   // into the L1 vector buffer, whole, for the Combiner
                const std::size_t side = w.side == 'A' ? 0 : w.side == 'B' ? 1 : 2;
                Link<VectorRow>* out = vector_out_[side];
                if (!out || !out->can_push(now))
                    throw L1Fault(where(now) + ": the L1 vector buffer has no room for command " + std::to_string(w.command) +
                                  "'s " + std::string(1, w.side) + " row " + std::to_string(w.lane));
                // The operand row's words: a rowsum's are in_cols, not its result's k (CodeRabbit's local review).
                if (observer_ && w.parts == 1)
                    observer_->on_write(now, w.rec, c.vector->in_cols ? c.vector->in_cols : c.k, false, {}, 0);
                out->push(now, VectorRow{++id_, w.command, w.side, w.lane, std::move(*w.bytes)});
                --reserved_[side];
                if (--loads_left_[w.command] == 0) {
                    records_[w.command].completed = now;
                    counters().complete();
                }
                awaited_.pop_front();
                moved = true;
                continue;
            }
            if (w.side == 'I' && !w.copy && program_[w.command].init.repeat) repeated_[w.command] = *w.bytes;   // held
            if (w.side == 'I') {   // an init row: word j into column j's south link, at once
                for (std::uint32_t j = 0; j < c.b.lanes; ++j) {
                    std::uint32_t v = 0;
                    for (std::uint32_t i = 0; i < 4; ++i) v |= std::uint32_t((*w.bytes)[std::size_t(j) * 4 + i]) << (8 * i);
                    if (!init_out_[j]->can_push(now))
                        throw L1Fault(where(now) + ": column " + std::to_string(j) + "'s init link did not take row " +
                                      std::to_string(w.lane) + " of command " + std::to_string(w.command) + "'s init");
                    init_out_[j]->push(now, InitElement{++id_, j, w.lane, w.command, v});
                }
                if (observer_ && w.parts == 1) observer_->on_write(now, w.rec, c.b.lanes, false, *w.bytes, 4);
                if (--loads_left_[w.command] == 0) {
                    records_[w.command].completed = now;
                    counters().complete();
                }
                awaited_.pop_front();
                moved = true;
                continue;
            }
            // The vector: tile v's elements of the lane, [k0, k0 + n) of its stream, the first n of the row this read
            // returned (one vector an L2 row).
            const std::uint32_t d = lane_depth(config_, w.side);
            const std::uint32_t k0 = w.v * d, n = std::min(d, c.k - k0);
            const bool closing = w.v + 1 == vectors(config_, w.side, c.k);
            std::vector<std::uint32_t> block(n);
            for (std::uint32_t k = 0; k < n; ++k) {
                std::uint32_t v = 0;
                for (std::uint32_t i = 0; i < config_.element_bytes; ++i)
                    v |= std::uint32_t((*w.bytes)[std::size_t(k) * config_.element_bytes + i]) << (8 * i);
                block[k] = v;
            }
            const bool seamless = (w.side == 'A' ? a_ : b_).load(now, w.lane, std::move(block), w.command,
                                                                 c.first && w.v == 0, c.last && closing,
                                                                 c.init.lanes > 0, c.negate,
                                                                 w.side == 'A' && records_[w.command].phase, k0);
            if (observer_)
                observer_->on_write(now, w.rec, n, seamless,
                                    std::span<const std::uint8_t>(*w.bytes).first(std::size_t(n) * config_.element_bytes),
                                    config_.element_bytes);
            if (--loads_left_[w.command] == 0) {
                records_[w.command].completed = now;   // `completed`: the last read has landed
                counters().complete();
            }
            awaited_.pop_front();
            moved = true;
        }
        a_.settle();
        b_.settle();
        if (observer_) observer_->on_lanes(now, a_, b_);
        // The reads due now.
        while (!pending_.empty() && pending_.front().at <= now) {
            const Pending p = pending_.front();
            if (p.at < now) throw std::logic_error(where(now) + ": a read due at " + std::to_string(p.at) + " not issued");
            if (p.copy) {   // lane 0's held row, again: no read
                awaited_.push_back({0, p.side, p.lane, p.command, now, now + config_.read_delay, std::nullopt, true, rows_});
                if (observer_) observer_->on_read(now, rows_, AflowSide::Init, p.lane, 0, p.command, p.slot, p.row, true);
                ++rows_;
                pending_.pop_front();
                moved = true;
                continue;
            }
            if (!reads_->can_push(now))
                throw std::logic_error(where(now) + ": no credit on the read link to L2 for " + std::string(1, p.side) + " lane " +
                              std::to_string(p.lane) + " of command " + std::to_string(p.command) +
                              ": the Streamer reads on its schedule and cannot wait");
            reads_->push(now, L2RowRead{++id_, p.slot, p.row, p.tile, p.first, p.last, std::nullopt, false,   // bound by its token
                                        EventRef{EventRef::Unit::Streamer, 0, p.command}});
            awaited_.push_back({id_, p.side, p.lane, p.command, now, now + config_.read_delay, std::nullopt, false, rows_, p.v,
                                p.part, p.parts});
            issues_.push_back({now, p.side, p.lane, p.command, p.v});
            if (observer_) {
                const bool vec = program_[p.command].vector.has_value();
                const AflowSide side = vec ? AflowSide::Vector : p.side == 'I' ? AflowSide::Init
                                                              : p.side == 'A' ? AflowSide::A : AflowSide::B;
                const std::uint32_t buffer = !vec ? 0 : p.side == 'A' ? 0 : p.side == 'B' ? 1 : 2;
                observer_->on_read(now, rows_, side, p.lane, buffer, p.command, p.slot, p.row, false);
            }
            ++rows_;
            pending_.pop_front();
            moved = true;
        }
        // The head command, when its tiles are ready, its result slot's credit is held, the previous
        // command's interval has passed and, if it ends a reduction, the drain rule allows it.
        std::optional<Stall> wait;
        if (head_ < program_.size()) {
            const StreamerCommand& c = program_[head_];
            const bool interval = !last_ || std::int64_t(now) >= std::int64_t(last_->accepted) + last_->interval +
                                                                     config_.interval_adjust;
            // A pass waits for its lanes' vectors, held, not for tiles.
            const bool tiles = c.pass ? passed_lanes_held(c)
                                      : holds(c.a) && (c.b.lanes == 0 || holds(c.b)) && (c.halo2.lanes == 0 || holds(c.halo2)) &&
                                            (c.init.lanes == 0 || holds(c.init));
            // A merge fires on its partial's staged token (combiner.hpp), so its results never wait.
            const bool slot = !c.result || (c.result->merge ? !staged_[c.result->slot].empty() : held_[c.result->slot]);
            const bool drain = c.vector || c.stream || c.pass || !c.last || !collides(now, c);
            // A vector command's rows go to the L1 vector buffer, so it fires only with room for them all.
            // A stream lands only in a lane with nothing left to stream (l1_lanes.hpp's hold()): it waits for one.
            const bool buffer = (!c.vector || vector_room(now, c)) && (!c.stream || lane_free(c));
            // The first clock its buffer gate held, as the head: room in the vector buffer, or a stream's free lane.
            if ((c.vector || c.stream) && buffer && !buffer_at_) buffer_at_ = now;
            // A pass's tile gate is its lanes' vectors, held: the first clock, as the head, they all were (#1001).
            if (c.pass && tiles && !pass_at_) pass_at_ = now;
            if (interval && tiles && slot && drain && buffer) {
                fire(now, c);
                moved = true;
            } else if (!tiles) {
                wait = Stall::NoData;
            } else if (!slot || !buffer) {
                wait = Stall::NoCredit;
            }
        }
        if (moved || !pending_.empty() || !awaited_.empty() || !a_.empty() || !b_.empty()) counters().busy();
        else if (wait) counters().stall(*wait);
    }

    [[nodiscard]] bool idle() const override {
        return head_ == program_.size() && pending_.empty() && awaited_.empty() && a_.empty() && b_.empty();
    }

    // Every clock: the lanes' credits are conserved, and nothing due has been left behind.
    void check(Cycle now) const override {
        a_.check(now);
        b_.check(now);
        if (!pending_.empty() && pending_.front().at <= now)
            throw std::logic_error(where(now) + ": a read due at " + std::to_string(pending_.front().at) + " not issued");
        if (!awaited_.empty() && awaited_.front().load_at <= now)
            throw std::logic_error(where(now) + ": a row due at " + std::to_string(awaited_.front().load_at) +
                                   " not loaded");
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        std::string d;
        if (head_ < program_.size()) {
            const StreamerCommand& c = program_[head_];
            d = "command " + std::to_string(head_) + " of " + std::to_string(program_.size()) + " (A " +
                c.a.tile.to_string() + " in slot " + std::to_string(c.a.slot) + ", B " + c.b.tile.to_string() +
                " in slot " + std::to_string(c.b.slot) + ")";
            if (!holds(c.a) || !holds(c.b)) d += ": waiting for its tiles";
            for (std::uint32_t s = 0; s < config_.slots; ++s)
                if (tokens_[s])
                    d += "; slot " + std::to_string(s) + " token " + tokens_[s]->tile.to_string() + " (" +
                         std::to_string(tokens_[s]->feeds) + " Feeds left)";
        } else {
            d = "all " + std::to_string(program_.size()) + " commands fired";
        }
        std::size_t back = 0;
        for (const Awaited& w : awaited_) back += w.bytes.has_value();
        d += "; " + std::to_string(pending_.size()) + " reads to issue, " + std::to_string(awaited_.size()) +
             " rows to load (" + std::to_string(back) + " back from L2)";
        return d;
    }

    // Queries, for the tests and the cross-component invariants.
    [[nodiscard]] const Config& config() const { return config_; }
    // Its L1 stream buffers: a lane per array row (A) and per column (B), each a vector of the lane's depth (#1023).
    [[nodiscard]] std::vector<Station> stations() const override {
        return {{"a_lanes", "stream_buffer", {{"count", config_.a_lanes}, {"depth", a_.capacity()}}},
                {"b_lanes", "stream_buffer", {{"count", config_.b_lanes}, {"depth", b_.capacity()}}}};
    }
    [[nodiscard]] const StreamerProgram& program() const { return program_; }
    [[nodiscard]] const std::vector<Record>& records() const { return records_; }
    [[nodiscard]] const std::vector<Issue>& issues() const { return issues_; }
    [[nodiscard]] const L1LaneBuffers& a_lanes() const { return a_; }
    [[nodiscard]] const L1LaneBuffers& b_lanes() const { return b_; }
    // The longest a row took to come back from L2, in the Streamer's clocks: the least read delay
    // this run could have kept.
    [[nodiscard]] Cycle max_round_trip() const { return max_round_trip_; }
    // Holds slot `slot`'s credit: free for the result tile of a command still to fire.
    [[nodiscard]] bool holds_credit(std::uint32_t slot) const { return held_.at(slot); }

    // The schedule the Streamer runs (Config::schedule, derived when it was built).
    [[nodiscard]] const ::sw::kpu::schedule::ScheduleDerivation& derivation() const { return *config_.schedule; }
    // A lane's depth, the elements one vector holds: the schedule's, lanes x skew / stride (decision A1 derived: R on
    // the A side and C on the B side under output-stationary). A Config with no schedule yet is output-stationary.
    static std::uint32_t lane_depth(const Config& c, char side) {
        if (c.schedule) return c.schedule->lane_depth(side);
        return ::sw::kpu::schedule::derive(::sw::kpu::schedule::SpaceTimeMap::output_stationary(), ::sw::kpu::schedule::Rdg::matmul(), c.a_lanes, c.b_lanes,
                                ::sw::kpu::schedule::Links::pe_array())
            .lane_depth(side);
    }
    // The vectors (one a tile) a lane of side `side` streams for a command of `k` elements a lane.
    static std::uint32_t vectors(const Config& c, char side, std::uint32_t k) {
        const std::uint32_t d = lane_depth(c, side);
        return k == 0 ? 0 : (k - 1) / d + 1;   // never wraps (k + d - 1 would, near 2^32)
    }

    // The slot's rows an operand of `lanes` lanes reads for a command of k elements a lane: its vectors tile-major,
    // (nv − 1)·D + lanes (l2_program.hpp's dense_l2_rows).
    static std::uint64_t feed_rows(const Config& c, char side, std::uint32_t k, std::uint32_t lanes) {
        return L2Action::dense_l2_rows(lanes, k, lane_depth(c, side));
    }
    // The elements an L2 row holds; a lane's vector (its side's depth) must fit one.
    static std::uint32_t elements_per_row(const Config& c) {
        if (c.element_bytes != 1 && c.element_bytes != 2 && c.element_bytes != 4)
            throw std::invalid_argument("cycle::Streamer: an element is 1, 2 or 4 bytes");
        if (c.row_bytes == 0 || c.row_bytes % c.element_bytes != 0)
            throw std::invalid_argument("cycle::Streamer: a row is whole elements");
        return c.row_bytes / c.element_bytes;
    }

private:
    struct Pending {
        Cycle at;
        char side;
        std::uint32_t lane, command, slot, row;
        TileID tile;
        bool first, last;
        bool copy = false;   // a repeated init row's lane after the first: no read, lane 0's row again (#759)
        std::uint32_t v = 0; // an A or B read's vector in its lane
        std::uint32_t part = 0, parts = 1;   // a vector or init lane over N rows (#941): row `part` of its N
    };
    struct Awaited {
        std::uint64_t id;
        char side;
        std::uint32_t lane, command;
        Cycle issued, load_at;
        std::optional<std::vector<std::uint8_t>> bytes;
        bool copy = false;   // loads lane 0's row of its command's repeated init
        std::uint32_t rec = 0;   // its number among the Streamer's rows, from 0: the observer's name for it
        std::uint32_t v = 0;     // an A or B read's vector in its lane
        std::uint32_t part = 0, parts = 1;   // row `part` of a lane's N (#941)
    };
    struct Token {
        TileID tile;
        std::uint32_t feeds;   // the commands it still admits
        Cycle at = 0;          // the clock it arrived: its commands' tile gate (#879)
        EventRef by{};           // the writer that made the slot READY (cause.hpp)
    };
    struct Last {
        Cycle accepted;
        std::int64_t interval;
    };
    // A reduction still draining north: the clock it ends (fired + lead + K) and its tile's rows.
    struct Drain {
        std::int64_t end;
        std::int64_t rows;
    };
    // A gap from a draining reduction's end that collides: the schedule's drain rule (os: even, from 2 to 2h - 2).
    [[nodiscard]] bool colliding(std::int64_t gap, const Drain& d) const {
        return derivation().drain_collides(gap + config_.drain_adjust, static_cast<std::uint32_t>(d.rows));
    }
    // The lead of a command's A and B reads behind its init's (fire(), below): R clocks, or none.
    // An init's reads a clock: its rows over N L2 rows (#941) read at the L2's rate, two a clock (the design's two
    // vectors), one when a row is one L2 row.
    [[nodiscard]] static std::uint32_t init_rate(const StreamerCommand& c) { return std::min<std::uint32_t>(c.init.span, 2); }
    // The clock init read i (lane m's row part, i = m·N + part) is issued, after the command fires at `now`.
    [[nodiscard]] static Cycle init_clock(Cycle now, const StreamerCommand& c, std::uint32_t i) {
        return now + 1 + i / init_rate(c);
    }
    // A's and B's reads wait the init's: R clocks, or its R·N reads at its rate when they take longer (#941, the
    // user's, 2026-12-20), so the L2's reads never exceed two a clock.
    [[nodiscard]] std::uint32_t lead_of(const StreamerCommand& c) const { return lead_of(config_, c); }
    [[nodiscard]] static std::uint32_t lead_of(const Config& config, const StreamerCommand& c) {
        if (c.init.lanes == 0) return 0;
        const std::uint32_t R = config.a_lanes, r = init_rate(c);
        // A repeated row reads its N once, then a copy a clock a lane: every row (N − 1) / 2 clocks later.
        const std::int64_t reads = c.init.repeat ? std::int64_t(R) + (c.init.span - 1) / r
                                                 : (std::int64_t(R) * c.init.span + r - 1) / r;
        return static_cast<std::uint32_t>(std::max<std::int64_t>(0, std::max<std::int64_t>(R, reads) + config.init_lead_adjust));
    }
public:
    // A command's clocks from the clock it fires: its lead (its A and B reads behind its init's), the interval the next
    // command waits from that clock (the lead included), the clock its reduction ends, lead + K strides, and the
    // clock its first result row reaches the Combiner. fire() waits the interval; receiver_drain_refusal (combiner.hpp,
    // #1018) replays the same clocks, so its fires are never closer together than the machine's, and its tiles reach
    // the Combiner in the machine's relation to each other.
    //   first: an array command's element k of lane m leaves its lane at fire + lead + 2 + D + m + k (above) and is in
    //   PE(m, 0)'s register a clock later, so PE(0, 0) launches its result at end + D + 2, and the north edge's link
    //   puts it in column 0's FIFO at end + D + 4 (row i's, i rows further south, at end + D + 4 + 2i). A vector
    //   command's row 0 is read at fire + 1 + lead, loads into the L1 vector buffer D clocks later, and reaches the
    //   Combiner a clock after that, no sooner: lead + D + 2. A pass reads nothing: its held lanes stream the clock
    //   after it fires, and its row 0 is at the east receiver no sooner than 2.
    struct Timing {
        std::int64_t lead = 0, interval = 0, end = 0, first = 0;
    };
    [[nodiscard]] static Timing timing(const Config& config, const ::sw::kpu::schedule::ScheduleDerivation& s,
                                       const StreamerCommand& c) {
        const std::uint32_t lead = lead_of(config, c);
        const std::uint32_t reads = std::max(c.a.lanes, c.b.lanes);
        const auto nv = [&](char side) { return c.vector || c.k == 0 ? 1u : (c.k - 1) / s.lane_depth(side) + 1; };
        const std::uint32_t nva = nv('A'), nvb = nv('B');
        // The lead shifts the whole command: its interval, and the drain rule's countdown, start that much later.
        // An array command's reads on a side span its last read clock + 1 (fire()'s lane_reads; os: (lanes - 1)
        // + (vectors - 1) d + 1): the next command's reads start after them. Its elements a lane take K strides.
        const auto span = [&](const StreamerCommand::Operand& o, char side, std::uint32_t nv) -> std::int64_t {
            return o.lanes == 0 || c.vector ? 0 : std::int64_t(s.read_clock(side, o.lanes - 1, nv - 1)) + 1;
        };
        // A pass's lanes stream k elements: the next command's loads into them wait for those to leave.
        std::int64_t interval = c.stream ? 1 : c.pass ? std::int64_t(c.k) : std::max({std::int64_t(c.k) * s.element_stride(),
                                          std::int64_t(c.a.lanes) * c.a.span, std::int64_t(c.b.lanes) * c.b.span,
                                          (std::int64_t(reads) + c.halo2.lanes) * c.a.span,
                                          span(c.a, 'A', nva), span(c.b, 'B', nvb)});
        // An init stays pending until its reduction starts: at PE(h - 1, w - 1), lead + D + h + w + 2 clocks after
        // this command fires. The next command's init reaches every row D + R + 2 clocks after that one fires, so
        // it must fire more than lead + h + w - R clocks after this one, or its init would find this one's still
        // pending (CodeRabbit on #746: two full-tile inits back to back met at PE(R - 1, C - 1)).
        if (c.init.lanes > 0)
            interval = std::max<std::int64_t>(interval, std::int64_t(c.a.lanes) + c.b.lanes - std::int64_t(config.a_lanes) + 1);
        const std::int64_t end = std::int64_t(lead) + std::int64_t(c.k) * s.element_stride();
        const std::int64_t D = config.read_delay;
        const std::int64_t first = c.pass ? 2 : c.vector ? std::int64_t(lead) + D + 2 : end + D + 4;
        return Timing{lead, std::int64_t(lead) + interval, end, first};
    }
    // Every command's, on a Streamer of `config` (its schedule derived as the constructor derives it, when empty).
    [[nodiscard]] static std::vector<Timing> timings(const StreamerProgram& program, const Config& config) {
        const ::sw::kpu::schedule::ScheduleDerivation s =
            config.schedule ? *config.schedule
                            : ::sw::kpu::schedule::derive(::sw::kpu::schedule::SpaceTimeMap::output_stationary(),
                                                          ::sw::kpu::schedule::Rdg::matmul(), config.a_lanes, config.b_lanes,
                                                          ::sw::kpu::schedule::Links::pe_array());
        std::vector<Timing> t;
        t.reserve(program.size());
        for (const StreamerCommand& c : program) t.push_back(timing(config, s, c));
        return t;
    }

private:
    // The clock reduction-ending command `c` would end, fired at `now`.
    [[nodiscard]] std::int64_t end_of(Cycle now, const StreamerCommand& c) const {
        return std::int64_t(now) + lead_of(c) + std::int64_t(c.k) * derivation().element_stride();
    }
    // Fired at `now`, `c`'s results would collide with a reduction still draining.
    [[nodiscard]] bool collides(Cycle now, const StreamerCommand& c) const {
        const std::int64_t e = end_of(now, c);
        for (const Drain& d : drains_)
            if (colliding(e - d.end, d)) return true;
        return false;
    }

    [[nodiscard]] std::string where(Cycle now) const {
        return "cycle::Streamer " + name() + " at cycle " + std::to_string(now);
    }
    // A pass's lanes each hold a stream's vector of its k elements.
    [[nodiscard]] bool passed_lanes_held(const StreamerCommand& c) const {
        for (std::uint32_t m = 0; m < c.pass->lanes; ++m)
            if (!a_.held(c.pass->first + m) || a_.left(c.pass->first + m) != c.k) return false;
        return true;
    }
    // A stream's lane has nothing left to stream, holds no vector, and no earlier command's row still loads into it.
    [[nodiscard]] bool lane_free(const StreamerCommand& c) const {
        const L1LaneBuffers& l = c.stream->side == 'A' ? a_ : b_;
        if (l.left(c.stream->lane) != 0 || l.held(c.stream->lane)) return false;
        return std::none_of(awaited_.begin(), awaited_.end(),
                            [&](const Awaited& w) { return w.side == c.stream->side && w.lane == c.stream->lane; }) &&
               std::none_of(pending_.begin(), pending_.end(),
                            [&](const Pending& p) { return p.side == c.stream->side && p.lane == c.stream->lane; });
    }
    // The Streamer holds the operand's tile-ready token.
    [[nodiscard]] bool holds(const StreamerCommand::Operand& o) const {
        return tokens_[o.slot].has_value() && tokens_[o.slot]->tile == o.tile;
    }

    // By command: a pass's stream commands, one a lane in lane order, each the one whose vector the lane holds as the pass
    // starts it (validate() has checked each lane is held). Empty for every other command.
    [[nodiscard]] static std::vector<std::vector<std::uint32_t>> fills_of(const StreamerProgram& p) {
        std::vector<std::vector<std::uint32_t>> out(p.size());
        std::map<std::pair<char, std::uint32_t>, std::uint32_t> held;   // a lane a stream holds -> its command
        for (std::uint32_t i = 0; i < p.size(); ++i) {
            const StreamerCommand& c = p[i];
            if (c.stream) held[{c.stream->side, c.stream->lane}] = i;
            if (!c.pass) continue;
            for (std::uint32_t m = 0; m < c.pass->lanes; ++m) {
                const auto h = held.find({'A', c.pass->first + m});
                if (h == held.end()) throw std::logic_error("cycle::Streamer: a pass of a lane no stream holds");
                out[i].push_back(h->second);
                held.erase(h);   // started
            }
        }
        return out;
    }

    // The program's own consistency, before anything runs. Raises std::invalid_argument naming the
    // command.
    void validate(const StreamerProgram& p) const {
        (void)elements_per_row(config_);   // the element and the row checked
        bool open = false;   // within a chain
        std::map<std::pair<char, std::uint32_t>, std::uint32_t> held;   // a lane a stream holds -> its k, until a pass
        for (std::size_t i = 0; i < p.size(); ++i) {
            const StreamerCommand& c = p[i];
            const std::string at = "cycle::Streamer " + name() + ": command " + std::to_string(i) + " (A " +
                                   c.a.tile.to_string() + ", B " + c.b.tile.to_string() + ")";
            if (c.pass) {   // held A lanes, through the array, into the east receiver
                if (c.pass->lanes == 0 || std::uint64_t(c.pass->first) + c.pass->lanes > config_.a_lanes ||
                    c.a.lanes != c.pass->lanes)
                    throw std::invalid_argument(at + ": a pass of A lanes " + std::to_string(c.pass->first) + " and " +
                                                std::to_string(c.pass->lanes) + " on, for " + std::to_string(c.a.lanes) +
                                                " result rows; the array has " + std::to_string(config_.a_lanes));
                if (c.b.lanes != 0 || c.halo2.lanes != 0 || c.init.lanes != 0 || c.vector || c.stream || !c.result ||
                    c.result->merge || !c.result->epilogue.bias.empty() || !c.first || !c.last || open)
                    throw std::invalid_argument(at + ": a pass is a chain of its own, of A lanes only, whose result "
                                                "overwrites its slot (no bias)");
                if (c.k == 0 || c.k > lane_depth(config_, 'A') || std::uint64_t(c.k) * config_.element_bytes > config_.row_bytes)
                    throw std::invalid_argument(at + ": a pass of " + std::to_string(c.k) + " elements a lane, from lanes of " +
                                                std::to_string(lane_depth(config_, 'A')) + " into an L2 row of " +
                                                std::to_string(config_.row_bytes) + " bytes");
                if (c.result->slot >= config_.slots)
                    throw std::invalid_argument(at + ": its result in slot " + std::to_string(c.result->slot));
                // It starts vectors earlier streams hold, each its k elements: a pass of a lane no stream holds, or of
                // a vector of another length, would wait for it forever (CodeRabbit's local review of #962's step 6b).
                for (std::uint32_t m = 0; m < c.pass->lanes; ++m) {
                    const auto h = held.find({'A', c.pass->first + m});
                    if (h == held.end() || h->second != c.k)
                        throw std::invalid_argument(at + ": a pass of A lane " + std::to_string(c.pass->first + m) + ", " +
                                                    std::to_string(c.k) + " elements, which " +
                                                    (h == held.end() ? std::string("no earlier stream holds")
                                                                     : "a stream holds with " + std::to_string(h->second)));
                    held.erase(h);   // started
                }
                continue;
            }
            if (c.stream) {   // one L2 row into one lane
                const std::uint32_t lanes = c.stream->side == 'A' ? config_.a_lanes : config_.b_lanes;
                if ((c.stream->side != 'A' && c.stream->side != 'B') || c.stream->lane >= lanes)
                    throw std::invalid_argument(at + ": a stream into " + std::string(1, c.stream->side) + " lane " +
                                                std::to_string(c.stream->lane) + "; the array has " + std::to_string(lanes));
                if (c.a.lanes != 1 || c.a.span != 1 || c.a.repeat || c.a.slot >= config_.slots ||
                    c.a.row >= config_.rows_per_slot || c.b.lanes != 0 || c.halo2.lanes != 0 || c.init.lanes != 0 ||
                    c.vector || c.result || !c.first || !c.last || open)
                    throw std::invalid_argument(at + ": a stream reads one L2 row of one slot, and is a chain of its own "
                                                "with no result");
                if (c.k == 0 || c.k > lane_depth(config_, c.stream->side) ||
                    std::uint64_t(c.k) * config_.element_bytes > config_.row_bytes)
                    throw std::invalid_argument(at + ": a stream of " + std::to_string(c.k) + " elements, into a lane of " +
                                                std::to_string(lane_depth(config_, c.stream->side)) + " from an L2 row of " +
                                                std::to_string(config_.row_bytes) + " bytes");
                // A held lane takes no other vector: a second stream into it would wait for it forever (CodeRabbit
                // on #970).
                if (!held.emplace(std::make_pair(c.stream->side, c.stream->lane), c.k).second)
                    throw std::invalid_argument(at + ": a stream into " + std::string(1, c.stream->side) + " lane " +
                                                std::to_string(c.stream->lane) + ", which an earlier stream holds");
                continue;
            }
            if (c.vector) {   // its operands are L2 rows, not array lanes
                using VOp = StreamerCommand::Vector::Op;
                const VOp op = c.vector->op;
                const bool box = op == VOp::BoxH || op == VOp::BoxV;
                if (c.vector->b_is_a && op != VOp::Add)
                    throw std::invalid_argument(at + ": only an add reads its one operand as both A and B");
                const bool binary = (op == VOp::Add && !c.vector->b_is_a) || (box && (c.vector->before || c.vector->after));
                const std::uint32_t b_lanes = op == VOp::BoxV ? 1 : c.a.lanes;   // a vertical halo: its edge row
                const auto rows_ok = [&](const StreamerCommand::Operand& o) {
                    return o.lanes > 0 && o.slot < config_.slots && std::uint64_t(o.row) + o.rows_read() <= config_.rows_per_slot;
                };
                const bool both = box && c.vector->before && c.vector->after;   // B before, halo2 after (lane C)
                if (both ? !rows_ok(c.halo2) || c.halo2.lanes != b_lanes || c.halo2.slot == c.a.slot || c.halo2.slot == c.b.slot
                         : c.halo2.lanes != 0)
                    throw std::invalid_argument(at + ": a box pass's second halo is a third tile (lane C) of the first's rows, "
                                                "only when the pass has both halos");
                if (!rows_ok(c.a) || (binary ? !rows_ok(c.b) || c.b.lanes != b_lanes || c.b.slot == c.a.slot : c.b.lanes != 0))
                    throw std::invalid_argument(at + ": a vector command's operands are " + (binary ? "two" : "one") +
                                                " tiles of as many rows, each in a slot of its own");
                // A lane wider than the L2's row is N consecutive rows (#941), of whole words: each operand's span.
                const std::uint32_t in = c.vector->in_cols ? c.vector->in_cols : c.k;
                if (c.k == 0 || (std::uint64_t(std::max(c.k, in)) * 4 > config_.row_bytes && config_.row_bytes % 4 != 0))
                    throw std::invalid_argument(at + ": a vector row of " + std::to_string(std::max(c.k, in)) +
                                                " words, in the L2's " + std::to_string(config_.row_bytes) + "-byte row");
                const std::uint32_t N = L2Action::lane_rows_of(in, 4, config_.row_bytes);
                for (const StreamerCommand::Operand* o : {&c.a, &c.b, &c.halo2})
                    if (o->lanes > 0 && o->span != N)
                        throw std::invalid_argument(at + ": an operand lane of " + std::to_string(in) + " words is " +
                                                    std::to_string(N) + " rows of the L2's " +
                                                    std::to_string(config_.row_bytes) + " bytes; the command reads " +
                                                    std::to_string(o->span));
                if (!c.first || !c.last || !c.result || open)
                    throw std::invalid_argument(at + ": a vector command is a chain of its own, with a result tile");
                if (c.result->slot >= config_.slots || c.result->slot == c.a.slot || (binary && c.result->slot == c.b.slot) ||
                    (both && c.result->slot == c.halo2.slot))
                    throw std::invalid_argument(at + ": its result in slot " + std::to_string(c.result->slot));
                continue;
            }
            const auto operand = [&](const StreamerCommand::Operand& o, std::uint32_t lanes, const char* side) {
                if (o.lanes == 0 || o.lanes > lanes)
                    throw std::invalid_argument(at + ": " + std::to_string(o.lanes) + " " + side + " lanes, the array has 1 to " +
                                                std::to_string(lanes));
                if (o.slot >= config_.slots)
                    throw std::invalid_argument(at + ": " + side + " in slot " + std::to_string(o.slot) + ", there are " +
                                                std::to_string(config_.slots));
                if (std::uint64_t(o.row) + o.rows_read() > config_.rows_per_slot)
                    throw std::invalid_argument(at + ": " + side + " rows " + std::to_string(o.row) + " to " +
                                                std::to_string(o.row + o.lanes - 1) + ", past the slot's " +
                                                std::to_string(config_.rows_per_slot));
            };
            operand(c.a, config_.a_lanes, "A");
            operand(c.b, config_.b_lanes, "B");
            if (c.a.span != 1 || c.b.span != 1)
                throw std::invalid_argument(at + ": an array command reads its operands in vectors, one an L2 row (span 1)");
            if (c.a.slot == c.b.slot) throw std::invalid_argument(at + ": A and B in one slot");
            if (c.a.repeat || c.b.repeat || c.halo2.repeat)
                throw std::invalid_argument(at + ": only an init repeats one row down its lanes (a bias row)");
            if (c.init.lanes > 0) {   // its accumulators' init: C's rows, a 32-bit word a column
                operand(c.init, config_.a_lanes, "the init's");
                if (!c.first) throw std::invalid_argument(at + ": an init on a command that does not open its chain");
                if (c.init.lanes != c.a.lanes)
                    throw std::invalid_argument(at + ": an init of " + std::to_string(c.init.lanes) + " rows for " +
                                                std::to_string(c.a.lanes) + " result rows");
                // An init row wider than the L2's row is N consecutive rows (#941), read in its clock.
                if (std::uint64_t(c.b.lanes) * 4 > config_.row_bytes && config_.row_bytes % 4 != 0)
                    throw std::invalid_argument(at + ": an init row of " + std::to_string(c.b.lanes) + " words, in the L2's " +
                                                std::to_string(config_.row_bytes) + "-byte row");
                if (c.init.span != L2Action::lane_rows_of(c.b.lanes, 4, config_.row_bytes))
                    throw std::invalid_argument(at + ": an init row of " + std::to_string(c.b.lanes) + " words is " +
                                                std::to_string(L2Action::lane_rows_of(c.b.lanes, 4, config_.row_bytes)) +
                                                " rows of the L2's " + std::to_string(config_.row_bytes) +
                                                " bytes; the command reads " + std::to_string(c.init.span));
                if (c.init.slot == c.a.slot || c.init.slot == c.b.slot || (c.result && c.init.slot == c.result->slot))
                    throw std::invalid_argument(at + ": the init in an operand's or the result's slot");
            }
            // Each lane's stream: one vector a tile, lane m's vector v in the slot's row `row` + v·D + m (one vector
            // an L2 row, l2_program.hpp), so its rows end at row + (nv − 1)·D + lanes.
            if (c.k == 0) throw std::invalid_argument(at + ": a command streams no elements");
            for (const auto& [o, side] : {std::pair{&c.a, 'A'}, std::pair{&c.b, 'B'}}) {
                const std::uint64_t bytes = std::uint64_t(std::min(c.k, lane_depth(config_, side))) * config_.element_bytes;
                if (bytes > config_.row_bytes)
                    throw std::invalid_argument(at + ": " + side + "'s vector of " + std::to_string(bytes) +
                                                " bytes, past the L2's " + std::to_string(config_.row_bytes) + "-byte row");
                const std::uint64_t end = std::uint64_t(o->row) + feed_rows(config_, side, c.k, o->lanes);
                if (end > config_.rows_per_slot)
                    throw std::invalid_argument(at + ": " + side + "'s " + std::to_string(vectors(config_, side, c.k)) +
                                                " vectors a lane end at row " + std::to_string(end - 1) +
                                                ", past the slot's " + std::to_string(config_.rows_per_slot));
            }
            if (c.result) {
                const StreamerCommand::Result& r = *c.result;
                if (!c.last) throw std::invalid_argument(at + ": a result tile on a command that does not end its chain");
                if (r.slot >= config_.slots)
                    throw std::invalid_argument(at + ": its result in slot " + std::to_string(r.slot) + ", there are " +
                                                std::to_string(config_.slots));
                if (r.slot == c.a.slot || r.slot == c.b.slot)
                    throw std::invalid_argument(at + ": its result in an operand's slot");
                if (!r.epilogue.bias.empty() && r.epilogue.bias.size() != c.b.lanes)
                    throw std::invalid_argument(at + ": a bias of " + std::to_string(r.epilogue.bias.size()) +
                                                " for " + std::to_string(c.b.lanes) + " columns");
            }
            if (c.first == open)
                throw std::invalid_argument(at + (open ? ": opens a chain inside the open one before it"
                                                       : ": continues a chain no command opened"));
            open = !c.last;
        }
        if (open) throw std::invalid_argument("cycle::Streamer " + name() + ": the last command leaves its chain open");
    }

    void fire(Cycle now, const StreamerCommand& c) {
        const std::uint32_t n = static_cast<std::uint32_t>(head_);
        const AflowFire f = gates(now, n, c);
        if (observer_) observer_->on_fire(f);
        note_causes(n, c, f);
        const std::uint32_t reads = std::max(c.a.lanes, c.b.lanes);
        std::vector<Pending> due;
        // An init's rows read first, one a clock; A's and B's then wait a lead of R clocks. Init row i loads
        // at now + 1 + i + D, enters the array's south row a clock later and climbs R - 1 - i rows: it is at
        // PE(i, j) by now + D + R + 1. A's element 0 reaches PE(i, j) at now + lead + D + 3 + i + j, so a lead
        // of R - 2 or more lands every init first, and R also keeps the init's reads clear of A's and B's
        // (two a clock, the read link's most), since an init has at most R rows.
        const std::uint32_t lead = lead_of(c);
        // A repeated row (a bias row, #759) is read once, by lane 0, and held: its other lanes load the same row.
        // An init row over N L2 rows (#941) reads them two a clock, the L2's rate (init_clock): row i loads by
        // now + 1 + (iN + N − 1) / 2 + D and climbs R − 1 − i rows, so with N = 4 each row is at its PEs by
        // now + D + R + 2 + i, before A's element 0 (lead ≥ R), and its reads end by the lead (lead_of).
        // A repeated row's copies come a clock a lane after its N rows are read.
        for (std::uint32_t m = 0; m < c.init.lanes; ++m) {
            const bool copy = c.init.repeat && m > 0;
            const std::uint32_t parts = copy ? 1 : c.init.span;
            for (std::uint32_t part = 0; part < parts; ++part) {
                const Cycle at = c.init.repeat ? now + 1 + (m == 0 ? part : c.init.span - 1) / init_rate(c) + m
                                               : init_clock(now, c, m * c.init.span + part);
                Pending p{at, 'I', m, n, c.init.slot, c.init.row + (c.init.repeat ? 0 : m * c.init.span) + part,
                          c.init.tile, m == 0 && part == 0, (c.init.repeat || m + 1 == c.init.lanes) && part + 1 == parts};
                p.copy = copy;
                p.part = part;
                p.parts = parts;
                due.push_back(p);
            }
        }
        // An array command's lanes read one vector a tile (above): lane m's vector v at now + 1 + lead + the schedule's
        // read clock, m·skew + v·D·stride (os: m + v d).
        // The L2's first read of an operand is lane 0's vector 0, its last lane h - 1's last vector, in time too.
        // A vector command's rows go whole to the vector buffer: one read a lane, a lane over N rows (#941) its N
        // rows on N clocks, so a side still reads a row a clock.
        const auto lane_reads = [&](const StreamerCommand::Operand& o, char side, std::uint64_t from) {
            if (o.lanes == 0) return;
            const std::uint32_t d = c.vector ? 1 : lane_depth(config_, side);
            const std::uint32_t nv = c.vector ? 1 : vectors(config_, side, c.k), N = o.span;
            for (std::uint32_t v = 0; v < nv; ++v)
                for (std::uint32_t m = 0; m < o.lanes; ++m)
                    for (std::uint32_t part = 0; part < N; ++part) {
                        const Cycle at = from + (c.vector ? std::uint64_t(m) * N + part : derivation().read_clock(side, m, v));
                        Pending p{at, side, m, n, o.slot, o.row + v * d + m * N + part, o.tile, m == 0 && v == 0 && part == 0,
                                  m + 1 == o.lanes && v + 1 == nv && part + 1 == N};
                        p.v = v;
                        p.part = part;
                        p.parts = N;
                        due.push_back(p);
                    }
        };
        if (c.pass) {   // no read: its lanes' held vectors start
            for (std::uint32_t m = 0; m < c.pass->lanes; ++m) a_.start(now, c.pass->first + m, n);
        } else if (c.stream) {   // its one row, for its lane, on its side's read port
            Pending p{now + 1, c.stream->side, c.stream->lane, n, c.a.slot, c.a.row, c.a.tile, true, true};
            due.push_back(p);
        } else {
            lane_reads(c.a, 'A', now + 1 + lead);
            lane_reads(c.b, 'B', now + 1 + lead);
        }
        // A box pass's second halo (lane C) reads after A's and B's: two reads a clock, as any command's,
        // since the Streamer reads on its schedule and its read link cannot take a third.
        lane_reads(c.halo2, 'C', now + 1 + std::uint64_t(reads) * c.a.span);
        // In clock order, after any of an earlier command's due in the same clock.
        for (Pending& p : due) {
            auto it = std::upper_bound(pending_.begin(), pending_.end(), p.at,
                                       [](Cycle at, const Pending& q) { return at < q.at; });
            pending_.insert(it, p);
        }
        for (const StreamerCommand::Operand* o : {&c.a, &c.b, &c.halo2, &c.init})
            if (o->lanes > 0 && !c.pass && --tokens_[o->slot]->feeds == 0) tokens_[o->slot].reset();   // its last Feed
        loads_left_[n] = static_cast<std::uint32_t>(due.size());   // a load a read (and a repeated init row's copy)
        records_[n].accepted = now;
        last_ = Last{now, timing(config_, derivation(), c).interval};
        if (c.last && !c.vector && !c.stream && !c.pass) {
            // Ends only grow (each command fires after the last one's interval, which covers its K), so a drain more
            // than the drain rule's reach behind this end (os: 2h - 2) can collide with nothing later.
            const std::int64_t e = end_of(now, c);
            std::erase_if(drains_, [&](const Drain& d) {
                return e - d.end > derivation().drain_reach(static_cast<std::uint32_t>(d.rows));
            });
            drains_.push_back(Drain{e, std::int64_t(c.a.lanes)});
            records_[n].phase = ((e & 1) != 0) != (std::int64_t(n) == config_.phase_flip);   // its results' (#891)
        }
        if (c.vector) {
            reserved_[0] += c.a.lanes;
            reserved_[1] += c.b.lanes;
            reserved_[2] += c.halo2.lanes;
        }
        if (c.result && !c.result->merge) held_[c.result->slot] = false;   // the ACQUIRE, as it starts
        if (c.result && c.result->merge) {                                 // its partial's token, spent
            staged_[c.result->slot].pop_front();
            staged_by_[c.result->slot].pop_front();
        }
        fired_ = now;
        buffer_at_.reset();
        pass_at_.reset();
        counters().accept();
        if (due.empty()) {   // a pass: nothing to load, done as it fires
            records_[n].completed = now;
            counters().complete();
        }
        ++head_;
    }

    void stream(Cycle now, L1LaneBuffers& lanes, std::vector<Link<L1Element>*>& out, bool& moved) {
        for (std::uint32_t m = 0; m < lanes.lanes(); ++m) {
            std::optional<L1Element> e = lanes.stream(now, m);
            if (!e) continue;
            if (observer_)
                observer_->on_stream(now, &lanes == &a_ ? AflowSide::A : AflowSide::B, m, e->k - lanes.k0(m),
                                     lanes.left(m) == 0);
            if (!out[m]->can_push(now))
                throw L1Fault(where(now) + ": the array did not take lane " + std::to_string(m) + "'s element " +
                              std::to_string(e->k) + " of command " + std::to_string(e->command) +
                              " (it takes one every clock)");
            out[m]->push(now, *e);
            moved = true;
        }
    }

    // Command `n`'s causes (Record::causes), from its gates `f`: taken before fire() changes the tokens they name.
    void note_causes(std::uint32_t n, const StreamerCommand& c, const AflowFire& f) {
        std::vector<Cause>& v = records_[n].causes;
        v.clear();
        const auto edge = [&](Cycle k) { return domain().edge(k); };
        const EventRef prev = n > 0 ? EventRef{EventRef::Unit::Streamer, 0, n - 1} : EventRef{};
        v.push_back({CauseKind::Order, Gate::Order, prev, edge(f.order)});
        v.push_back({CauseKind::Order, Gate::Interval, prev, edge(f.interval)});
        const auto operand = [&](Gate g, Cycle at, const StreamerCommand::Operand& o) {
            if (at == kAflowGateNone) return;
            const bool token = o.lanes > 0 && !c.pass;   // a pass reads no tile: its A gate is its held lanes
            v.push_back({CauseKind::Data, g, token ? tokens_[o.slot]->by : EventRef{}, edge(at)});
        };
        operand(Gate::A, f.a, c.a);
        operand(Gate::B, f.b, c.b);
        operand(Gate::Init, f.init, c.init);
        operand(Gate::Halo, f.halo, c.halo2);
        if (f.slot != kAflowGateNone)
            v.push_back(f.merge ? Cause{CauseKind::Data, Gate::Slot, staged_by_.at(c.result->slot).front(), edge(f.slot)}
                                : Cause{CauseKind::Credit, Gate::Slot, held_by_[c.result->slot], edge(f.slot)});
        // A pass's lanes, each its stream's vector: the stream is its data, as an operand's writer is (#1023 step 5).
        for (const std::uint32_t s : pass_fills_[n])
            v.push_back({CauseKind::Data, Gate::Lane, EventRef{EventRef::Unit::Streamer, 0, s},
                         edge(records_[s].completed.value_or(f.a))});
        if (f.drain != kAflowGateNone) v.push_back({CauseKind::Order, Gate::Drain, {}, edge(f.drain)});
        if (f.buffer != kAflowGateNone) v.push_back({CauseKind::Credit, Gate::Buffer, {}, edge(f.buffer)});
    }

    // Command `n`'s gates as it fires at `now` (array_observer.hpp's AflowFire): taken before fire() changes the state
    // they are read from (the previous command's interval and drain countdown, the operands' tokens, the staged merges).
    [[nodiscard]] AflowFire gates(Cycle now, std::uint32_t n, const StreamerCommand& c) const {
        AflowFire f;
        f.command = n;
        f.fired = now;
        f.order = fired_ ? *fired_ + 1 : 0;
        f.interval = last_ ? Cycle(std::max<std::int64_t>(
                                 0, std::int64_t(last_->accepted) + last_->interval + config_.interval_adjust))
                           : 0;
        const auto token = [&](const StreamerCommand::Operand& o) {
            return o.lanes == 0 || c.pass ? kAflowGateNone : tokens_[o.slot]->at;   // a pass reads no tile
        };
        f.a = c.pass ? *pass_at_ : token(c.a);   // a pass's A gate: its lanes held, as it reads no tile
        f.b = token(c.b);
        f.init = token(c.init);
        f.halo = token(c.halo2);
        if (c.result) {
            f.merge = c.result->merge;
            f.slot = f.merge ? staged_.at(c.result->slot).front() : held_at_[c.result->slot];
        }
        // The drain rule holds from the clock after the last one, before `now`, it did not: for each reduction still
        // draining, the largest colliding gap below this clock's (0 when none ever did).
        if (!c.vector && !c.stream && !c.pass && c.last) {
            const std::int64_t e = end_of(now, c);
            std::int64_t held = 0;
            for (const Drain& d : drains_) {
                // The largest colliding gap, adjusted, below this clock's gap: a multiple of the drain step up to its
                // reach (os: the largest even gap of 2..2h - 2).
                const std::int64_t step = derivation().drain_step();
                std::int64_t g = std::min(e - d.end - 1 + config_.drain_adjust,
                                          derivation().drain_reach(static_cast<std::uint32_t>(d.rows)));
                g -= g % step;
                if (g >= step) held = std::max(held, std::int64_t(now) - (e - d.end - (g - config_.drain_adjust)) + 1);
            }
            f.drain = Cycle(std::max<std::int64_t>(0, held));
        }
        if (c.vector || c.stream) f.buffer = *buffer_at_;   // a stream's gate is a free lane (#1001)
        return f;
    }

    // Room in the vector buffer for every row of `c`, beyond the rows already fired for.
    [[nodiscard]] bool vector_room(Cycle now, const StreamerCommand& c) {
        const auto room = [&](std::size_t side, std::uint32_t rows) {
            if (rows == 0) return true;
            if (!vector_out_[side]) return false;
            return vector_out_[side]->credits(now) >= std::size_t(reserved_[side]) + rows;
        };
        return room(0, c.a.lanes) && room(1, c.b.lanes) && room(2, c.halo2.lanes);
    }

    void clear() {
        staged_.clear();
        staged_by_.clear();
        held_at_.assign(config_.slots, 0);
        held_by_.assign(config_.slots, EventRef{});
        fired_.reset();
        buffer_at_.reset();
        pass_at_.reset();
        reserved_[0] = reserved_[1] = reserved_[2] = 0;
        a_ = L1LaneBuffers("A", config_.a_lanes, lane_depth(config_, 'A'));
        b_ = L1LaneBuffers("B", config_.b_lanes, lane_depth(config_, 'B'));
        tokens_.assign(config_.slots, std::nullopt);
        repeated_.clear();
        pending_.clear();
        assembling_.clear();
        awaited_.clear();
        loads_left_.assign(program_.size(), 0);
        records_.assign(program_.size(), Record{});
        issues_.clear();
        last_.reset();
        drains_.clear();
        held_ = initial_;
        head_ = 0;
        id_ = 0;
        rows_ = 0;
        max_round_trip_ = 0;
    }
    Config config_;
    StreamerProgram program_;
    L1LaneBuffers a_, b_;
    std::map<std::uint32_t, std::vector<std::uint8_t>> repeated_;   // by command: its repeated init row, held
    // A lane over N rows being loaded (#941), by (command, side, lane): its rows so far, in order.
    std::map<std::tuple<std::uint32_t, char, std::uint32_t>, std::vector<std::uint8_t>> assembling_;
    std::vector<std::optional<Token>> tokens_;   // by slot: its residency's token, while it admits a Feed
    std::deque<Pending> pending_;         // reads not yet issued, in clock order
    std::deque<Awaited> awaited_;         // reads issued, rows not yet loaded, in issue order
    std::vector<std::uint32_t> loads_left_;
    std::vector<Record> records_;
    std::vector<std::vector<std::uint32_t>> pass_fills_;   // by command: a pass's lanes' stream commands (fills_of)
    std::vector<Issue> issues_;
    std::optional<Last> last_;
    std::vector<Drain> drains_;   // the reductions whose results may still meet a later one's
    std::vector<bool> initial_, held_;   // by slot: the result slots' credits, at the start and now
    std::size_t head_ = 0;
    std::uint64_t id_ = 0;
    Cycle max_round_trip_ = 0;
    std::uint32_t rows_ = 0;                 // rows read (or copied) so far: the next row's number
    StreamerObserver* observer_ = nullptr;
    Link<L2RowRead>* reads_ = nullptr;
    Link<L2RowData>* data_ = nullptr;
    Link<SlotReady>* ready_ = nullptr;
    Link<SlotCredit>* credits_ = nullptr;
    Link<SlotCredit>* merge_staged_ = nullptr;       // the Combiner's: a merge's partial is staged
    Link<VectorRow>* vector_out_[3] = {nullptr, nullptr, nullptr};   // the L1 vector buffer's lanes A, B, C
    std::uint32_t reserved_[3] = {0, 0, 0};                         // rows fired for, not yet loaded into it
    // By slot: the merges' partials staged and not yet fired for, each as the clock it was staged (#879's slot gate).
    std::map<std::uint32_t, std::deque<Cycle>> staged_;
    std::map<std::uint32_t, std::deque<EventRef>> staged_by_;   // by slot, as staged_: each partial's writer
    // The gates' clocks, for the observer (#879): by slot, the credit's last return (0 for a credit held from the
    // start); the previous command's fire clock; the head's first clock with room in the vector buffer.
    std::vector<Cycle> held_at_;
    std::vector<EventRef> held_by_;   // by slot: the cause of the result credit it holds (none: held from the start)
    std::optional<Cycle> fired_, buffer_at_, pass_at_;
    std::vector<Link<L1Element>*> a_out_, b_out_;
    std::vector<Link<InitElement>*> init_out_;   // the array's south edge (step 2)
    bool takes_init_ = false;                    // a command streams an init: init_out_ must be connected
};

// A Streamer program and the L2's agree, and together they can run to the end (CodeRabbit, #593):
//   1. In each slot, the commands read the tiles the L2 program's Feeds name, in the same order and
//      with the same rows. The L2 frees a slot after its Feeds, so a command past them would find
//      the slot gone.
//   2. The schedule completes. Order within each slot is not enough: a command waits for both its
//      operands, so one that needs a tile whose Move is queued behind another slot's Release, which
//      waits for this very command, never fires. The check steps the protocol without time, as the
//      components execute it: the BlockMover's Moves and Writebacks in program order (a Move waits
//      for its slot's credit), the L2's Releases in program order (each waits for its residency's
//      consumers, and passes the slot's credit to its next producer), and the commands in order
//      (each waits for both operands' residencies, with a Feed left on each, and a producing one
//      for its result slot's credit). A slot's credit starts with its first producer's owner, as
//      the components' do (CodeRabbit, #595). Whatever cannot proceed when nothing else can is a
//      deadlock.
// The panel unit's commands (panel_program.hpp, step 5b) are a third queue, checked as the Streamer's are: each
// slot's panel Feeds against their reads, each command's results against the L2 program's panel Results, and the
// command stepped in order (it waits for its operand's residency with a panel Feed left, and for the credit of
// every slot it writes).
// An array command reads an operand's lanes' vectors, one an L2 row (step 1b): (nv − 1)·D + lanes rows, D the side's
// lane depth, `a_depth` (R) or `b_depth` (C); a depth of 0 reads a lane a row.
// Raises std::invalid_argument naming the slot and the first read that differs, or where each of
// the queues is stuck.
// `row_bytes`: the L2's row, so an array result row wider than it is N consecutive rows (#941); 0: one row a result row.
inline void check_feeds(const StreamerProgram& commands, const PanelProgram& panel, const L2Program& l2,
                        std::uint32_t a_depth = 0, std::uint32_t b_depth = 0, std::uint32_t row_bytes = 0) {
    using Read = std::pair<std::string, std::uint64_t>;   // the tile, its rows (wide: a count never wraps)
    std::map<std::uint32_t, std::vector<Read>> feeds, reads, panel_feeds, panel_reads;
    // Each Streamer Feed's producer: the Move that opened its residency, in the L2 program's order (none: a Result).
    std::map<std::uint32_t, const L2Action*> producer;
    std::map<std::uint32_t, std::vector<const L2Action*>> fed_from;
    for (const L2Action& a : l2) {
        if (a.kind == L2Action::Kind::Move) producer[a.slot] = &a;
        if (a.kind == L2Action::Kind::Result && !a.merge) producer[a.slot] = nullptr;
        if (a.kind == L2Action::Kind::Feed) {
            (a.unit == L2Action::Unit::Panel ? panel_feeds : feeds)[a.slot].push_back({a.tile.to_string(), a.rows});
            if (a.unit != L2Action::Unit::Panel) fed_from[a.slot].push_back(producer[a.slot]);
        }
    }
    struct ArrayRead {
        const StreamerCommand::Operand* o;
        std::uint32_t depth;
        char side;
        std::size_t index;   // its place among the slot's reads, so its Feed's
    };
    std::vector<ArrayRead> array_reads;
    for (const StreamerCommand& c : commands) {
        const auto rows = [&](const StreamerCommand::Operand& o, std::uint32_t d) {
            return c.vector || c.stream ? std::uint64_t(o.rows_read()) : L2Action::dense_l2_rows(o.lanes, c.k, d);
        };
        if (c.pass) continue;   // it reads no L2 row
        if (!c.vector && !c.stream) array_reads.push_back({&c.a, a_depth, 'A', reads[c.a.slot].size()});
        reads[c.a.slot].push_back({c.a.tile.to_string(), rows(c.a, a_depth)});
        if (c.b.lanes > 0) {   // a sum has no B
            if (!c.vector) array_reads.push_back({&c.b, b_depth, 'B', reads[c.b.slot].size()});
            reads[c.b.slot].push_back({c.b.tile.to_string(), rows(c.b, b_depth)});
        }
        if (c.halo2.lanes > 0) reads[c.halo2.slot].push_back({c.halo2.tile.to_string(), c.halo2.rows_read()});
        if (c.init.lanes > 0) reads[c.init.slot].push_back({c.init.tile.to_string(), c.init.rows_read()});
    }
    for (const PanelCommand& c : panel) panel_reads[c.in.slot].push_back({c.in.tile.to_string(), c.n});
    const auto agree = [](std::map<std::uint32_t, std::vector<Read>>& feeds, std::map<std::uint32_t, std::vector<Read>>& reads,
                          const std::string& who) {
    std::map<std::uint32_t, bool> slots;
    for (const auto& [s, v] : feeds) slots[s] = true;
    for (const auto& [s, v] : reads) slots[s] = true;
    for (const auto& [s, unused] : slots) {
        const std::vector<Read>& f = feeds[s];
        const std::vector<Read>& r = reads[s];
        const std::string slot = "check_feeds: slot " + std::to_string(s) + ": " + who;
        for (std::size_t i = 0; i < std::min(f.size(), r.size()); ++i) {
            if (f[i].first != r[i].first)
                throw std::invalid_argument(slot + "read " + std::to_string(i) + " is of " + r[i].first +
                                            " by the commands, of " + f[i].first + " by the L2 program's Feeds");
            if (f[i].second != r[i].second)
                throw std::invalid_argument(slot + "read " + std::to_string(i) + " of " + r[i].first + " is " +
                                            std::to_string(r[i].second) + " rows by the commands, " +
                                            std::to_string(f[i].second) + " by its Feed");
        }
        if (f.size() != r.size())
            throw std::invalid_argument(slot + "the commands read it " + std::to_string(r.size()) +
                                        " times, the L2 program's Feeds " + std::to_string(f.size()));
    }
    };
    agree(feeds, reads, "");
    agree(panel_feeds, panel_reads, "the panel unit's ");
    // The rows agree only if the layout does: a dense Move the array reads cuts its lanes into vectors of the side's
    // lane depth, or holds them a lane a row only when each is one vector (a Move cut at another depth can take as
    // many rows, and put each vector elsewhere). Each read is checked against its own Feed's residency.
    for (const ArrayRead& r : array_reads) {
        if (r.depth == 0) continue;
        const L2Action* m = fed_from[r.o->slot].at(r.index);
        if (!m || m->layout == L2Action::Layout::Strided) continue;
        const bool cut = m->vectors() > 1 || L2Action::dense_vectors(m->lane_elements(), r.depth) > 1;
        if (cut && m->vector != r.depth)
            throw std::invalid_argument("check_feeds: slot " + std::to_string(r.o->slot) + ": read " +
                                        std::to_string(r.index) + " of " + r.o->tile.to_string() + " is moved into L2 " +
                                        (m->vector ? "in vectors of " + std::to_string(m->vector) : std::string("a lane a row")) +
                                        ", and the array reads its " + r.side + " in vectors of " + std::to_string(r.depth));
    }

    // 2. Step the protocol to its end, or to where nothing can proceed.
    struct Residency {
        TileID tile;
        std::uint32_t feeds = 0, consumers = 0;   // Feeds left to admit, consumers left before the Release
        std::size_t producer = 0;                 // its producer's program index
        std::uint32_t panel_feeds = 0;            // the panel unit's Feeds left to admit (last: positional inits)
    };
    // Each BlockMover port's Moves and Writebacks, in order (#618: one L2 port per BlockMover), and
    // each Writeback's residency: the producer before it into its slot.
    std::map<std::uint32_t, std::vector<std::size_t>> mover;
    std::vector<std::size_t> releases;           // the program's indices, in order
    std::map<std::size_t, std::size_t> released;   // each Release's producer: the last before it into its slot
    std::map<std::size_t, std::size_t> merge_follows;   // each merge's partial: the producer before it
    std::map<std::size_t, Residency> of_move;    // each producer's residency, from the program
    std::map<std::size_t, std::size_t> reads_of; // each Writeback's producer
    std::map<std::uint32_t, std::size_t> last_move;
    std::map<std::uint32_t, std::vector<std::size_t>> results;   // by slot: its Results, in order
    std::map<std::uint32_t, std::vector<std::size_t>> panel_results;   // by slot: its panel Results, in order
    for (std::size_t i = 0; i < l2.size(); ++i) {
        const L2Action& a = l2[i];
        if (a.kind == L2Action::Kind::Result && a.merge && last_move.count(a.slot)) merge_follows[i] = last_move[a.slot];
        if (is_producer(a.kind)) {
            of_move[i] = Residency{a.tile, 0, 0, i};
            last_move[a.slot] = i;
        }
        if (a.kind == L2Action::Kind::Result)
            (a.unit == L2Action::Unit::Panel ? panel_results : results)[a.slot].push_back(i);
        if (a.kind == L2Action::Kind::Move || a.kind == L2Action::Kind::Writeback) mover[a.mover].push_back(i);
        if (a.kind == L2Action::Kind::Writeback && last_move.count(a.slot)) reads_of[i] = last_move[a.slot];
        if (a.kind == L2Action::Kind::Release) {
            releases.push_back(i);
            if (last_move.count(a.slot)) released[i] = last_move[a.slot];
        }
        if ((a.kind == L2Action::Kind::Feed || a.kind == L2Action::Kind::Writeback) && last_move.count(a.slot)) {
            ++of_move[last_move[a.slot]].consumers;
            if (a.kind == L2Action::Kind::Feed)
                ++(a.unit == L2Action::Unit::Panel ? of_move[last_move[a.slot]].panel_feeds : of_move[last_move[a.slot]].feeds);
        }
    }
    // Each producing command's Result: the n-th command producing into a slot is its n-th Result.
    std::vector<std::optional<std::size_t>> produces(commands.size());
    {
        std::map<std::uint32_t, std::size_t> n;
        for (std::size_t i = 0; i < commands.size(); ++i) {
            if (!commands[i].result) continue;
            const StreamerCommand::Result& res = *commands[i].result;
            const std::vector<std::size_t>& v = results[res.slot];
            const std::size_t at = n[res.slot]++;
            const std::string slot = "check_feeds: slot " + std::to_string(res.slot) + ": ";
            if (at >= v.size())
                throw std::invalid_argument(slot + "command " + std::to_string(i) + "'s result tile " +
                                            res.tile.to_string() + " has no Result in the L2 program");
            const L2Action& a = l2[v[at]];
            // A result row of w int32 takes N consecutive L2 rows when it is wider than one (#941): an array tile's w
            // is its B lanes, a vector tile's its k.
            // A pass's rows are its k elements at the array's operand width, one L2 row each (validate()).
            const std::uint32_t w = commands[i].vector ? commands[i].k : commands[i].b.lanes;
            const std::uint64_t want = std::uint64_t(commands[i].a.lanes) *
                                       (row_bytes == 0 || commands[i].pass ? 1 : L2Action::lane_rows_of(w, 4, row_bytes));
            if (!(a.tile == res.tile) || a.rows != want)
                throw std::invalid_argument(slot + "command " + std::to_string(i) + "'s result is " +
                                            res.tile.to_string() + ", " + std::to_string(want) +
                                            " rows; the L2 program's Result is " + a.tile.to_string() + ", " +
                                            std::to_string(a.rows) + " rows");
            if (a.merge != res.merge)
                throw std::invalid_argument(slot + "command " + std::to_string(i) + "'s result " +
                                            (res.merge ? "merges" : "overwrites") + ", the L2 program's Result " +
                                            (a.merge ? "merges" : "overwrites"));
            produces[i] = v[at];
        }
        for (const auto& [slot, v] : results)
            if (n[slot] != v.size())
                throw std::invalid_argument("check_feeds: slot " + std::to_string(slot) + ": the L2 program has " +
                                            std::to_string(v.size()) + " Results, the commands produce " +
                                            std::to_string(n[slot]));
    }
    // Each panel command's Results: its result's, then its pivot's, each the next panel Result into its slot.
    std::vector<std::pair<std::size_t, std::optional<std::size_t>>> panel_produces(panel.size());
    {
        std::map<std::uint32_t, std::size_t> n;
        const auto next = [&](std::size_t i, const PanelCommand::Tile& t, std::uint32_t rows, const char* what) {
            const std::vector<std::size_t>& v = panel_results[t.slot];
            const std::size_t at = n[t.slot]++;
            const std::string slot = "check_feeds: slot " + std::to_string(t.slot) + ": ";
            if (at >= v.size())
                throw std::invalid_argument(slot + "panel command " + std::to_string(i) + "'s " + what + " " +
                                            t.tile.to_string() + " has no panel Result in the L2 program");
            const L2Action& a = l2[v[at]];
            if (!(a.tile == t.tile) || a.rows != rows)
                throw std::invalid_argument(slot + "panel command " + std::to_string(i) + "'s " + what + " is " +
                                            t.tile.to_string() + ", " + std::to_string(rows) +
                                            " rows; the L2 program's panel Result is " + a.tile.to_string() + ", " +
                                            std::to_string(a.rows) + " rows");
            return v[at];
        };
        for (std::size_t i = 0; i < panel.size(); ++i) {
            panel_produces[i].first = next(i, panel[i].out, panel[i].n, "result");
            if (panel[i].pivot) panel_produces[i].second = next(i, *panel[i].pivot, panel[i].n, "pivot");
        }
        for (const auto& [slot, v] : panel_results)
            if (n[slot] != v.size())
                throw std::invalid_argument("check_feeds: slot " + std::to_string(slot) + ": the L2 program has " +
                                            std::to_string(v.size()) + " panel Results, the panel commands write " +
                                            std::to_string(n[slot]));
    }
    std::map<std::uint32_t, Residency> live;   // by slot
    // Each slot's credit: a BlockMover port's (its number), the Streamer's, or spent on a live residency.
    using Owner = std::int64_t;
    constexpr Owner kStreamer = -1, kSpent = -2, kPanel = -3;
    std::map<std::uint32_t, Owner> credit;
    // The owner a producer at program index `n` (or none) gets the credit as: its port, or the Streamer.
    const auto producer_owner = [&](std::optional<std::size_t> n) -> Owner {
        if (!n) return 0;
        if (l2[*n].kind == L2Action::Kind::Result) return l2[*n].unit == L2Action::Unit::Panel ? kPanel : kStreamer;
        return Owner(l2[*n].mover);
    };
    const auto next_producer = [&](std::uint32_t slot, std::size_t from) -> std::optional<std::size_t> {
        for (std::size_t n = from; n < l2.size(); ++n)
            if (l2[n].slot == slot && is_producer(l2[n].kind)) return n;
        return std::nullopt;
    };
    const auto owner = [&](std::uint32_t slot) {
        const auto it = credit.find(slot);
        if (it != credit.end()) return it->second;
        return credit[slot] = producer_owner(next_producer(slot, 0));
    };
    // The owner a Release at program index `i` passes its slot's credit to: the next producer's.
    const auto next_owner = [&](std::size_t i) { return producer_owner(next_producer(l2[i].slot, i + 1)); };
    std::map<std::uint32_t, std::size_t> m;   // by port: its next action
    std::size_t r = 0, c = 0, q = 0;
    for (bool progress = true; progress;) {
        progress = false;
        for (const auto& [port, queue] : mover) {   // each BlockMover port, in its own order
            std::size_t& at = m[port];
            while (at < queue.size()) {
                const L2Action& a = l2[queue[at]];
                if (a.kind == L2Action::Kind::Move) {
                    if (owner(a.slot) != Owner(port)) break;   // waits for the slot's credit
                    credit[a.slot] = kSpent;
                    live[a.slot] = of_move[queue[at]];
                } else {   // a Writeback: of its own residency, once its producer has filled the slot
                    const auto it = live.find(a.slot);
                    if (it == live.end() || !(it->second.tile == a.tile) ||
                        (reads_of.count(queue[at]) && it->second.producer != reads_of[queue[at]]))
                        break;
                    --it->second.consumers;
                }
                ++at;
                progress = true;
            }
        }
        while (r < releases.size()) {   // the L2's Releases
            const L2Action& a = l2[releases[r]];
            const auto it = live.find(a.slot);
            // Bound to the producer before it into its slot (the L2's rule): after a merge, the merge's.
            const auto by = released.find(releases[r]);
            if (it == live.end() || !(it->second.tile == a.tile) || it->second.consumers != 0 ||
                (by != released.end() && it->second.producer != by->second))
                break;
            live.erase(it);
            credit[a.slot] = next_owner(releases[r]);
            ++r;
            progress = true;
        }
        while (c < commands.size()) {   // the Streamer
            const StreamerCommand& k = commands[c];
            const auto ready = [&](const StreamerCommand::Operand& o) {
                const auto it = live.find(o.slot);
                return it != live.end() && it->second.tile == o.tile && it->second.feeds > 0;
            };
            if ((!k.pass && !ready(k.a)) || (k.b.lanes > 0 && !ready(k.b)) || (k.halo2.lanes > 0 && !ready(k.halo2)) ||
                (k.init.lanes > 0 && !ready(k.init)))
                break;
            if (k.result && !k.result->merge && owner(k.result->slot) != kStreamer) break;   // its result slot's credit
            // A merge fires only once its partial is staged (combiner.hpp): the slot holds the residency the
            // merge follows, every consumer of it done. Checked before the command takes its operands.
            if (k.result && k.result->merge) {
                const auto it = live.find(k.result->slot);
                const auto follows = merge_follows.find(*produces[c]);
                if (it == live.end() || !(it->second.tile == k.result->tile) || it->second.consumers != 0 ||
                    (follows != merge_follows.end() && it->second.producer != follows->second))
                    break;
            }
            for (const StreamerCommand::Operand* o : {&k.a, &k.b, &k.halo2, &k.init}) {
                if (o->lanes == 0 || k.pass) continue;
                --live[o->slot].feeds;
                --live[o->slot].consumers;
            }
            if (k.result) {   // its Result's residency: a merge's goes on, in the tile the slot holds
                if (k.result->merge) {
                    const auto it = live.find(k.result->slot);
                    const std::uint32_t consumers = of_move[*produces[c]].consumers, feeds = of_move[*produces[c]].feeds;
                    it->second.consumers = consumers;
                    it->second.feeds = feeds;
                    it->second.panel_feeds = of_move[*produces[c]].panel_feeds;
                    it->second.producer = *produces[c];
                } else {
                    credit[k.result->slot] = kSpent;
                    live[k.result->slot] = of_move[*produces[c]];
                }
            }
            ++c;
            progress = true;
        }
        while (q < panel.size()) {   // the panel unit
            const PanelCommand& k = panel[q];
            const auto it = live.find(k.in.slot);
            if (it == live.end() || !(it->second.tile == k.in.tile) || it->second.panel_feeds == 0) break;
            if (owner(k.out.slot) != kPanel || (k.pivot && owner(k.pivot->slot) != kPanel)) break;
            --it->second.panel_feeds;
            --it->second.consumers;
            credit[k.out.slot] = kSpent;
            live[k.out.slot] = of_move[panel_produces[q].first];
            if (k.pivot) {
                credit[k.pivot->slot] = kSpent;
                live[k.pivot->slot] = of_move[*panel_produces[q].second];
            }
            ++q;
            progress = true;
        }
    }
    bool movers_done = true;
    for (const auto& [port, queue] : mover) movers_done = movers_done && m[port] == queue.size();
    if (c < commands.size() || q < panel.size() || !movers_done || r < releases.size()) {
        const auto at = [&](const std::vector<std::size_t>& v, std::size_t i) {
            if (i == v.size()) return std::string("done");
            const L2Action& a = l2[v[i]];
            return "action " + std::to_string(v[i]) + " (" + to_string(a.kind) + " " + a.tile.to_string() +
                   " in slot " + std::to_string(a.slot) + ")";
        };
        std::string movers;
        for (const auto& [port, queue] : mover)
            movers += (movers.empty() ? "" : ", ") +
                      (mover.size() == 1 ? std::string("the BlockMover at ")
                                         : "BlockMover port " + std::to_string(port) + " at ") +
                      at(queue, m[port]);
        if (movers.empty()) movers = "the BlockMover at done";
        throw std::invalid_argument(
            "check_feeds: the schedule cannot complete: the Streamer waits at " +
            (c == commands.size() ? std::string("its end")
                                  : "command " + std::to_string(c) + " (A " + commands[c].a.tile.to_string() + ", B " +
                                        commands[c].b.tile.to_string() + ")") +
            (panel.empty() ? std::string("")
                           : q == panel.size() ? std::string(", the panel unit at its end")
                                               : ", the panel unit at command " + std::to_string(q) + " (" +
                                                     to_string(panel[q].op) + " of " + panel[q].in.tile.to_string() + ")") +
            ", " + movers + ", the L2's Releases at " + at(releases, r));
    }
}

inline void check_feeds(const StreamerProgram& commands, const L2Program& l2, std::uint32_t a_depth = 0,
                        std::uint32_t b_depth = 0) {
    check_feeds(commands, PanelProgram{}, l2, a_depth, b_depth);
}

}  // namespace sw::kpu::cycle
