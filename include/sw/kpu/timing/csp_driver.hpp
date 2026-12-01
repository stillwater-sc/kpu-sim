// ============================================================================
// include/sw/kpu/timing/csp_driver.hpp
// L-CA from the CSP program (docs/plans/csp-program-tile-sequencing.md §3.4, step 2; from the
// structured program, docs/plans/csp-language.md step 1c.2).
//
// The cycle-level executor used to run a ScheduleResult from a hand-written generator -- a
// second source of tile sequencing beside the CSP program. The driver removes it: each process
// of the CSP program gets its own actions, in program order, and the executor's own semantics
// are then CSP -- a process takes its next action when its input is present (tag CAM) and its
// output has a credit, a Load decomposes into DRAM bursts as it begins, a Call runs on the
// compute fabric for its tile function's MAC time.
//
// The actions come from either form of the program:
//   - the TRACE (a CspProgram): the flat action list, for small programs and the record;
//   - the STREAM (lang::ActionStream): pulled from the structured program as it runs, never
//     unrolled. The driver hands the executor actions while its backlog (actions handed over
//     and not yet taken) is under a window, so what it holds is bounded by the window, not by
//     the program. Nothing needs lookahead: an L3 entry is retired by the program's Release.
//
//   dma   Load  -> schedule_load   on the dma process's lanes (the device's DMA engines; which
//                                  lane is the executor's binding), in program order: a Load is
//                                  handed over only once the one before it holds its L3 credit,
//                                  so credits are taken in the program's order (no
//                                  hold-and-wait). The entry is l3_held: Moves out of it do not
//                                  consume it.
//         Store -> schedule_store  (the BlockMover ejects into the engine's store buffer, the
//                                  engine writes DRAM -- the executor's push-only store)
//   bm    Move  -> schedule_move;  Writeback -> schedule_writeback
//   str   Feed  -> schedule_feed;  Drain -> schedule_drain
//   cf    Call  -> gemm: schedule_matmul_compute; the unfused epilogue (add, an activation):
//                  schedule_functional_compute, with L0's element functions (values computed
//                  at completion)
//   a tile context (csp-language.md step 3): a Drain's stages (fabric, combiner) and a
//                  Writeback's (bm.egress) ride the move -- schedule_drain/schedule_writeback
//                  with stages, timed on the site's vector unit (movers.vector)
//   Release     -> schedule_release: the BlockMover retires a loaded residency's entry after the
//                  Moves the program issued before the Release. A result's residency (opened by
//                  a Writeback) left L3 with its Store's ejection; its Release orders the tile's
//                  later Moves after that ejection.
//   Inherit     -> seed_l3: the tile's bytes enter an L3 entry with a credit and no DMA, l3_held
//                  like a Load's (step 4d: the operator before left it resident)
//   Retain      -> nothing: the entry keeps its credit past the program's end. The result reads
//                  a retained tile from L3, since DRAM need not have it.
//   Placement (l3-placement-at-lb.md step 6): every action carries its residency's L3 slot, the
//                  walker's. The Load, Writeback or Inherit that opens a residency takes that
//                  slot's credit -- it waits until the tile placed there before has left L3 --
//                  and the entry lives in that slot. No L-CA process picks an L3 slot of its own.
//   L2 staging (docs/plans/l2-reuse-and-fabric-pipeline-view.md step 3; #399): the staging Move
//                  takes the L2 slot the program placed the copy in, at its turn in that slot
//                  (as a Load takes its L3 slot), and the copy lives there. A staged Feed reads
//                  it and leaves it (l2_held). The L2Release -> schedule_l2_release: the entry
//                  is retired, its L2 credit and slot returned, once the tile's Feeds before it
//                  have completed. The program's slots are the L2 CAM's first `l2`; an unstaged
//                  copy takes one of the rest.
//   L2 accumulators (#429, #430): a Call of MATMUL_MERGE -> schedule_matmul_compute with
//                  `partial` (from zero, after the tile's earlier drains have landed); its Drain
//                  -> schedule_merge, the Combiner's overwrite (the slot taken at its turn, as a
//                  staging Move takes one) or accumulate (a read-modify-write of the slot's
//                  entry, in the tile's number system). The store's Writeback reads the slot and
//                  leaves it (l2_held), and the L2Release retires it once the merges have landed
//                  and the Writeback has read it.
//
// This step runs matmul and the linear operator: operands A, B and C, vector operands (a
// bias), gemm with alpha 1, and the epilogue fused or not. Any other operand -- a vector, or a
// matrix an accumulator is initialised from (a bias matrix D) -- is named MatrixID::A with
// tk = 1 + its index among them (the executor has no fourth matrix, and a CSP tile's tk is
// otherwise 0).
//
// An accumulator's init (`acc Y in fabric init X`, #406 step 2): X's Feed carries `seeds = Y`,
// and Y's first Call names X as its MatMulComputeSpec::init, so the call waits for that feed
// and starts from its values (a bias row broadcast down the rows) instead of zero -- one more
// edge stream, as at L-B and L-T1. C enters DRAM from the inputs when the program first Loads a
// C tile that no Store wrote before (C inout: accumulate onto it); an output C no Store wrote
// still reads as zeros. A Writeback or Store into a residency a Load opened is
// in place (l3_held): the residency keeps its slot until its Release. LU at L-CA needs its
// kernels as functional computes; that is a later increment.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/csp/csp_program.hpp>
#include <sw/kpu/program/csp/lang/walk.hpp>
#include <sw/kpu/timing/concurrent_timing_executor.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::timing {

class CspDriver {
public:
    // One protocol event of the run, named by the program's tile (#285: L-CA's step). Kept only
    // when keep_events(true): a run of any size otherwise holds none of them past its end.
    struct ProtocolEvent {
        // The cycle it happened. The executor stamps a COMPLETE event with its transfer's start
        // and its duration (a Chrome-trace span); here it is the cycle the transfer ended,
        // cycle - duration its start.
        Cycle cycle = 0;
        EventType type = EventType::DMA_LOAD_START;
        std::string component;                      // "DMA[0]", "BlockMover[1]", ...
        std::uint32_t component_id = 0;             // the unit's index among its kind
        std::optional<program::TileCoord> tile;     // none for a memory controller's events
        std::optional<std::uint32_t> slot;          // the buffer slot, when the event names one
        Cycle duration = 0;
        std::string detail;
    };

    struct Result {
        bool completed = false;
        bool livelock = false;
        Cycle cycles = 0;
        std::size_t dram_loads = 0;         // DMA_LOAD_COMPLETE events: DRAM reads of whole tiles
        std::size_t dram_stores = 0;
        std::size_t actions = 0;            // the program's actions handed to the executor
        std::uint64_t dram_bytes = 0;       // bytes the program's Loads and Stores move
        Cycle cf_busy = 0;                  // compute-tile busy cycles, epilogue included
        ConcurrentTimingExecutor::VectorStats ve;   // tile-context time by site
        std::size_t peak_held = 0;          // most actions the driver and executor held at once
        std::size_t staged_feeds = 0;       // Feeds that read an L2-staged copy
        std::uint64_t merges = 0;           // Drains the Combiner merged into an L2 partial (#429)
        std::uint64_t merge_accumulates = 0;    //   of them, read-modify-writes
        // The banked L2 (#401): its row accesses and the clocks rows waited for a bank, by client
        // (BlockMover, Streamer, drain, Combiner) and by bank. Absent: L2 is pooled.
        std::optional<L2Banks::Stats> l2_banks;
        // With keep_events(true) and a banked L2: each L2 transfer's booking, its rows' clocks,
        // with the program's name for its tile.
        struct L2Booking {
            program::TileCoord tile;
            L2Banks::Booking booking;
        };
        std::vector<L2Booking> l2_bookings;
        // Each staged copy's L2 slot as L-CA executed it: (tile, slot), in claim order (#399).
        std::vector<std::pair<program::TileCoord, std::uint32_t>> l2_placement;
        // Each residency's L3 slot as L-CA executed it: (tile, slot), in the order the slots were
        // claimed -- each slot's tiles in the order they held it (l3-placement-at-lb.md step 6).
        std::vector<std::pair<program::TileCoord, std::uint32_t>> l3_placement;
        program::TileProgram values;        // the source program's operands, as DRAM holds them
        // With keep_events(true): every protocol event, in cycle order (each cycle's in the order
        // the executor logged them). Kept for a run that did not complete too: it shows where.
        std::vector<ProtocolEvent> events;
        // With keep_events(true): each action as the driver handed it to its process, in program
        // order -- what the protocol events are matched to (csp_records.hpp, #425's bubbles).
        struct Handover {
            std::size_t action = 0;                 // its index in program order
            program::csp::Action::Kind kind = program::csp::Action::Kind::Call;
            program::TileCoord tile;
            Cycle at = 0;                           // the cycle the driver handed it over
        };
        std::vector<Handover> handovers;
    };

    void keep_events(bool keep) { keep_events_ = keep; }

    // window = 0: hand over the whole program at once (the trace's default, as step 2 did).
    static constexpr std::size_t kWholeProgram = 0;

    // The trace form: its operands carry the values.
    CspDriver(ConcurrentTimingExecutor& exec, const program::csp::CspProgram& p,
              std::size_t window = kWholeProgram)
        : exec_(exec), trace_(&p), inputs_(p.source), window_(window) {
        for (const auto& op : p.source.ops())
            // A context's recorded stages (BLOCK_CONVERT, REQUANT) ride their drain or writeback,
            // and the L2 transactions record placement: none is a call.
            if (op.kind != program::TileOpKind::Feed && op.kind != program::TileOpKind::Drain &&
                op.kind != program::TileOpKind::AccInit && op.kind != program::TileOpKind::BlockConvert &&
                op.kind != program::TileOpKind::Requant && op.kind != program::TileOpKind::RequantChannels &&
                op.kind != program::TileOpKind::MergeInit &&
                !program::is_l3(op.kind) && !program::is_l2(op.kind))
                check_call(op);
        check_machine(p.channel(program::csp::Chan::L3).capacity, p.l2_slots);
    }

    // The structured form: actions pulled from the program's stream; `inputs` supplies the
    // values of the operands it declares (the stream allocates none).
    CspDriver(ConcurrentTimingExecutor& exec, program::csp::lang::ActionStream& s,
              const program::TileProgram& inputs, std::size_t window = 256)
        : exec_(exec), stream_(&s), inputs_(inputs), window_(window) {
        const auto& declared = s.operands();
        for (const auto& name : declared.operand_order()) {
            if (!inputs.has_operand(name))
                throw std::invalid_argument("CspDriver: the program declares '" + name +
                                            "'; the inputs do not supply it");
            const auto& d = declared.operand(name);
            const auto& v = inputs.operand(name);
            if (d.rows != v.rows || d.cols != v.cols || d.tile_rows != v.tile_rows || d.tile_cols != v.tile_cols)
                throw std::invalid_argument("CspDriver: the inputs' '" + name + "' is not the shape the program declares");
            // The number system picks the gemm's MAC: an fp32 input to an int8 program would
            // silently compute in fp32.
            if (d.type != v.type)
                throw std::invalid_argument("CspDriver: the inputs' '" + name + "' is " + v.type +
                                            "; the program declares " + d.type);
            // The accumulator's number system picks the MAC and the scale's source (#427).
            if (d.acc_type() != v.acc_type())
                throw std::invalid_argument("CspDriver: the inputs' '" + name + "' accumulates in " + v.acc_type() +
                                            "; the program declares " + d.acc_type());
        }
        check_machine(s.capacity(), s.l2_slots());
    }

    Result run() {
        exec_.reset();
        // The executor is the caller's: its L2 log mode is restored however the run ends.
        struct LogMode {
            ConcurrentTimingExecutor& e;
            bool was;
            ~LogMode() { e.keep_l2_log(was); }
        } log_mode{exec_, exec_.keeps_l2_log()};
        exec_.keep_l2_log(keep_events_);
        exec_.l2_tag_cam().set_placed_slots(static_cast<std::uint32_t>(l2_));   // the program's L2 slots
        // DRAM holds every input tile; the program's loads read them.
        for (const auto& name : inputs_.operand_order()) {
            if (name == "C") continue;
            const auto& t = inputs_.operand(name);
            for (program::Dim ti = 0; ti < t.n_tile_rows(); ++ti)
                for (program::Dim tj = 0; tj < t.n_tile_cols(); ++tj)
                    exec_.set_tile_payload(id(name, ti, tj), payload(t, ti, tj));
        }
        next_ = 0;
        loads_.clear();
        loaded_.clear();
        dram_bytes_ = 0;
        seq_ = 0;
        staged_feeds_ = 0;
        retained_.clear();
        inits_.clear();
        stored_.clear();
        coord_.clear();
        handovers_.clear();
        pulled_ = 0;
        open_.clear();
        slot_turns_.clear();
        l2_turns_.clear();
        staged_.clear();
        result_slot_.clear();

        Result r;
        const Cycle max = exec_.config().max_cycles;
        std::size_t seen = 0;
        bool ended = false;
        bool waiting = false;           // a handed-over Load has not yet taken its credit
        TileID waiting_for{};
        auto done = [&] { return ended && loads_.empty() && !waiting && exec_.is_complete(); };
        while (exec_.current_cycle() < max) {
            // Pull the program's next actions while the backlog is under the window. Every
            // action's inputs come earlier in program order, so they are already handed over.
            while (!ended && (window_ == kWholeProgram || exec_.backlog() + loads_.size() < window_)) {
                if (!pull()) ended = true;
                else ++r.actions;
            }
            r.peak_held = std::max(r.peak_held, exec_.backlog() + loads_.size());
            // The dma process, in order: hand over the next Load once the last holds its credit.
            const auto& ev = exec_.events();
            for (; seen < ev.size(); ++seen)
                if (waiting && ev[seen].type == EventType::CREDIT_ACQUIRED &&
                    ev[seen].component_name.rfind("DMA", 0) == 0 && ev[seen].tile_id == waiting_for)
                    waiting = false;
            if (!waiting && !loads_.empty()) {
                const TileDescriptor l = loads_.front();
                loads_.pop_front();
                exec_.schedule_load(l);     // the engine (a lane of the dma process): the executor's
                waiting = true;
                waiting_for = l.tile_id;
            }
            if (done()) break;
            exec_.step();
            if (exec_.livelock_detected()) { r.livelock = true; break; }
        }
        r.cycles = exec_.current_cycle();
        r.completed = done();
        if (keep_events_) r.handovers = std::move(handovers_);
        if (keep_events_) {
            const auto& ev = exec_.events();
            r.events.reserve(ev.size());
            for (const auto& e : ev) {
                ProtocolEvent p;
                p.cycle = e.cycle + e.duration;
                p.type = e.type;
                p.component = e.component_name;
                p.component_id = e.component_id;
                // A memory controller's events name a bank, not a tile.
                if (e.type != EventType::MC_ACCESS_TYPE && e.type != EventType::MC_BANK_CONFLICT)
                    if (const auto c = coord_.find(e.tile_id); c != coord_.end()) p.tile = c->second;
                if (e.has_slot) p.slot = e.slot_id;
                p.duration = e.duration;
                p.detail = e.detail;
                r.events.push_back(std::move(p));
            }
            std::stable_sort(r.events.begin(), r.events.end(),
                             [](const ProtocolEvent& a, const ProtocolEvent& b) { return a.cycle < b.cycle; });
        }
        for (const auto& e : exec_.events()) {
            r.dram_loads += e.type == EventType::DMA_LOAD_COMPLETE;
            r.dram_stores += e.type == EventType::DMA_STORE_COMPLETE;
        }
        r.dram_bytes = dram_bytes_;
        r.staged_feeds = staged_feeds_;
        r.merges = exec_.merges();
        r.merge_accumulates = exec_.merge_accumulates();
        if (const L2Banks* b = exec_.l2_banks()) {
            r.l2_banks = b->stats();
            if (keep_events_)
                for (const auto& bk : b->log()) {
                    const auto c = coord_.find(bk.tile);
                    if (c != coord_.end()) r.l2_bookings.push_back({c->second, bk});
                }
        }
        for (const auto& [slot, tile] : exec_.l3_tile_tag_cam(0).claim_log())
            r.l3_placement.emplace_back(coord_.at(tile), slot);
        // Every placed L2 slot is FREE once the program has run: each copy's L2Release returned it.
        if (r.completed)
            if (const SlotPool* pool = exec_.l2_tag_cam().slot_pool(); pool && !pool->all_free())
                throw SlotFault("CspDriver: " + std::to_string(pool->size() - pool->free_count()) + " of the program's " +
                                std::to_string(pool->size()) + " L2 slots are still held at the end of the run");
        for (const auto& [slot, tile] : exec_.l2_tag_cam().claim_log())
            r.l2_placement.emplace_back(coord_.at(tile), slot);
        for (std::size_t t = 0; t < exec_.config().num_compute_tiles; ++t) r.cf_busy += exec_.compute_tile_busy_cycles(t);
        r.ve = exec_.vector_stats();
        // Every operand as DRAM holds it -- inputs included, so a level that wrote an input is
        // caught by the comparison. A tile nothing ever put in DRAM (an output the program
        // did not store) reads as zeros, which the comparison then reports.
        r.values = inputs_;
        if (r.completed)
            for (const auto& name : r.values.operand_order()) {
                auto& t = r.values.operand(name);
                for (program::Dim ti = 0; ti < t.n_tile_rows(); ++ti)
                    for (program::Dim tj = 0; tj < t.n_tile_cols(); ++tj) {
                        const TileID tid = id(name, ti, tj);
                        const bool present = exec_.has_tile_payload_at(MemoryLevel::DRAM, tid);
                        std::size_t n = 0;
                        for (program::Dim row = t.row_begin(ti); row < t.row_end(ti); ++row)
                            for (program::Dim col = t.col_begin(tj); col < t.col_end(tj); ++col)
                                t.set_word(row, col, present ? word_at(exec_.tile_payload_at(MemoryLevel::DRAM, tid), n++)
                                                             : 0u);
                    }
            }
        // A retained tile's bytes are in its L3 entry; DRAM need not have them.
        if (r.completed)
            for (const program::TileCoord& c : retained_) {
                auto& t = r.values.operand(c.operand);
                const TilePayload& v = exec_.tile_payload_at(MemoryLevel::L3, id(c));
                std::size_t n = 0;
                for (program::Dim row = t.row_begin(c.ti); row < t.row_end(c.ti); ++row)
                    for (program::Dim col = t.col_begin(c.tj); col < t.col_end(c.tj); ++col)
                        t.set_word(row, col, word_at(v, n++));
            }
        return r;
    }

private:
    ConcurrentTimingExecutor& exec_;
    const program::csp::CspProgram* trace_ = nullptr;
    program::csp::lang::ActionStream* stream_ = nullptr;
    const program::TileProgram& inputs_;
    std::size_t window_;
    bool keep_events_ = false;
    std::vector<Result::Handover> handovers_;    // with keep_events_: each action, as handed over
    std::size_t pulled_ = 0;                     // actions pulled, in program order
    std::map<std::string, Address> base_;
    std::size_t next_ = 0;                      // the trace's next action
    std::deque<TileDescriptor> loads_;          // the dma process's Loads not yet handed over
    std::set<TileID> loaded_;                   // tiles whose open residency a Load opened
    std::map<TileID, program::TileCoord> coord_;    // each executor tile's program tile
    std::set<TileID> open_;                         // tiles with an open residency (placement)
    std::map<std::uint32_t, std::uint32_t> slot_turns_;   // L3 slot -> residencies opened in it
    std::size_t l2_ = 0;                                  // the program's L2 slots (`l2 = N`)
    std::map<std::uint32_t, std::uint32_t> l2_turns_;     // L2 slot -> stagings opened in it
    std::set<TileID> staged_;                             // tiles with an open staging
    std::map<TileID, std::pair<std::uint32_t, std::uint32_t>> result_slot_;   // a result -> its call's (slot, turn)
    std::map<std::string, std::size_t> tagged_tk_;   // an operand other than A, B, C -> its tk tag
    std::uint64_t dram_bytes_ = 0;
    std::uint64_t seq_ = 0;                          // program order of the actions handed over
    std::size_t staged_feeds_ = 0;
    std::vector<program::TileCoord> retained_;       // tiles the program retained, in L3 at the end
    std::map<std::string, TileID> inits_;            // accumulator -> its init's fed tile, until its first Call
    std::set<TileID> stored_;                        // C tiles a Store has written to DRAM
    std::map<TileID, std::uint64_t> loads_pulled_;   // each tile's Loads and Inherits, in program order

    void check_machine(std::size_t l3, std::size_t l2) {
        // The program's L2 slots are the L2 CAM's first `l2`. Every copy is placed (an unplaced
        // Move is refused), so the program may use every slot the machine has.
        l2_ = l2;
        if (l2 > exec_.l2_tag_cam().capacity())
            throw std::invalid_argument("CspDriver: the program stages into " + std::to_string(l2) +
                                        " L2 slots; the machine's L2 holds " +
                                        std::to_string(exec_.l2_tag_cam().capacity()));
        // csp_level_supported admits an operand other than A, B and C only as a vector or as an
        // accumulator's init; both are tagged.
        for (const auto& name : inputs_.operand_order()) {
            const auto& t = inputs_.operand(name);
            if ((t.cols == 1 && t.tile_cols == 1) || (name != "A" && name != "B" && name != "C"))
                tagged_tk_[name] = 1 + tagged_tk_.size();
        }
        // The program's channel capacities are its target's (decision Q2): a program that needs
        // more L3 than the machine has, or was written for an unbounded one, is not this
        // machine's program. A .csp program is bound to one flat L3: a machine with several takes a program bound to a mesh.
        if (exec_.l3_tiles() != 1)
            throw std::invalid_argument("CspDriver: the machine has " + std::to_string(exec_.l3_tiles()) +
                                        " L3 tiles; a program bound to the flat machine addresses one (a program bound to a mesh distributes)");
        if (l3 == 0 || l3 > exec_.config().l3_buffer_count)
            throw std::invalid_argument("CspDriver: the program was written for an L3 of " +
                                        (l3 ? std::to_string(l3) + " tiles" : std::string("unbounded size")) +
                                        "; the machine's holds " + std::to_string(exec_.config().l3_buffer_count));
        // DRAM layout: each operand's tiles row-major, operands one after another.
        Address base = 0x100000;
        for (const auto& name : inputs_.operand_order()) {
            const auto& t = inputs_.operand(name);
            base_[name] = base;
            const Address bytes = static_cast<Address>(t.rows) * t.cols * 4;
            base = (base + bytes + 0xFFFF) & ~Address{0xFFFF};
        }
    }

    static void check_call(const program::TileOp& op) {
        if (op.kind == program::TileOpKind::BiasAdd || op.kind == program::TileOpKind::Activation) return;
        if (op.kind != program::TileOpKind::MatMulAccum && op.kind != program::TileOpKind::MatMulMerge)
            throw std::invalid_argument(std::string("CspDriver: L0 op ") + program::to_string(op.kind) +
                                        ": L-CA runs matmul and the linear operator in this step");
        if (op.alpha != 1.0f)
            throw std::invalid_argument("CspDriver: gemm with alpha " + std::to_string(op.alpha) +
                                        ": the fabric's matmul computes alpha 1 in this step");
    }

    // The program's next action, handed to its process. false: the program has ended.
    bool pull() {
        using program::csp::Action;
        Action a;
        std::optional<program::TileOp> op;
        if (trace_) {
            if (next_ == trace_->actions.size()) return false;
            a = trace_->actions[next_++];
            if (a.kind == Action::Kind::Call) op = trace_->source.ops().at(a.l0_op);
        } else {
            auto e = stream_->next();
            if (!e) return false;
            a = e->action;
            op = std::move(e->op);
            if (a.kind == Action::Kind::Call) {
                if (!op) throw std::logic_error("CspDriver: the stream's Call carries no tile function");
                check_call(*op);
            }
        }
        // Every L2 copy the walker places runs in its slot (slot-credits-at-lca.md §4, step 3): an
        // operand's copy as a one-Feed staging (Move, Feed, L2Release), a result's in the slot its
        // opening call takes (Call, Drain, Writeback, L2Release).
        if (keep_events_) handovers_.push_back({pulled_, a.kind, a.tile, exec_.current_cycle()});
        ++pulled_;
        TileDescriptor d = descriptor(a.tile);
        d.program_seq = ++seq_;
        coord_.emplace(d.tile_id, a.tile);
        // The walker's L3 placement (l3-placement-at-lb.md step 6): the Load, Writeback or Inherit
        // that opens the residency takes this slot's credit, and the entry lives there.
        if (a.place) d.l3_slot = static_cast<std::int32_t>(a.place->slot);
        // The action that opens a residency takes the slot at its turn: after every residency
        // the program placed there before it (a Load that runs ahead waits for its turn).
        const bool opens = a.place && (a.kind == Action::Kind::Load || a.kind == Action::Kind::Inherit ||
                                       (a.kind == Action::Kind::Writeback && !open_.count(d.tile_id)));
        if (opens) {
            d.l3_slot_turn = slot_turns_[a.place->slot]++;
            open_.insert(d.tile_id);
        }
        if (a.kind == Action::Kind::Release) open_.erase(d.tile_id);
        if (a.kind == Action::Kind::Load || a.kind == Action::Kind::Inherit) ++loads_pulled_[d.tile_id];
        switch (a.kind) {
            case Action::Kind::Load:
                // An inout C: DRAM holds this run's input until a Store writes the tile (the
                // executor's reset keeps DRAM, so a reused executor may hold another run's C).
                if (a.tile.operand == "C" && !stored_.count(d.tile_id))
                    exec_.set_tile_payload(d.tile_id, payload(inputs_.operand("C"), a.tile.ti, a.tile.tj));
                d.l3_held = true;
                loaded_.insert(d.tile_id);
                loads_.push_back(d);
                dram_bytes_ += d.size_bytes;
                break;
            case Action::Kind::Move:
                // Every L2 copy is placed (csp 1.1's l2 = N; the walker's ring): an unplaced Move
                // would take the count pool, which no longer accounts for the placed slots.
                if (!a.l2)
                    throw std::logic_error("CspDriver: " + a.tile.to_string() + "'s Move carries no L2 slot");
                d.l3_held = loaded_.count(d.tile_id) != 0;
                if (a.l2) {                     // a staging: the copy into the program's L2 slot
                    if (!staged_.insert(d.tile_id).second)
                        throw std::invalid_argument("CspDriver: " + a.tile.to_string() +
                                                    " is staged in L2 twice at once");
                    d.l2_slot = static_cast<std::int32_t>(a.l2->slot);
                    d.l2_slot_turn = l2_turns_[a.l2->slot]++;
                }
                exec_.schedule_move(d, d.tile_id.matrix == isa::MatrixID::B && d.tile_id.tk == 0);
                break;
            case Action::Kind::Feed:
                if (a.l2) {                     // reads the copy in its slot, which its L2Release frees
                    d.l2_held = true;
                    if (!a.copy) ++staged_feeds_;   // a staging the program states
                }
                if (a.seeds) inits_[a.seeds->to_string()] = d.tile_id;   // an accumulator's init stream
                exec_.schedule_feed(d);
                break;
            case Action::Kind::L2Release:
                // It closes the staging the program opened last in this slot.
                staged_.erase(d.tile_id);
                d.l2_slot = static_cast<std::int32_t>(a.l2->slot);
                d.l2_slot_turn = l2_turns_.at(a.l2->slot) - 1;
                exec_.schedule_l2_release(d);
                break;
            case Action::Kind::Drain: {
                if (a.merge != program::csp::Merge::None) {   // the Combiner's merge into an L2 partial
                    if (!a.l2) throw std::logic_error("CspDriver: a merge carries no L2 slot");
                    const bool overwrite = a.merge == program::csp::Merge::Overwrite;
                    d.l2_slot = static_cast<std::int32_t>(a.l2->slot);
                    if (overwrite) {
                        if (!staged_.insert(d.tile_id).second)
                            throw std::invalid_argument("CspDriver: " + a.tile.to_string() +
                                                        " is in L2 twice at once");
                        d.l2_slot_turn = l2_turns_[a.l2->slot]++;
                    }
                    std::vector<VectorStage> epilogue;    // the final merge's (#427), after the merge
                    for (const auto& st : a.context) epilogue.push_back(stage(st, a.tile));
                    exec_.schedule_merge(d, overwrite, inputs_.operand(a.tile.operand).acc_type(), std::move(epilogue));
                    break;
                }
                if (a.l2) {                     // a result: into the slot its opening call took
                    const auto rs = result_slot_.find(d.tile_id);
                    if (rs == result_slot_.end())
                        throw std::logic_error("CspDriver: " + a.tile.to_string() + "'s Drain has no call that took its slot");
                    d.l2_slot = static_cast<std::int32_t>(rs->second.first);
                    d.l2_slot_turn = rs->second.second;
                    result_slot_.erase(rs);
                }
                if (a.context.empty()) { exec_.schedule_drain(d); break; }
                std::vector<VectorStage> fabric, drain;
                for (const auto& st : a.context)
                    (st.place == program::csp::Place::Fabric ? fabric : drain).push_back(stage(st, a.tile));
                exec_.schedule_drain(d, std::move(fabric), std::move(drain));
                break;
            }
            case Action::Kind::Writeback: {
                d.l3_held = loaded_.count(d.tile_id) != 0;     // in place, into its residency's slot
                d.l2_held = a.l2.has_value();                  // an L2 partial: its L2Release retires it
                if (a.context.empty()) { exec_.schedule_writeback(d); break; }
                std::vector<VectorStage> egress;
                for (const auto& st : a.context) egress.push_back(stage(st, a.tile));
                exec_.schedule_writeback(d, std::move(egress));
                break;
            }
            case Action::Kind::Store:
                if (a.tile.operand == "C") stored_.insert(d.tile_id);
                d.l3_held = loaded_.count(d.tile_id) != 0;
                dram_bytes_ += d.size_bytes;
                exec_.schedule_store(d);
                break;
            case Action::Kind::Call: {
                const program::TileCoord& y = op->outputs.at(0);
                // The call that opens its result's L2 slot takes it, at its turn (decision 1).
                TileDescriptor result = descriptor(y);
                if (a.result_l2) {
                    if (!staged_.insert(result.tile_id).second)
                        throw std::invalid_argument("CspDriver: " + y.to_string() + " is in L2 twice at once");
                    const std::uint32_t turn = l2_turns_[a.result_l2->slot]++;
                    result.result_l2_slot = static_cast<std::int32_t>(a.result_l2->slot);
                    result.result_l2_turn = turn;
                    result_slot_[result.tile_id] = {a.result_l2->slot, turn};
                }
                if (op->kind == program::TileOpKind::MatMulAccum || op->kind == program::TileOpKind::MatMulMerge) {
                    const bool partial = op->kind == program::TileOpKind::MatMulMerge;
                    ConcurrentTimingExecutor::MatMulComputeSpec spec;
                    spec.a_tiles = {id(op->inputs.at(0))};
                    spec.b_tiles = {id(op->inputs.at(1))};
                    spec.accumulate = !partial;     // one k-slice; C stays in the fabric
                    spec.partial = partial;         // a partial from zero, merged into L2 by its Drain
                    // A typed gemm computes with the registered MAC, as L-B does (#394 step 2).
                    const std::string& in_type = inputs_.operand(op->inputs.at(0).operand).type;
                    const std::string& acc_type = inputs_.operand(y.operand).acc_type();
                    if (in_type != program::numeric::kFp32 || acc_type != program::numeric::kFp32) {
                        spec.mac = program::numeric::mac(in_type, acc_type);
                        if (!spec.mac)
                            throw std::invalid_argument("csp driver: no MAC for " + in_type + " -> " + acc_type +
                                                        " (registered: " + program::numeric::mac_names() + ")");
                    }
                    if (auto in = inits_.find(y.to_string()); in != inits_.end()) {
                        spec.init = in->second;     // the chain's first call starts from its init
                        inits_.erase(in);
                    }
                    exec_.schedule_matmul_compute(result, spec);
                    break;
                }
                // The unfused epilogue, in the fabric on what was fed: L0's element functions.
                ConcurrentTimingExecutor::FunctionalComputeSpec spec;
                spec.input_tiles = {id(y)};
                if (op->kind == program::TileOpKind::BiasAdd) {
                    spec.input_tiles.push_back(id(op->inputs.at(0)));
                    spec.operation = [](const std::vector<TilePayload>& in) {
                        TilePayload out = in.at(0);
                        program::bias_tile(out.values, out.cols, in.at(1).values);
                        return out;
                    };
                } else {
                    const program::ActivationFn fn = op->act;
                    spec.operation = [fn](const std::vector<TilePayload>& in) {
                        TilePayload out = in.at(0);
                        program::activate_tile(out.values, fn);
                        return out;
                    };
                }
                exec_.schedule_functional_compute(result, spec);
                break;
            }
            case Action::Kind::Release:
                // A loaded residency's entry is retired here; a written one's left with its
                // Store, and its Release still orders the tile's later Moves after it.
                d.l3_held = loaded_.erase(d.tile_id) != 0;
                exec_.schedule_release(d);
                break;
            case Action::Kind::Inherit:
                d.l3_held = true;
                loaded_.insert(d.tile_id);
                exec_.seed_l3(d, payload(inputs_.operand(a.tile.operand), a.tile.ti, a.tile.tj));
                break;
            case Action::Kind::Retain:
                retained_.push_back(a.tile);
                break;
        }
        return true;
    }

    TileID id(const std::string& operand, program::Dim ti, program::Dim tj) const {
        TileID t;
        auto v = tagged_tk_.find(operand);
        t.matrix = v != tagged_tk_.end() || operand == "A" ? isa::MatrixID::A
                   : operand == "B"                         ? isa::MatrixID::B
                                                            : isa::MatrixID::C;
        t.ti = ti;
        t.tj = tj;
        if (v != tagged_tk_.end()) t.tk = static_cast<decltype(t.tk)>(v->second);
        return t;
    }
    TileID id(const program::TileCoord& c) const { return id(c.operand, c.ti, c.tj); }

    VectorStage stage(const program::csp::Stage& st, const program::TileCoord& tile) const {
        VectorStage v;
        switch (st.op) {
            case program::csp::VeOp::Add: {
                v.op = VectorStage::Op::Add;
                v.arg = id(st.arg);
                // The move waits for the vector's Loads before it in program order: the executor
                // may not have them yet (Loads are handed over in order, as their credits allow).
                auto n = loads_pulled_.find(v.arg);
                v.arg_loads = n == loads_pulled_.end() ? 0 : n->second;
                // Before a requantized result's scale: its accumulator values (the validator
                // orders a bias before the scale).
                v.word_type = inputs_.operand(tile.operand).acc_type();
                break;
            }
            case program::csp::VeOp::Init: {      // an L2 accumulator's init, read from L3 (#427)
                v.op = VectorStage::Op::AddInit;
                v.arg = id(st.arg);
                auto n = loads_pulled_.find(v.arg);
                v.arg_loads = n == loads_pulled_.end() ? 0 : n->second;
                v.word_type = inputs_.operand(tile.operand).acc_type();
                break;
            }
            case program::csp::VeOp::Relu:
                v.op = VectorStage::Op::Relu;
                v.word_type = inputs_.operand(tile.operand).type;   // after the scale: the tensor's own
                break;
            case program::csp::VeOp::Gelu: v.op = VectorStage::Op::Gelu; break;
            case program::csp::VeOp::Silu: v.op = VectorStage::Op::Silu; break;
            case program::csp::VeOp::Atan: v.op = VectorStage::Op::Atan; break;
            case program::csp::VeOp::MxInt8: v.op = VectorStage::Op::MxInt8; break;
            case program::csp::VeOp::MxFp8: v.op = VectorStage::Op::MxFp8; break;
            case program::csp::VeOp::Scale: {
                // The tile's accumulator values into its type: the payload's words change type here.
                const auto& t = inputs_.operand(tile.operand);
                v.op = VectorStage::Op::Scale;
                v.scale_m = st.m;
                v.scale_shift = st.shift;
                v.from_type = t.acc_type();
                v.to_type = t.type;
                if (st.channels) {          // per channel (#427): its vectors, read as an Add's is
                    v.channels = true;
                    v.arg = id(st.arg);
                    v.arg2 = id(st.arg2);
                    auto n = loads_pulled_.find(v.arg);
                    v.arg_loads = n == loads_pulled_.end() ? 0 : n->second;
                    auto n2 = loads_pulled_.find(v.arg2);
                    v.arg_loads2 = n2 == loads_pulled_.end() ? 0 : n2->second;
                }
                break;
            }
        }
        return v;
    }

    TileDescriptor descriptor(const program::TileCoord& c) const {
        const auto& t = inputs_.operand(c.operand);
        TileDescriptor d;
        d.tile_id = id(c);
        d.ordered = true;                   // the program orders it, not only a tag match
        d.height = t.row_end(c.ti) - t.row_begin(c.ti);
        d.width = t.col_end(c.tj) - t.col_begin(c.tj);
        d.element_size = 4;
        d.size_bytes = d.height * d.width * 4;
        d.matrix_base_address = base_.at(c.operand);
        d.dram_address = base_.at(c.operand) +
                         (static_cast<Address>(c.ti) * t.n_tile_cols() + c.tj) * t.tile_rows * t.tile_cols * 4;
        return d;
    }

    static TilePayload payload(const program::TensorOperand& t, program::Dim ti, program::Dim tj) {
        TilePayload p;
        p.rows = t.row_end(ti) - t.row_begin(ti);
        p.cols = t.col_end(tj) - t.col_begin(tj);
        p.values.resize(static_cast<std::size_t>(p.rows) * p.cols);
        std::size_t n = 0;
        for (program::Dim r = t.row_begin(ti); r < t.row_end(ti); ++r)
            for (program::Dim c = t.col_begin(tj); c < t.col_end(tj); ++c) {
                // The element's word, by memcpy: a typed operand's bits are not a float's.
                const program::numeric::Word w = t.word(r, c);
                std::memcpy(&p.values[n++], &w, sizeof w);
            }
        return p;
    }

    static program::numeric::Word word_at(const TilePayload& p, std::size_t i) {
        program::numeric::Word w;
        std::memcpy(&w, &p.values.at(i), sizeof w);
        return w;
    }
};

}  // namespace sw::kpu::timing
