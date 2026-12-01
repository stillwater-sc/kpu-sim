// ============================================================================
// include/sw/kpu/program/csp/lang/walk.hpp
// Executing a CSP program's structure (docs/plans/csp-language.md step 1c; ADR 0004 §4).
//
// The Walker runs the AST concretely and INCREMENTALLY: step() executes one leaf statement
// (resident, release, call, store) or one block boundary, and reports the actions it implies
// to a sink. Its own state is bounded by the program, not the problem: the residencies open
// (at most the L3 capacity), the accumulators open, and one frame per enclosing block.
//
// Two sinks:
//   TraceSink   collects every action into a CspProgram (the trace form -- the step-1 compile;
//               small programs, debugging, the record)
//   ActionStream pulls actions one at a time: an interpreter takes the next action when it is
//               ready for it, and nothing is unrolled ahead of it. A 1M x 1M matmul streams.
//
// The checks are the step-1 compiler's, by line (residency explicit only, capacity, operands
// resident, accumulators fed and stored, nothing left resident). The symbolic validator
// (validate.hpp) proves them over the loop structure before anything runs; here they guard
// every program the walker executes.
//
// A late store (`store C[i, j] late;`) is held, not emitted: its Drain, Writeback, Store and
// Release come out when the next accumulator's block closes -- after that accumulator's calls --
// or at the end of the program, with the store's own line and loop indices. A statement that
// names the tile again (`resident` or `acc`) first emits it, and every late store before it. In program order the
// movers then issue the next chain's Loads and Moves before this chain's results leave, so the
// chains pipeline on the fabric.
//
// An accumulator's init (`acc Y in fabric init X`; docs/plans/accumulator-init-stream.md) is one
// more edge stream: X, resident, is Moved and Fed as the block opens, before its first call, and
// the Feed carries `seeds = Y` and records L0 ACC_INIT. `init Y` on its own accumulator hands the
// residency to the fabric: its Move and Feed are followed by its Release.
//
// L2 placement (docs/plans/slot-credits-at-lca.md): every tile copied into L2 has a slot the walker
// places, from the machine clause's `l2 = N`, in ring order (the next one after the last taken,
// skipping live ones), so B-deep buffering is B rounds of the ring. An unstaged operand's copy is
// a one-Feed staging: its Move writes a slot, its Feed reads it, an L2Release frees it. A fabric
// accumulator's result takes a
// slot at its first call; its store's Drain writes it, its Writeback reads it, an L2Release frees it.
// A writing call's result takes one at the call, the same way.
//
// L2 staging (docs/plans/l2-reuse-and-fabric-pipeline-view.md step 3): `stage T in l2 { ... }`
// copies each resident tile of T into an L2 slot the walker allocates (the next in ring order),
// with one Move that carries the address. A call inside the
// block feeds the staged copy -- a Feed with the address, and no Move -- and the block's end
// emits an L2Release per tile, which frees its slot. The L3 residency stays live for the whole
// block (decided 2026-10-16): releasing a staged tile, or writing it, is refused there.
//
// L2 accumulators (#429, #430; docs/01-architecture/combiner.md): `acc T in l2 { ... }` reserves
// an L2 slot per tile of T (the next in ring order, from the same `l2 = N` as the stages) as the
// block opens. Each call `+->` into one of its tiles feeds its operands, runs the gemm on a fresh
// accumulator in the fabric (the call's partial; L0 MATMUL_MERGE), and Drains it into the slot
// with the Combiner's merge: Overwrite for the tile's first call, which opens the slot (a staging
// whose `partial` is set), Accumulate for each later one. `store` then Writes the slot back into an
// L3 slot for the moment (the Writeback carries the L2 address), frees the L2 slot (L2Release),
// and Stores and Releases the L3 slot. A late store, a retain and an `init` are refused for an
// L2 accumulator.
//
// The epilogue on the final merge (#427): a call into an L2 accumulator that carries `via` stages
// is the tile's FINAL merge, as the program states it: its stages run on the Combiner after the
// merge, on the merged value, as it lands in the slot. They must be `@ combiner` (a fabric stage
// would act on one partial, and a bm.egress stage rides the store's Writeback, where it goes on
// the store). A call into the tile after its final merge is refused; so is a combiner or fabric
// stage on its store, which would come after the merges.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/csp/csp_program.hpp>
#include <sw/kpu/program/csp/lang/context.hpp>
#include <sw/kpu/program/csp/lang/parse.hpp>
#include <sw/kpu/program/csp/lang/place.hpp>

#include <algorithm>
#include <cstddef>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp::lang {

class CompileError : public std::runtime_error {
public:
    CompileError(int line, const std::string& what)
        : std::runtime_error(line > 0 ? "csp line " + std::to_string(line) + ": " + what : "csp: " + what),
          line_(line) {}
    int line() const { return line_; }
private:
    int line_;
};

// What the walker reports to its sink.
// Where in the program an action was emitted (docs/plans/domain-flow-debugger.md §3.3): the
// statement's source line and the index of every enclosing loop, outermost first. The walker that
// drives L-B reports it as it emits, so nothing re-walks the program to find where action N came
// from. An `acc` block is not a loop and does not appear.
struct Where {
    int line = 0;                                   // the statement that emitted the action
    struct Loop {
        std::string var;
        long long value = 0, hi = 0;                // this iteration, and the loop's bound (exclusive)
        int line = 0;                               // the `for` statement
        bool operator==(const Loop&) const = default;
    };
    std::vector<Loop> loops;                        // outermost first
    bool operator==(const Where&) const = default;
};

// "line 9  j=1/3 i=2/3": the line, then each loop's index of its bound.
inline std::string to_string(const Where& w) {
    std::string out = "line " + std::to_string(w.line);
    for (std::size_t i = 0; i < w.loops.size(); ++i) {
        out += i ? " " : "  ";
        out += w.loops[i].var + "=" + std::to_string(w.loops[i].value) + "/" + std::to_string(w.loops[i].hi);
    }
    return out;
}

struct Emission {
    Action action;
    std::optional<TileOp> op;       // a Call's tile function (the trace form keeps it in its L0)
    // The L0 ops the walker recorded with this action -- feeds, the call, a drain, a context's
    // stages -- in order. L-B appends them as it executes: its trace (behavioral.hpp).
    std::vector<TileOp> l0;
    bool opens = false;             // the action opens its residency
    bool loaded = false;            //   ... by a Load (else by a result's Writeback)
    bool pinned = false;            //   ... in a slot the program named (`@ slots(...)`)
    bool opens_staging = false;     // a Move that stages its tile in L2 (action.l2: where)
    Where where;                    // the statement and loop iteration that emitted it
};

// The L3 the program's machine clause declares: `machine flat(l3 = N, banks = B)`.
inline L3Geometry l3_geometry(const Program& ast) {
    return {static_cast<std::uint32_t>(ast.l3), static_cast<std::uint32_t>(ast.banks)};
}

// The operands a program declares (no values: an interpreter supplies them).
inline TileProgram declared_operands(const Program& ast) {
    TileProgram t(ast.name);
    for (const Decl& d : ast.decls) {
        if (t.has_operand(d.name)) throw CompileError(d.line, "operand " + d.name + " is declared twice");
        if (d.rows <= 0 || d.cols <= 0 || d.tile_rows <= 0 || d.tile_cols <= 0)
            throw CompileError(d.line, "operand " + d.name + ": sizes and tile sizes must be positive");
        TensorOperand op;                     // shape only: a 1M x 1M operand must not allocate
        op.name = d.name;
        op.rows = static_cast<Dim>(d.rows);
        op.cols = static_cast<Dim>(d.cols);
        op.tile_rows = static_cast<Dim>(d.tile_rows);
        op.tile_cols = static_cast<Dim>(d.tile_cols);
        op.type = d.type;
        op.acc = d.acc == d.type ? std::string() : d.acc;
        if (!op.acc.empty()) {
            // A requantized result (#427): computed in its accumulator, stored in its type.
            const numeric::NumberSystem* a = numeric::find(op.acc);
            const numeric::NumberSystem* s = numeric::find(op.type);
            if (d.io != "out" || d.is_vector)
                throw CompileError(d.line, "tensor " + d.name + " ... acc " + op.acc + ": a requantized result is a "
                                           "tensor declared out (it is computed, then stored through a scale)");
            if (!a || !s || a->kind != numeric::Kind::Integer || s->kind != numeric::Kind::Integer)
                throw CompileError(d.line, "tensor " + d.name + " " + op.type + " ... acc " + op.acc + ": requantization "
                                           "takes an integer accumulator into an integer type");
        }
        t.add_operand(std::move(op));
    }
    return t;
}

template <class Sink>
class Walker {
public:
    // `target`: the machine whose sites a context's stages must run on; null = unchecked.
    Walker(const Program& ast, Sink& sink, const Target* target = nullptr) : ast_(ast), sink_(sink), target_(target) {
        if (ast_.machine != "flat")
            throw CompileError(0, "machine " + ast_.machine + ": the structured form bound to a mesh is not built yet; "
                                  "this compiler takes programs bound to the flat machine (machine flat)");
        if (ast_.l3 <= 0) throw CompileError(0, "machine flat: the L3 capacity must be positive");
        cap_ = static_cast<std::size_t>(ast_.l3);
        const auto policy = parse_place_policy(ast_.place);
        if (!policy) throw CompileError(0, "place = " + ast_.place + ": fifo, lowest or bank-spread");
        if (ast_.banks <= 0) throw CompileError(0, "machine flat: banks must be positive");
        alloc_.emplace(static_cast<std::uint32_t>(cap_), static_cast<std::uint32_t>(ast_.banks), *policy);
        operands_ = declared_operands(ast_);
        for (const Decl& d : ast_.decls) if (d.is_vector) vectors_.insert(d.name);
        l2_live_.assign(static_cast<std::size_t>(ast_.l2), false);
        l2_next_ = 0;
        frames_.push_back(Frame{&ast_.body, 0, Frame::Kind::Program, {}, 0, 0, {}});
    }

    const TileProgram& operands() const { return operands_; }
    std::size_t capacity() const { return cap_; }
    bool done() const { return frames_.empty(); }
    std::size_t l2_slots() const { return l2_live_.size(); }

    // Execute one leaf statement or one block boundary. False when the program has ended.
    bool step() {
        if (frames_.empty()) return false;
        Frame& f = frames_.back();
        if (f.pc < f.body->size()) {
            const Stmt& s = (*f.body)[f.pc++];
            enter(s);
            return true;
        }
        switch (f.kind) {
            case Frame::Kind::Loop:
                if (++f.value < f.hi) {
                    f.pc = 0;
                    env_[f.var] = f.value;
                    return true;
                }
                env_.erase(f.var);
                frames_.pop_back();
                return true;
            case Frame::Kind::Acc: {
                if (!f.accs.empty()) {                     // an L2 accumulator: every tile fed
                    const std::vector<std::string> keys = f.accs;
                    const int line = f.line;
                    frames_.pop_back();
                    for (const std::string& k : keys) {
                        if (acc_calls_[k] == 0)
                            throw CompileError(line, "acc " + k + " in l2 receives no call; each of its tiles needs at "
                                                     "least one '+->' into it");
                        acc_[k] = AccState::Closed;
                    }
                    return true;
                }
                const std::string k = f.acc;
                const int line = f.line;
                const std::size_t due = f.due;
                frames_.pop_back();
                if (acc_calls_[k] == 0)
                    throw CompileError(line, "acc " + k + " receives no call; an accumulator needs at least one "
                                             "'+->' into it");
                acc_[k] = AccState::Closed;
                // The late stores written before this accumulator opened leave now.
                while (!late_.empty() && late_.front().seq < due) flush_late();
                return true;
            }
            case Frame::Kind::Stage: {
                const std::vector<std::string> keys = f.staged;
                line_ = f.line;
                frames_.pop_back();
                for (const std::string& k : keys) unstage(k);
                return true;
            }
            case Frame::Kind::Program:
                frames_.pop_back();
                while (!late_.empty()) flush_late();
                for (const auto& [k, r] : resident_)
                    throw CompileError(0, k + " is still resident at the end of the program; release it");
                for (const auto& [k, state] : acc_)
                    if (state != AccState::Stored) throw CompileError(0, "the accumulator " + k + " is never stored");
                return false;
        }
        return false;
    }

    void run() { while (step()) {} }

private:
    enum class AccState { Open, Closed, Late, Stored };
    struct Frame {
        enum class Kind { Program, Loop, Acc, Stage };
        const std::vector<Stmt>* body;
        std::size_t pc;
        Kind kind;
        std::string var;
        long long value, hi;
        std::string acc;
        int line = 0;
        std::size_t due = 0;                               // Acc: late stores numbered below this leave at its close
        std::vector<std::string> staged = {};              // Stage: the tiles it staged, in order
        std::vector<std::string> accs = {};                // Acc in l2: its tiles, in order
    };
    // An L2 accumulator's tile: its reserved L2 slot, and its staging once the first merge opens it.
    // formatted: its final merge converted it into a block format, the last operation it may take.
    // requantized: its final merge carried the scale its accumulator values need (#427).
    struct Partial { L2Address at; TileCoord tile; std::size_t id = kNone; std::size_t merges = 0; int final_line = 0;
                     bool formatted = false; bool requantized = false;
                     std::optional<TileCoord> init; int init_line = 0; };   // `init X`: the first merge adds X
    struct Staged { L2Address at; std::size_t id; TileCoord tile; };
    struct LateStore { const Stmt* s; TileCoord y; Where where; std::size_t seq; };
    struct Live { std::size_t id; bool dirty; bool inherited = false; };

    const Program& ast_;
    Sink& sink_;
    const Target* target_ = nullptr;
    std::set<std::string> vectors_;                        // operands declared `vector`
    std::size_t cap_ = 0;
    TileProgram operands_;
    std::vector<Frame> frames_;
    std::map<std::string, long long> env_;
    std::map<std::string, Live> resident_;                 // open residencies (<= capacity)
    std::set<std::string> retained_;                       // residencies Retain ended: their slots stay held
    bool started_ = false;                                 // a statement other than `inherit` has run
    std::map<std::string, AccState> acc_;                  // accumulators not yet stored
    std::map<std::string, std::size_t> acc_calls_;
    std::deque<LateStore> late_;                           // late stores not yet emitted, in program order
    std::size_t late_seq_ = 0;
    std::optional<Where> where_;                           // a late store's own place in the program
    std::map<std::string, Staged> staged_;                 // tiles staged in L2 now
    std::map<std::string, Partial> partial_;               // L2 accumulators' tiles, until stored
    std::vector<bool> l2_live_;                            // the L2's slots (cf 0), live or free
    std::size_t next_staging_ = 0;
    std::size_t l2_next_ = 0;                              // the ring's next slot (cf 0)
    // A fabric accumulator's result: the L2 slot its first call took (its staging is numbered at
    // its Drain, where the slot opens).
    struct ResultSlot { L2Address at; std::size_t id = 0; };
    std::map<std::string, ResultSlot> results_;

    // The next L2 slot in ring order: the first free one after the last taken. `what` names the
    // copy, and `purpose` what the slot is for, for the error when every slot is held.
    L2Address take_l2(int line, const std::string& what, const std::string& purpose = "") {
        const std::size_t n = l2_live_.size();
        if (n == 0)
            throw CompileError(line, what + " needs an L2 slot, and the machine clause declares no L2: every tile a "
                                     "call reads or writes is copied into an L2 slot the program places (write `l2 = N`)");
        for (std::size_t d = 0; d < n; ++d) {
            const std::size_t s = (l2_next_ + d) % n;
            if (!l2_live_[s]) {
                l2_live_[s] = true;
                l2_next_ = (s + 1) % n;
                return L2Address{0, static_cast<std::uint32_t>(s)};
            }
        }
        throw CompileError(line, what + " needs an L2 slot" + purpose + ", and all " + std::to_string(n) + " are held");
    }
    void give_l2(const L2Address& at) { l2_live_.at(at.slot) = false; }
    std::size_t next_residency_ = 0;
    // Placement (ADR 0004 §5): every open residency's L3 address, and who holds each live slot.
    std::optional<L3Allocator> alloc_;
    std::map<std::size_t, L3Address> places_;              // residency -> its address (open ones)
    std::map<std::uint32_t, std::string> slot_owner_;      // live slot -> the tile in it

    // ---- expressions and tiles ----
    long long eval(const Expr& e, int line) const {
        switch (e.kind) {
            case Expr::Kind::Int: return e.value;
            case Expr::Kind::Var: {
                auto it = env_.find(e.name);
                if (it == env_.end()) throw CompileError(line, "'" + e.name + "' is not a loop variable in scope");
                return it->second;
            }
            case Expr::Kind::Bin: {
                const long long a = eval(e.args.at(0), line), b = eval(e.args.at(1), line);
                return e.op == '+' ? a + b : e.op == '-' ? a - b : a * b;
            }
        }
        return 0;
    }
    std::vector<TileCoord> expand(const TileRef& r) const {
        if (!operands_.has_operand(r.name)) throw CompileError(r.line, "'" + r.name + "' is not a declared operand");
        const TensorOperand& op = operands_.operand(r.name);
        const bool vec = vectors_.count(r.name) != 0;   // a vector's tiles run down its one column
        if (vec && r.index.size() != 1) throw CompileError(r.line, r.name + " is a vector: index it [j]");
        if (!vec && r.index.size() != 2) throw CompileError(r.line, r.name + " is a tensor: index it [row, col]");
        auto range = [&](const Index& ix, Dim n) {
            std::vector<Dim> v;
            if (ix.all) {
                for (Dim i = 0; i < n; ++i) v.push_back(i);
                return v;
            }
            const long long x = eval(ix.expr, r.line);
            if (x < 0 || x >= static_cast<long long>(n))
                throw CompileError(r.line, r.name + ": tile index " + std::to_string(x) + " is outside 0.." +
                                           std::to_string(n));
            v.push_back(static_cast<Dim>(x));
            return v;
        };
        std::vector<TileCoord> out;
        if (vec) {
            for (Dim ti : range(r.index[0], op.n_tile_rows())) out.push_back(TileCoord{r.name, ti, 0});
            return out;
        }
        for (Dim ti : range(r.index[0], op.n_tile_rows()))
            for (Dim tj : range(r.index[1], op.n_tile_cols())) out.push_back(TileCoord{r.name, ti, tj});
        return out;
    }
    TileCoord one(const TileRef& r) const {
        for (const Index& ix : r.index)
            if (ix.all) throw CompileError(r.line, r.name + ": a single tile is required here, not a slice");
        return expand(r).front();
    }

    // ---- emission ----
    static std::size_t process_of(Action::Kind k) {
        switch (k) {
            case Action::Kind::Load: case Action::Kind::Store:     return 0;   // dma
            case Action::Kind::Move: case Action::Kind::Writeback: return 1;   // bm
            case Action::Kind::Feed: case Action::Kind::Drain:     return 2;   // str
            case Action::Kind::Call:                               return 3;   // cf
            default:                                               return kNone;
        }
    }
    void emit(Action::Kind kind, const TileCoord& t, std::size_t residency = kNone, std::size_t l0 = kNone,
              const TileOp* op = nullptr, bool opens = false, bool loaded = false, bool accumulate = false,
              std::vector<csp::Stage> context = {}, std::optional<L2Address> l2 = std::nullopt,
              std::size_t staging = kNone) {
        Emission e;
        e.action.kind = kind;
        e.action.tile = t;
        e.action.process = process_of(kind);
        e.action.l0_op = l0;
        e.action.residency = residency;
        e.action.accumulate = accumulate;
        e.action.context = std::move(context);
        if (kind == Action::Kind::Feed && seed_) {
            e.action.seeds = *seed_;
            seed_.reset();
        }
        if (op) e.op = *op;
        e.opens = opens;
        e.loaded = loaded;
        e.where = where_ ? *where_ : here();
        if (residency != kNone) {
            const auto pl = places_.find(residency);
            if (pl == places_.end()) throw std::logic_error("csp walk: residency " + std::to_string(residency) + " has no place");
            e.action.place = pl->second;
            e.pinned = opens && pinned_.count(residency) != 0;
            // The trace records the L3 transaction with its address (opset 1.2), and the action
            // implements it.
            TileOp l3;
            l3.kind = l3_kind(kind);
            l3.outputs = {t};
            l3.l3 = pl->second;
            e.action.l0_op = sink_.l0(l3);
        }
        e.action.merge = merge_;
        merge_ = Merge::None;
        if (kind == Action::Kind::Call && result_l2_) {
            e.action.result_l2 = result_l2_;
            result_l2_.reset();
        }
        // A Call and its result's Drain carry their accumulator's dataflow (#395).
        if (kind == Action::Kind::Call || kind == Action::Kind::Drain) {
            const auto df = dataflow_.find(t.to_string());
            if (df != dataflow_.end()) e.action.dataflow = df->second;
        }
        if (l2) {
            e.action.l2 = l2;
            e.action.staging = staging;
            e.action.copy = copy_;
            // A result's Drain opens its slot as a staging Move does (an L2 partial's first merge
            // opens its own, Overwrite).
            const bool result_drain = kind == Action::Kind::Drain && e.action.merge == Merge::None;
            e.opens_staging = kind == Action::Kind::Move || e.action.merge == Merge::Overwrite || result_drain;
            if (result_drain) {             // the trace's slot bookkeeping: the result is in the slot
                TileOp l2op;
                l2op.kind = TileOpKind::L2Stage;
                l2op.outputs = {t};
                l2op.l2 = *l2;
                (void)sink_.l0(l2op);
            }
            if (kind == Action::Kind::Move || kind == Action::Kind::L2Release) {
                // The trace records the L2 transaction after the L3 one: out of the L3 slot,
                // into the L2 slot.
                TileOp l2op;
                l2op.kind = kind == Action::Kind::Move ? TileOpKind::L2Stage : TileOpKind::L2Release;
                l2op.outputs = {t};
                l2op.l2 = *l2;
                const std::size_t at = sink_.l0(l2op);
                if (kind == Action::Kind::L2Release) e.action.l0_op = at;
            }
        }
        sink_.emit(e);
        // A residency's slot is free once its Release is out; a Retain keeps it past the program.
        if (residency != kNone && (kind == Action::Kind::Release || kind == Action::Kind::Retain)) {
            const L3Address a = places_.at(residency);
            if (kind == Action::Kind::Release) {
                alloc_->give(a);
                slot_owner_.erase(a.slot);
            }
            places_.erase(residency);
            pinned_.erase(residency);
        }
    }
    Where here() const {
        Where w;
        w.line = line_;
        for (const Frame& f : frames_)
            if (f.kind == Frame::Kind::Loop) w.loops.push_back({f.var, f.value, f.hi, f.line});
        return w;
    }
    // Emit the pending late stores up to and including tile k's, if k has one.
    void flush_late_until(const std::string& k) {
        const auto a = acc_.find(k);
        if (a == acc_.end() || a->second != AccState::Late) return;
        const int line = line_;
        for (bool found = false; !found;) {
            found = late_.front().y.to_string() == k;
            flush_late();
        }
        line_ = line;
    }
    void flush_late() {
        const LateStore l = late_.front();
        late_.pop_front();
        line_ = l.s->line;
        where_ = l.where;
        acc_out(*l.s, l.y);
        where_.reset();
    }
    std::set<std::size_t> pinned_;                          // residencies the program placed itself
    std::optional<TileCoord> seed_;                         // the accumulator the next Feed starts
    bool copy_ = false;                                     // the actions being emitted are a placed copy
    std::optional<L2Address> result_l2_;                    // the next Call opens this result slot
    Merge merge_ = Merge::None;                             // the next Drain's merge (an L2 accumulator's)
    std::map<std::string, Dataflow> dataflow_;              // an accumulator's tile -> its dataflow (#395)
    static Dataflow dataflow_of(const Stmt& s) {
        Dataflow d = Dataflow::Default;
        if (!s.dataflow.empty()) parse_dataflow(s.dataflow, d);
        return d;
    }
    int line_ = 0;                                          // the statement being executed

    // Place residency `id` for tile `t`: by the policy, or in `slot` when the program names one.
    void place(std::size_t id, const TileCoord& t, std::optional<std::uint32_t> slot = std::nullopt, int line = 0) {
        L3Address a;
        if (slot) {
            if (const auto why = alloc_->take_at(*slot, a)) {
                const auto owner = slot_owner_.find(*slot);
                throw CompileError(line, "resident " + t.to_string() + " @ slot " + std::to_string(*slot) + ": " + *why +
                                         (owner != slot_owner_.end() ? " (" + owner->second + ")" : std::string()));
            }
            pinned_.insert(id);
        } else {
            a = alloc_->take();
        }
        places_[id] = a;
        slot_owner_[a.slot] = t.to_string();
    }
    void need_slot(int line, const std::string& why) const {
        if (resident_.size() + retained_.size() >= cap_)
            throw CompileError(line, why + " needs an L3 slot, and all " + std::to_string(cap_) + " are held" +
                                     (retained_.empty() ? std::string()
                                                        : " (" + std::to_string(retained_.size()) + " retained)"));
    }
    void not_retained(int line, const std::string& k) const {
        if (retained_.count(k))
            throw CompileError(line, k + " is retained: its slot is held for the operator after this one, and this "
                                     "program cannot name it again");
    }

    // A result requantized on its way to memory (`acc` declared, #427): its accumulator values
    // need a scale stage on every path into storage, and it is never resident.
    bool scaled(const TileCoord& t) const { return !operands_.operand(t.operand).acc.empty(); }
    static bool has_scale(const std::vector<csp::Stage>& v) {
        return std::any_of(v.begin(), v.end(), [](const csp::Stage& s) { return s.op == VeOp::Scale; });
    }
    // A requantized result's context: its scale on the Combiner, with a bias before it in the
    // accumulator's type and relu after it (integer_context_refusal); any other tile's has no scale.
    void check_scale(const TileCoord& y, const std::vector<csp::Stage>& drain, const std::vector<csp::Stage>& wb,
                     int line, const std::string& what, bool required) const {
        const TensorOperand& o = operands_.operand(y.operand);
        if (!scaled(y)) {
            if (has_scale(drain) || has_scale(wb))
                throw CompileError(line, what + ": scale requantizes an accumulator into its tensor's type, and " +
                                         y.operand + " declares no acc");
            return;
        }
        std::vector<VeOp> ops;
        for (const auto* v : {&drain, &wb})
            for (const csp::Stage& st : *v) ops.push_back(st.op);
        if (const auto why = integer_context_refusal(ops, y.to_string(), o.type, o.acc, required))
            throw CompileError(line, what + ": " + *why);
        // A bias is added to the accumulator values, so it is in their type.
        for (const csp::Stage& st : drain)
            if (st.op == VeOp::Add && operands_.operand(st.arg.operand).type != o.acc)
                throw CompileError(line, what + ": add(" + st.arg.to_string() + "): a bias before " + y.operand +
                                         "'s scale is added to its " + o.acc + " accumulator values; " +
                                         st.arg.operand + " is " + operands_.operand(st.arg.operand).type);
    }

    // ---- statements ----
    // A result's `via` list, resolved and checked against the target, as the stages of its Drain
    // (fabric, combiner) and of its Writeback (bm.egress). An add's vector must be resident in
    // L3 -- the stage reads it there -- and as long as the tile is wide.
    std::pair<std::vector<csp::Stage>, std::vector<csp::Stage>> result_context(const Stmt& s, const TileCoord& y) {
        std::pair<std::vector<csp::Stage>, std::vector<csp::Stage>> out;
        const auto resolved = resolve_result_context(s.context, target_, [](int line, const std::string& m) {
            throw CompileError(line, m);
        });
        for (const ResolvedStage& r : resolved) {
            csp::Stage st;
            st.op = r.op;
            st.place = r.place;
            st.m = r.m;
            st.shift = r.shift;
            // An add's vector, or a per-channel scale's two (#427): each a vector tile, resident in
            // L3 (the stage reads it there), and as wide as the result tile.
            const std::string what = r.op == VeOp::Scale ? "scale" : "add";
            auto vector_tile = [&](const TileRef& ref) {
                if (!vectors_.count(ref.name))
                    throw CompileError(ref.line, what + "(" + ref.name + "[..]): " + what + " takes a vector operand");
                const TileCoord t = one(ref);
                const std::string k = t.to_string();
                if (!resident_.count(k))
                    throw CompileError(ref.line, what + "(" + k + ") @ " + to_string(r.place) + " reads " + k +
                                                 ", which is not resident; make it resident first");
                check_width(t, y, ref.line);
                return t;
            };
            if (r.arg) st.arg = vector_tile(*r.arg);
            if (r.arg2) {
                st.arg2 = vector_tile(*r.arg2);
                st.channels = true;
                for (const TileCoord& t : {st.arg, st.arg2})
                    if (operands_.operand(t.operand).type != "int32")
                        throw CompileError(r.arg->line, "scale(" + t.to_string() + "): a per-channel scale's multipliers "
                                                        "and shifts are int32; " + t.operand + " is " +
                                                        operands_.operand(t.operand).type);
            }
            (r.place == Place::BmEgress ? out.second : out.first).push_back(st);
        }
        return out;
    }
    // A context's arithmetic, recorded as L0 ops where it applies (after the result is computed,
    // before it leaves the fabric): the trace's L0 is then a complete record of what the
    // program computes, and TileProgramReference over it is the oracle for a fused program as
    // much as for an unfused one. The stages themselves ride the moves.
    void record_stages(const TileCoord& y, const std::vector<csp::Stage>& drain, const std::vector<csp::Stage>& wb) {
        for (const auto* v : {&drain, &wb})
            for (const csp::Stage& st : *v) {
                TileOp op;
                op.label = std::string("context @ ") + to_string(st.place);
                if (st.op == VeOp::Init) {
                    op.kind = TileOpKind::MergeInit;     // opset 1.10
                    op.inputs = {st.arg};
                } else if (st.op == VeOp::Add) {
                    op.kind = TileOpKind::BiasAdd;
                    op.inputs = {st.arg};
                } else if (is_block_format(st.op)) {
                    op.kind = TileOpKind::BlockConvert;
                    op.format = block_format_of(st.op);
                } else if (st.op == VeOp::Scale && st.channels) {
                    op.kind = TileOpKind::RequantChannels;   // opset 1.9
                    op.inputs = {st.arg, st.arg2};
                } else if (st.op == VeOp::Scale) {
                    op.kind = TileOpKind::Requant;
                    op.scale_m = st.m;
                    op.scale_shift = st.shift;
                } else {
                    op.kind = TileOpKind::Activation;
                    op.act = activation_of(st.op);
                }
                op.outputs = {y};
                (void)sink_.l0(op);
            }
    }

    // A bias is tiled as the columns it adds to (the symbolic validator's rule, so the two agree).
    void check_width(const TileCoord& b, const TileCoord& y, int line) const {
        const TensorOperand& bo = operands_.operand(b.operand);
        const TensorOperand& yo = operands_.operand(y.operand);
        if (bo.rows != yo.cols || bo.tile_rows != yo.tile_cols)
            throw CompileError(line, "add: the vector " + b.operand + " must be tiled as " + y.operand +
                                     "'s columns (" + std::to_string(yo.cols) + " tile " + std::to_string(yo.tile_cols) +
                                     ")");
    }

    void enter(const Stmt& s) {
        if (s.kind != Stmt::Kind::Inherit) started_ = true;
        line_ = s.line;                                     // every action a statement emits is from it
        switch (s.kind) {
            case Stmt::Kind::For: {
                if (env_.count(s.var)) throw CompileError(s.line, "loop variable '" + s.var + "' shadows an outer one");
                const long long lo = eval(s.lo, s.line), hi = eval(s.hi, s.line);
                if (lo < hi) {
                    frames_.push_back(Frame{&s.body, 0, Frame::Kind::Loop, s.var, lo, hi, {}, s.line});
                    env_[s.var] = lo;
                }
                break;
            }
            case Stmt::Kind::Acc: {
                if (s.in_l2) {
                    acc_l2(s);
                    break;
                }
                if (s.dataflow == "ws" || s.dataflow == "is")
                    throw CompileError(s.line, "acc ... in fabric dataflow " + s.dataflow + ": a " +
                                               (s.dataflow == "ws" ? "weight" : "input") + "-stationary reduction's "
                                               "partial sums leave the array after every call; merge them in L2 "
                                               "(`acc ... in l2 dataflow " + s.dataflow + "`)");
                const TileCoord y = one(s.out);
                const std::string k = y.to_string();
                flush_late_until(k);
                const std::optional<TileCoord> x = s.init ? std::optional<TileCoord>(one(*s.init)) : std::nullopt;
                const bool self = x && x->to_string() == k;
                if (resident_.count(k) && !self)
                    throw CompileError(s.line, "acc " + k + ": it is resident in L3; an accumulator lives in the fabric "
                                               "(to accumulate onto it, write `init " + k + "`)");
                not_retained(s.line, k);
                if (acc_.count(k)) throw CompileError(s.line, "acc " + k + ": it already has an accumulator");
                if (x) init_acc(s, y, *x, self);
                acc_[k] = AccState::Open;
                acc_calls_[k] = 0;
                // A fabric accumulator holds C in the PEs: output-stationary, stated or not, so the
                // deployment's default (fabric.dataflow) is for an L2 accumulator only.
                dataflow_[k] = Dataflow::OS;
                frames_.push_back(Frame{&s.body, 0, Frame::Kind::Acc, {}, 0, 0, k, s.line, late_seq_});
                break;
            }
            case Stmt::Kind::Resident: {
                std::vector<TileCoord> ts;
                for (const TileRef& r : s.tiles)
                    for (const TileCoord& t : expand(r)) ts.push_back(t);
                // `@ slots(lo..hi)`: the program's own placement, one slot per tile, in order.
                long long next_slot = 0;
                if (s.slot_lo) {
                    const long long lo = eval(*s.slot_lo, s.line), hi = eval(*s.slot_hi, s.line);
                    if (hi - lo != static_cast<long long>(ts.size()) || lo < 0)
                        throw CompileError(s.line, "resident @ slots(" + std::to_string(lo) + ".." + std::to_string(hi) +
                                                   "): " + std::to_string(hi - lo) + " slots for " +
                                                   std::to_string(ts.size()) + " tiles; name one slot per tile");
                    next_slot = lo;
                }
                for (const TileCoord& t : ts) {
                    const std::string k = t.to_string();
                    flush_late_until(k);
                    if (scaled(t))
                        throw CompileError(s.line, "resident " + k + ": " + t.operand + " is a requantized result (acc " +
                                                   operands_.operand(t.operand).acc + "), computed and stored, never "
                                                   "made resident");
                    if (resident_.count(k)) throw CompileError(s.line, k + " is already resident");
                    if (acc_.count(k)) throw CompileError(s.line, k + " is an accumulator in the fabric, not a DRAM tile to load");
                    not_retained(s.line, k);
                    need_slot(s.line, "resident " + k);
                    const std::size_t id = next_residency_++;
                    resident_[k] = Live{id, false};
                    if (s.slot_lo) place(id, t, static_cast<std::uint32_t>(next_slot++), s.line);
                    else place(id, t);
                    emit(Action::Kind::Load, t, id, kNone, nullptr, true, true);
                }
                break;
            }
            case Stmt::Kind::Release:
                for (const TileRef& r : s.tiles)
                    for (const TileCoord& t : expand(r)) {
                        const std::string k = t.to_string();
                        auto it = resident_.find(k);
                        if (it == resident_.end()) throw CompileError(s.line, "release " + k + ": it is not resident");
                        if (staged_.count(k))
                            throw CompileError(s.line, "release " + k + ": it is staged in L2, and its L3 slot stays live "
                                                       "until its stage block ends");
                        if (it->second.dirty)
                            throw CompileError(s.line, "release " + k + ": a call wrote it and it is not stored; store it first");
                        emit(Action::Kind::Release, t, it->second.id);
                        resident_.erase(it);
                    }
                break;
            case Stmt::Kind::Inherit: {
                // The tiles the operator before this one retained: resident from the start, with no
                // Load. So they come first, at the top of the program, before anything else runs.
                if (started_ || frames_.size() != 1)
                    throw CompileError(s.line, "inherit comes first: the tiles arrive resident before the program "
                                               "runs, so `inherit` statements open the program, outside any loop");
                for (const TileRef& r : s.tiles) {
                    const auto d = std::find_if(ast_.decls.begin(), ast_.decls.end(),
                                                [&](const Decl& x) { return x.name == r.name; });
                    if (d != ast_.decls.end() && d->io == "out")
                        throw CompileError(s.line, "inherit " + r.name + "[..]: " + r.name + " is declared out; an "
                                                   "inherited tile arrives with a value (declare it in or inout)");
                    for (const TileCoord& t : expand(r)) {
                        const std::string k = t.to_string();
                        if (resident_.count(k)) throw CompileError(s.line, k + " is already resident");
                        need_slot(s.line, "inherit " + k);
                        const std::size_t id = next_residency_++;
                        resident_[k] = Live{id, false, true};
                        place(id, t);
                        emit(Action::Kind::Inherit, t, id, kNone, nullptr, true, false);
                    }
                }
                break;
            }
            case Stmt::Kind::Retain:
                for (const TileRef& r : s.tiles)
                    for (const TileCoord& t : expand(r)) retain(s, t);
                break;
            case Stmt::Kind::Stage: stage(s); break;
            case Stmt::Kind::Call: call(s); break;
            case Stmt::Kind::Store:
                for (const TileCoord& y : expand(s.out)) store(s, y);
                break;
            case Stmt::Kind::Distribute:
            case Stmt::Kind::Broadcast:
                throw CompileError(s.line, "distribute and broadcast bind to a mesh, whose structured form is not built yet");
        }
    }

    // Out of L3 and into the fabric. An accumulating call's operand carries its L0 Feed, recorded
    // after the Move's L3 transaction, so the trace moves the tile out of its slot before it feeds.
    void deliver(const TileCoord& t, int line, const std::string& fn, const TileOp* feed = nullptr) {
        const std::string k = t.to_string();
        auto it = resident_.find(k);
        if (it == resident_.end())
            throw CompileError(line, "call " + fn + " reads " + k + ", which is not resident; make it resident first");
        if (auto st = staged_.find(k); st != staged_.end()) {
            // Staged: the copy in L2 is fed, and stays.
            emit(Action::Kind::Feed, t, kNone, feed ? sink_.l0(*feed) : kNone, nullptr, false, false, false, {},
                 st->second.at, st->second.id);
            return;
        }
        // Unstaged: a copy for this Feed alone, in the next ring slot, freed after it.
        copy_in(t, it->second.id, line, "call " + fn + "'s operand " + k, feed);
    }
    // An unstaged copy, a one-Feed staging: the Move writes a ring slot, the Feed reads it, and an
    // L2Release frees it. The trace records the Feed's op (`feed`, then `init`) after the Move's
    // transactions: out of L3, into L2, then fed.
    void copy_in(const TileCoord& t, std::size_t residency, int line, const std::string& what, const TileOp* feed,
                 const TileOp* init = nullptr) {
        const L2Address at = take_l2(line, what);
        const std::size_t id = next_staging_++;
        copy_ = true;
        emit(Action::Kind::Move, t, residency, kNone, nullptr, false, false, false, {}, at, id);
        const std::size_t l0 = feed ? sink_.l0(*feed) : kNone;
        if (init) (void)sink_.l0(*init);
        emit(Action::Kind::Feed, t, kNone, l0, nullptr, false, false, false, {}, at, id);
        emit(Action::Kind::L2Release, t, kNone, kNone, nullptr, false, false, false, {}, at, id);
        copy_ = false;
        give_l2(at);
    }

    // `acc y in fabric init x`: x streamed into the fabric as y's initial value. The checks are the
    // symbolic validator's (validate.hpp), so the two agree.
    // An init's shape: a vector as wide as the tile at its column (a bias row), or a tensor tiled
    // as the accumulator at its place; in the accumulator's number system.
    void check_init_shape(const Stmt& s, const TileCoord& y, const TileCoord& x) const {
        const std::string what = "acc " + y.to_string() + " init " + x.to_string();
        const TensorOperand& xo = operands_.operand(x.operand);
        const TensorOperand& yo = operands_.operand(y.operand);
        if (xo.type != yo.acc_type())
            throw CompileError(s.line, what + ": " + x.operand + " is " + xo.type + " and " + y.operand +
                                       " accumulates in " + yo.acc_type() + "; an init is in the accumulator's number system");
        if (vectors_.count(x.operand)) {
            if (yo.cols < 2)
                throw CompileError(s.line, what + ": a vector init is a bias row, broadcast down " + y.operand +
                                           "'s rows; " + y.operand + " has one column, so give it a tensor init");
            check_width(x, y, s.line);
            if (x.ti != y.tj)
                throw CompileError(s.line, what + ": a bias row is indexed by the accumulator's column, " + x.operand +
                                           "[" + std::to_string(y.tj) + "]");
        } else if (xo.rows != yo.rows || xo.cols != yo.cols || xo.tile_rows != yo.tile_rows ||
                   xo.tile_cols != yo.tile_cols) {
            throw CompileError(s.line, what + ": a tensor init is tiled as the accumulator (" + y.operand + " is " +
                                       std::to_string(yo.rows) + "x" + std::to_string(yo.cols) + " in " +
                                       std::to_string(yo.tile_rows) + "x" + std::to_string(yo.tile_cols) + " tiles)");
        } else if (x.ti != y.ti || x.tj != y.tj) {
            throw CompileError(s.line, what + ": a tensor init starts the tile in the same place, " + x.operand + "[" +
                                       std::to_string(y.ti) + ", " + std::to_string(y.tj) + "]");
        }
    }

    void init_acc(const Stmt& s, const TileCoord& y, const TileCoord& x, bool self) {
        const std::string yk = y.to_string(), xk = x.to_string();
        const std::string what = "acc " + yk + " init " + xk;
        check_init_shape(s, y, x);
        if (self) {
            const auto d = std::find_if(ast_.decls.begin(), ast_.decls.end(), [&](const Decl& e) { return e.name == y.operand; });
            if (d != ast_.decls.end() && d->io == "out")
                throw CompileError(s.line, what + ": " + y.operand + " is declared out, so it has no value to accumulate "
                                           "onto; declare it inout");
        } else {
            flush_late_until(xk);
        }
        auto it = resident_.find(xk);
        if (it == resident_.end())
            throw CompileError(s.line, what + " reads " + xk + ", which is not resident; make it resident first");
        if (self && staged_.count(xk))
            throw CompileError(s.line, what + ": " + xk + " is staged in L2; the accumulator takes its residency over, "
                                       "so init it outside the stage block");
        TileOp feed;
        feed.kind = TileOpKind::Feed;
        feed.port_kind = PortKind::Input;
        feed.port = "South";                   // the C stream's edge: the one its drain leaves by
        feed.inputs = {x};
        TileOp init;
        init.kind = TileOpKind::AccInit;
        init.label = "line " + std::to_string(s.line);
        init.inputs = {x};
        init.outputs = {y};
        seed_ = y;
        if (auto st = staged_.find(xk); st != staged_.end()) {
            const std::size_t f = sink_.l0(feed);
            (void)sink_.l0(init);
            emit(Action::Kind::Feed, x, kNone, f, nullptr, false, false, false, {}, st->second.at, st->second.id);
            return;
        }
        copy_in(x, it->second.id, s.line, what, &feed, &init);
        if (self) {                             // the value lives in the fabric now: the slot is free
            emit(Action::Kind::Release, x, it->second.id);
            resident_.erase(it);
        }
    }

    // `acc T in l2 { ... }`: an L2 slot reserved for each tile's partial; the first merge opens it.
    void acc_l2(const Stmt& s) {
        if (ast_.l2 <= 0)
            throw CompileError(s.line, "acc ... in l2: the machine clause declares no L2 (write `l2 = N`)");
        if (target_ && !target_->combiner)
            throw CompileError(s.line, "acc ... in l2: the Combiner merges its partials, and the target has no Combiner "
                                       "(the deployment's `combiner` block)");
        if (s.init && target_ && !target_->combiner->count(VeOp::Add))
            throw CompileError(s.line, "acc ... in l2 init: the Combiner adds the init to the first merge's partial, and "
                                       "the target's Combiner does not run add (the deployment's `combiner` ops)");
        // `init X` (#427): each tile's init is X's tile in the same place (a tensor tiled as the
        // accumulator) or at its column (a vector: a bias row). The Combiner adds it on the first merge.
        std::vector<TileCoord> inits;
        if (s.init) inits = expand(*s.init);
        std::vector<std::string> keys;
        for (const TileCoord& y : expand(s.out)) {
            const std::string k = y.to_string();
            flush_late_until(k);
            if (resident_.count(k))
                throw CompileError(s.line, "acc " + k + " in l2: it is resident in L3; an L2 accumulator's partial "
                                           "starts in its L2 slot, so release it first");
            not_retained(s.line, k);
            if (acc_.count(k)) throw CompileError(s.line, "acc " + k + ": it already has an accumulator");
            Partial pt;
            pt.at = take_l2(s.line, "acc " + k + " in l2", " for its partial");
            pt.tile = y;
            partial_[k] = pt;
            if (s.init) {
                const bool vec = vectors_.count(s.init->name) > 0;
                const auto x = std::find_if(inits.begin(), inits.end(), [&](const TileCoord& t) {
                    return vec ? t.ti == y.tj : (t.ti == y.ti && t.tj == y.tj);
                });
                if (x == inits.end())
                    throw CompileError(s.line, "acc " + k + " in l2 init " + s.init->name + ": the init names no tile " +
                                               (vec ? "at its column, " + s.init->name + "[" + std::to_string(y.tj) + "]"
                                                    : "in its place, " + s.init->name + "[" + std::to_string(y.ti) + ", " +
                                                          std::to_string(y.tj) + "]"));
                if (x->operand == y.operand)
                    throw CompileError(s.line, "acc " + k + " in l2 init " + x->to_string() + ": accumulating onto " +
                                               y.operand + " itself, through the Combiner, is not built yet; init a fabric "
                                               "accumulator with it (`acc .. in fabric init " + k + "`)");
                check_init_shape(s, y, *x);
                if (!resident_.count(x->to_string()))
                    throw CompileError(s.line, "acc " + k + " in l2 init " + s.init->name + " reads " + x->to_string() +
                                               ", which is not resident; make it resident first");
                partial_[k].init = *x;
                partial_[k].init_line = s.line;
            }
            acc_[k] = AccState::Open;
            acc_calls_[k] = 0;
            dataflow_[k] = dataflow_of(s);
            keys.push_back(k);
        }
        Frame f{&s.body, 0, Frame::Kind::Acc, {}, 0, 0, {}, s.line, late_seq_};
        f.accs = std::move(keys);
        frames_.push_back(std::move(f));
    }

    // A call into an open L2 accumulator: the operands fed, the gemm on a fresh partial in the
    // fabric, and its Drain into the tile's L2 slot with the Combiner's merge.
    void merge_call(const Stmt& s, const std::vector<TileCoord>& args, const TileCoord& y, TileOp op) {
        const std::string yk = y.to_string();
        if (s.fn != "gemm")
            throw CompileError(s.line, "call " + s.fn + " on the L2 accumulator " + yk + ": an L2 accumulator takes "
                                       "gemm '+->', whose result the Combiner merges into its slot");
        Partial& pt = partial_.at(yk);
        if (pt.final_line)
            throw CompileError(s.line, "call gemm into " + yk + " after its final merge (csp line " +
                                       std::to_string(pt.final_line) + "): the call that carries the epilogue is the "
                                       "tile's last");
        // `via`: the final merge's epilogue, on the Combiner, after the merge.
        std::vector<csp::Stage> drain_ctx;
        if (!s.context.empty()) {
            auto [d, wb] = result_context(s, y);
            for (const auto* v : {&d, &wb})
                for (const csp::Stage& st : *v)
                    if (st.place != Place::Combiner)
                        throw CompileError(s.line, std::string("call gemm +-> ") + yk + " via ... @ " + to_string(st.place) +
                                                   ": the epilogue on an L2 accumulator's final merge runs on the Combiner, "
                                                   "after the merge" +
                                                   (st.place == Place::BmEgress ? "; a bm.egress stage goes on the store"
                                                                                : "; a fabric stage would act on one partial"));
            check_scale(y, d, wb, s.line, "call gemm +-> " + yk, true);
            drain_ctx = std::move(d);
            pt.final_line = s.line;
            for (const csp::Stage& st : drain_ctx) pt.formatted = pt.formatted || is_block_format(st.op);
            pt.requantized = has_scale(drain_ctx);
        }
        // The first merge adds the accumulator's init, which the Combiner reads from L3 (#427): first,
        // before any epilogue this call carries.
        if (pt.merges == 0 && pt.init) {
            const std::string xk = pt.init->to_string();
            flush_late_until(xk);
            if (!resident_.count(xk))
                throw CompileError(s.line, "call gemm +-> " + yk + ": its first merge adds the init " + xk + " (csp line " +
                                           std::to_string(pt.init_line) + "), which is not resident; make it resident "
                                           "until then");
            csp::Stage st;
            st.op = VeOp::Init;
            st.place = Place::Combiner;
            st.arg = *pt.init;
            drain_ctx.insert(drain_ctx.begin(), st);
        }
        for (std::size_t i = 0; i < args.size(); ++i) {
            TileOp feed;
            feed.kind = TileOpKind::Feed;
            feed.port_kind = PortKind::Input;
            feed.port = i == 0 ? "West" : "North";
            feed.inputs = {args[i]};
            deliver(args[i], s.line, s.fn, &feed);
        }
        op.kind = TileOpKind::MatMulMerge;
        op.overwrite = pt.merges == 0;
        op.l2 = pt.at;
        emit(Action::Kind::Call, y, kNone, sink_.l0(op), &op, false, false, true);
        TileOp drain;
        drain.kind = TileOpKind::Drain;
        drain.port_kind = PortKind::Output;
        drain.port = "South";
        drain.outputs = {y};
        record_stages(y, drain_ctx, {});               // after the merge, in the trace as at every level
        const std::size_t d = sink_.l0(drain);
        if (pt.merges == 0) pt.id = next_staging_++;   // the first merge opens the slot: its staging
        merge_ = pt.merges == 0 ? Merge::Overwrite : Merge::Accumulate;
        emit(Action::Kind::Drain, y, kNone, d, nullptr, false, false, false, std::move(drain_ctx), pt.at, pt.id);
        ++pt.merges;
        ++acc_calls_[yk];
    }

    // An L2 accumulator's store: its slot written back into an L3 slot for the moment, the L2
    // slot freed, then stored and released.
    void partial_out(const Stmt& s, const TileCoord& y) {
        const std::string k = y.to_string();
        if (s.late)
            throw CompileError(s.line, "store " + k + " late: " + k + " is an L2 accumulator, whose partial is already "
                                       "out of the fabric; store it where it is written");
        auto [drain_ctx, wb_ctx] = result_context(s, y);
        if (!drain_ctx.empty())
            throw CompileError(s.line, "store " + k + " via ... @ " + to_string(drain_ctx.front().place) + ": " + k +
                                       " is an L2 accumulator, whose partials the Combiner merged as they drained; "
                                       "put the epilogue on its final merge (`call gemm(..) +-> " + k + " via ... @ "
                                       "combiner`), or @ bm.egress here");
        const Partial pt = partial_.at(k);
        if (scaled(y) && !pt.requantized)
            throw CompileError(s.line, "store " + k + ": " + k + " holds " + operands_.operand(y.operand).acc +
                                       " accumulator values; its final merge needs `via scale(m, shift) @ combiner`");
        if (scaled(y) && !wb_ctx.empty())
            throw CompileError(s.line, "store " + k + " via ...: " + k + " was requantized on its final merge; its "
                                       "store takes no stage");
        if (pt.formatted && !wb_ctx.empty())
            throw CompileError(s.line, "store " + k + " via ...: " + k + "'s final merge (csp line " +
                                       std::to_string(pt.final_line) + ") converted it into a block format, its "
                                       "last operation; no stage may follow it");
        need_slot(s.line, "store " + k + "'s writeback");
        record_stages(y, drain_ctx, wb_ctx);
        const std::size_t id = next_residency_++;
        place(id, y);
        emit(Action::Kind::Writeback, y, id, kNone, nullptr, true, false, false, std::move(wb_ctx), pt.at, pt.id);
        emit(Action::Kind::L2Release, y, kNone, kNone, nullptr, false, false, false, {}, pt.at, pt.id);
        l2_live_.at(pt.at.slot) = false;
        emit(Action::Kind::Store, y, id);
        emit(Action::Kind::Release, y, id);
        partial_.erase(k);
        acc_.erase(k);
        acc_calls_.erase(k);
        dataflow_.erase(k);             // its last Drain is out: a later Call on the tile is not its
    }

    // `stage T in l2 { ... }`: each tile of T, resident in L3, copied into an L2 slot for the block.
    void stage(const Stmt& s) {
        if (ast_.l2 <= 0)
            throw CompileError(s.line, "stage ... in l2: the machine clause declares no L2 (write `l2 = N`)");
        std::vector<std::string> keys;
        for (const TileRef& r : s.tiles)
            for (const TileCoord& t : expand(r)) {
                const std::string k = t.to_string();
                auto it = resident_.find(k);
                if (it == resident_.end())
                    throw CompileError(s.line, "stage " + k + ": it is not resident; a stage copies a resident tile "
                                               "from L3");
                if (staged_.count(k)) throw CompileError(s.line, "stage " + k + ": it is already staged in L2");
                const L2Address at = take_l2(s.line, "stage " + k);
                const std::size_t id = next_staging_++;
                staged_[k] = Staged{at, id, t};
                keys.push_back(k);
                emit(Action::Kind::Move, t, it->second.id, kNone, nullptr, false, false, false, {}, at, id);
            }
        Frame f{&s.body, 0, Frame::Kind::Stage, {}, 0, 0, {}, s.line};
        f.staged = std::move(keys);
        frames_.push_back(std::move(f));
    }
    void unstage(const std::string& k) {
        const Staged st = staged_.at(k);
        staged_.erase(k);
        l2_live_.at(st.at.slot) = false;
        emit(Action::Kind::L2Release, st.tile, kNone, kNone, nullptr, false, false, false, {}, st.at, st.id);
    }
    void not_staged(int line, const std::string& what, const std::string& k) const {
        if (staged_.count(k))
            throw CompileError(line, what + " " + k + ", which is staged in L2: the staged copy would be stale; "
                                     "write it outside the stage block");
    }

    static TileOpKind l3_kind(Action::Kind k) {
        switch (k) {
            case Action::Kind::Load:      return TileOpKind::L3Load;
            case Action::Kind::Store:     return TileOpKind::L3Store;
            case Action::Kind::Move:      return TileOpKind::L3Move;
            case Action::Kind::Writeback: return TileOpKind::L3Writeback;
            case Action::Kind::Release:   return TileOpKind::L3Release;
            case Action::Kind::Inherit:   return TileOpKind::L3Inherit;
            case Action::Kind::Retain:    return TileOpKind::L3Retain;
            default: break;
        }
        throw std::logic_error(std::string("csp walk: ") + to_string(k) + " is not an L3 transaction");
    }

    void call(const Stmt& s) {
        std::vector<TileCoord> args;
        for (const TileRef& r : s.tiles) args.push_back(one(r));
        const TileCoord y = one(s.out);
        const std::string yk = y.to_string();
        auto same = [](const TileCoord& a, const TileCoord& b) { return a.operand == b.operand && a.ti == b.ti && a.tj == b.tj; };

        TileOp op;
        op.label = "line " + std::to_string(s.line);
        if (s.fn == "gemm") {
            if (args.size() != 2) throw CompileError(s.line, "gemm takes two operands: gemm(a, b) +-> y");
            if (!s.accumulate) throw CompileError(s.line, "gemm accumulates: write '+->'");
            op.kind = TileOpKind::MatMulAccum;
            op.inputs = {args[0], args[1]};
            op.outputs = {y};
            op.alpha = static_cast<float>(s.alpha.value_or(1.0));
        } else if (s.fn == "getrf" || s.fn == "laswp") {
            if (args.size() != 1 || !same(args[0], y))
                throw CompileError(s.line, s.fn + " works in place: " + s.fn + "(x) -> x pivot p");
            if (!s.pivot) throw CompileError(s.line, s.fn + " needs its pivot slot: pivot p");
            op.kind = s.fn == "getrf" ? TileOpKind::LuDiagFactor : TileOpKind::PivotApply;
            op.outputs = {y};
            op.pivot_slot = static_cast<int>(eval(*s.pivot, s.line));
        } else if (s.fn == "trsm_ll" || s.fn == "trsm_ur") {
            if (args.size() != 2 || !same(args[1], y))
                throw CompileError(s.line, s.fn + " works in place on its second operand: " + s.fn + "(d, x) -> x");
            op.kind = s.fn == "trsm_ll" ? TileOpKind::TrsmLowerLeft : TileOpKind::TrsmUpperRight;
            op.inputs = {args[0]};
            op.outputs = {y};
        } else if (s.fn == "add") {
            if (args.size() != 2 || !same(args[0], y))
                throw CompileError(s.line, "add works in place on its first operand: add(y, b) -> y");
            if (!vectors_.count(args[1].operand)) throw CompileError(s.line, "add(y, b): b must be a vector operand");
            check_width(args[1], y, s.line);
            op.kind = TileOpKind::BiasAdd;
            op.inputs = {args[1]};
            op.outputs = {y};
        } else if (ActivationFn fn; parse_activation(s.fn, fn)) {
            if (args.size() != 1 || !same(args[0], y))
                throw CompileError(s.line, s.fn + " works in place: " + s.fn + "(y) -> y");
            op.kind = TileOpKind::Activation;
            op.act = fn;
            op.outputs = {y};
        } else {
            throw CompileError(s.line, "unknown tile function '" + s.fn +
                                       "' (gemm, getrf, laswp, trsm_ll, trsm_ur, add, relu, gelu, silu, atan)");
        }
        if (s.fn != "gemm" && s.accumulate) throw CompileError(s.line, s.fn + " writes its result: '->', not '+->'");
        if (s.fn != "getrf" && s.fn != "laswp" && s.pivot) throw CompileError(s.line, s.fn + " takes no pivot");

        auto acc = acc_.find(yk);
        if (acc != acc_.end() && acc->second == AccState::Open && partial_.count(yk)) {
            merge_call(s, args, y, op);
            return;
        }
        if (acc != acc_.end() && acc->second == AccState::Open) {
            if (s.fn != "gemm")
                throw CompileError(s.line, "call " + s.fn + " on the open accumulator " + yk + ": an accumulator takes "
                                           "gemm '+->'; its epilogue goes on its store: store " + yk + " via " + s.fn +
                                           " @ fabric");
            if (!s.context.empty())
                throw CompileError(s.line, "an accumulating call's result stays in the fabric; place its epilogue on "
                                           "its store");
            // An output-stationary chain: the operands are fed; the result accumulates in the fabric.
            // Its first call takes the result's L2 slot (decision 1 of slot-credits-at-lca.md): the
            // result has a home before any compute.
            if (!results_.count(yk)) {
                results_[yk] = ResultSlot{take_l2(s.line, "acc " + yk + "'s result"), 0};
                result_l2_ = results_[yk].at;       // this call takes it: its credit, at the timed levels
            }
            for (std::size_t i = 0; i < args.size(); ++i) {
                TileOp feed;
                feed.kind = TileOpKind::Feed;
                feed.port_kind = PortKind::Input;
                feed.port = i == 0 ? "West" : "North";
                feed.inputs = {args[i]};
                deliver(args[i], s.line, s.fn, &feed);
            }
            emit(Action::Kind::Call, y, kNone, sink_.l0(op), &op, false, false, true);
            ++acc_calls_[yk];
            return;
        }
        if (acc != acc_.end())
            throw CompileError(s.line, "call " + s.fn + " writes " + yk + ", whose accumulator is closed; store it first");
        auto res = resident_.find(yk);
        if (res == resident_.end())
            throw CompileError(s.line, "call " + s.fn + " writes " + yk + ", which is neither resident nor an open "
                                       "accumulator");
        not_staged(s.line, "call " + s.fn + " writes", yk);
        std::vector<TileCoord> operands = args;
        if (std::none_of(args.begin(), args.end(), [&](const TileCoord& a) { return same(a, y); })) operands.push_back(y);
        for (const TileCoord& a : operands) deliver(a, s.line, s.fn);
        auto [drain_ctx, wb_ctx] = result_context(s, y);
        // The result's L2 slot, taken at the call: its Drain writes it, its Writeback reads it.
        const L2Address at = take_l2(s.line, "call " + s.fn + "'s result " + yk);
        const std::size_t sid = next_staging_++;
        result_l2_ = at;
        emit(Action::Kind::Call, y, kNone, sink_.l0(op), &op);
        record_stages(y, drain_ctx, wb_ctx);
        result_out(y, kNone, resident_.at(yk).id, false, std::move(drain_ctx), std::move(wb_ctx), at, sid);
        resident_.at(yk).dirty = true;
    }

    void store(const Stmt& s, const TileCoord& y) {
        const std::string k = y.to_string();
        auto acc = acc_.find(k);
        if (acc != acc_.end() && acc->second == AccState::Open)
            throw CompileError(s.line, "store " + k + " inside its own accumulator; store it after the acc block");
        if (acc != acc_.end() && acc->second == AccState::Late)
            throw CompileError(s.line, "store " + k + ": its late store is already pending");
        if (acc != acc_.end() && partial_.count(k)) {
            partial_out(s, y);
            return;
        }
        if (acc != acc_.end() && s.late && scaled(y))
            throw CompileError(s.line, "store " + k + " late: " + k + " is requantized on its way to memory, and a late "
                                       "store carries no stage; store it with `via scale(m, shift) @ combiner`");
        if (acc != acc_.end() && s.late) {
            if (!s.context.empty())
                throw CompileError(s.line, "store " + k + " late via ...: a late store carries no epilogue (it is "
                                           "emitted after the next accumulator, where its vectors' residency is not known)");
            acc->second = AccState::Late;
            late_.push_back(LateStore{&s, y, here(), late_seq_++});
            return;
        }
        if (acc != acc_.end()) {
            acc_out(s, y);
            return;
        }
        if (s.late)
            throw CompileError(s.line, "store " + k + " late: late defers an accumulator's store; a resident tile is "
                                       "stored where it is written");
        auto it = resident_.find(k);
        if (it == resident_.end()) throw CompileError(s.line, "store " + k + ": it is neither resident nor an accumulator");
        // An inherited tile may hold a result the operator before this one did not store: storing it
        // is how a later operator keeps the orchestrator's promise that a retained tile is stored.
        if (!it->second.dirty && !it->second.inherited)
            throw CompileError(s.line, "store " + k + ": nothing has written it since it was loaded");
        if (!s.context.empty())
            throw CompileError(s.line, "store " + k + " via ...: a resident tile's store is a DMA write, and the DMA has "
                                       "no vector unit; place the stages on the call that writes it");
        emit(Action::Kind::Store, y, it->second.id);
        it->second.dirty = false;
        it->second.inherited = false;
    }

    // An accumulator's store: out of the fabric -- drained, written back into an L3 slot for the
    // moment, stored, freed.
    void acc_out(const Stmt& s, const TileCoord& y) {
        const std::string k = y.to_string();
        need_slot(s.line, "store " + k + "'s writeback");
        auto [drain_ctx, wb_ctx] = result_context(s, y);
        check_scale(y, drain_ctx, wb_ctx, s.line, "store " + k, true);
        TileOp drain;
        drain.kind = TileOpKind::Drain;
        drain.port_kind = PortKind::Output;
        drain.port = "South";
        drain.outputs = {y};
        record_stages(y, drain_ctx, wb_ctx);
        const std::size_t d = sink_.l0(drain);
        const std::size_t id = next_residency_++;
        place(id, y);
        const ResultSlot r = results_.at(k);
        results_.erase(k);
        // Its staging is numbered as its slot opens, at the Drain: stagings open in order.
        result_out(y, d, id, true, std::move(drain_ctx), std::move(wb_ctx), r.at, next_staging_++);
        emit(Action::Kind::Store, y, id, d);
        emit(Action::Kind::Release, y, id, d);
        acc_.erase(k);
        acc_calls_.erase(k);
        dataflow_.erase(k);
    }

    // A result out of the fabric through its L2 slot: the Drain writes the slot (an L2Stage in the
    // trace), the Writeback reads it into its L3 slot, and an L2Release frees it.
    void result_out(const TileCoord& y, std::size_t d, std::size_t residency, bool opens, std::vector<csp::Stage> drain_ctx,
                    std::vector<csp::Stage> wb_ctx, const L2Address& at, std::size_t sid) {
        copy_ = true;
        emit(Action::Kind::Drain, y, kNone, d, nullptr, false, false, false, std::move(drain_ctx), at, sid);
        emit(Action::Kind::Writeback, y, residency, d, nullptr, opens, false, false, std::move(wb_ctx), at, sid);
        emit(Action::Kind::L2Release, y, kNone, kNone, nullptr, false, false, false, {}, at, sid);
        copy_ = false;
        give_l2(at);
    }

    // `retain y`: the residency ends without a Release -- its slot and the tile outlive the
    // program. A resident tile (written or not) keeps its slot; an accumulator is drained and
    // written back into a slot it keeps, with its epilogue on the way, and never stored.
    void retain(const Stmt& s, const TileCoord& y) {
        const std::string k = y.to_string();
        auto acc = acc_.find(k);
        if (acc != acc_.end()) {
            if (acc->second == AccState::Open)
                throw CompileError(s.line, "retain " + k + " inside its own accumulator; retain it after the acc block");
            if (acc->second == AccState::Late)
                throw CompileError(s.line, "retain " + k + ": its late store is pending");
            if (partial_.count(k))
                throw CompileError(s.line, "retain " + k + ": " + k + " is an L2 accumulator; retaining one is not "
                                           "built yet, so store it");
            if (scaled(y))
                throw CompileError(s.line, "retain " + k + ": " + k + " is requantized on its way to memory; retaining "
                                           "one is not built yet, so store it");
            need_slot(s.line, "retain " + k + "'s writeback");
            auto [drain_ctx, wb_ctx] = result_context(s, y);
            TileOp drain;
            drain.kind = TileOpKind::Drain;
            drain.port_kind = PortKind::Output;
            drain.port = "South";
            drain.outputs = {y};
            record_stages(y, drain_ctx, wb_ctx);
            const std::size_t d = sink_.l0(drain);
            const std::size_t id = next_residency_++;
            place(id, y);
            // Out through its result's L2 slot, as a store's result is, then retained in L3.
            const ResultSlot r = results_.at(k);
            results_.erase(k);
            result_out(y, d, id, true, std::move(drain_ctx), std::move(wb_ctx), r.at, next_staging_++);
            emit(Action::Kind::Retain, y, id, d);
            acc_.erase(acc);
            acc_calls_.erase(k);
            dataflow_.erase(k);
            retained_.insert(k);
            return;
        }
        auto it = resident_.find(k);
        if (it == resident_.end()) throw CompileError(s.line, "retain " + k + ": it is neither resident nor an accumulator");
        if (staged_.count(k))
            throw CompileError(s.line, "retain " + k + ": it is staged in L2 until its stage block ends");
        if (!s.context.empty())
            throw CompileError(s.line, "retain " + k + " via ...: a resident tile stays where it is, so nothing moves it "
                                       "to run the stages on; place them on the call that writes it");
        emit(Action::Kind::Retain, y, it->second.id);
        resident_.erase(it);
        retained_.insert(k);
    }
};

// ---- the trace sink: every action, into a CspProgram ----------------------------------------
class TraceSink {
public:
    explicit TraceSink(CspProgram& p) : p_(p) {}
    std::size_t l0(const TileOp& op) {
        p_.source.push(op);
        return p_.source.ops().size() - 1;
    }
    void emit(const Emission& e) {
        const Action& a = e.action;
        p_.actions.push_back(a);
        const std::size_t i = p_.actions.size() - 1;
        if (a.process != kNone) p_.processes[a.process].actions.push_back(i);
        if (a.staging != kNone) {
            if (e.opens_staging) {
                if (a.staging != p_.stagings.size()) throw std::logic_error("csp trace: stagings must open in order");
                Staging st;
                st.tile = a.tile;
                st.open = i;
                st.residency = a.residency;
                st.place = *a.l2;
                st.partial = a.merge != Merge::None;
                st.merges = st.partial ? 1 : 0;
                st.copy = a.copy;
                p_.stagings.push_back(st);
            } else if (a.merge != Merge::None) {
                ++p_.stagings.at(a.staging).merges;
            } else if (a.kind == Action::Kind::Feed) {
                ++p_.stagings.at(a.staging).feeds;
            } else if (a.kind == Action::Kind::L2Release) {
                p_.stagings.at(a.staging).release = i;
            }
        }
        if (a.residency == kNone) return;
        if (e.opens) {
            if (a.residency != p_.residencies.size())
                throw std::logic_error("csp trace: residencies must open in order");
            Residency r;
            r.tile = a.tile;
            r.open = i;
            r.loaded = e.loaded;
            r.inherited = a.kind == Action::Kind::Inherit;
            r.dirty = !e.loaded && !r.inherited;
            if (a.place) r.place = *a.place;
            r.pinned = e.pinned;
            p_.residencies.push_back(r);
            return;
        }
        Residency& r = p_.residencies.at(a.residency);
        switch (a.kind) {
            case Action::Kind::Move:      ++r.consumers; break;
            case Action::Kind::Store:     ++r.consumers; r.dirty = false; break;
            case Action::Kind::Writeback: r.dirty = true; break;
            case Action::Kind::Release:   r.release = i; break;
            case Action::Kind::Retain:    r.retained = true; break;
            default: break;
        }
    }
private:
    CspProgram& p_;
};

// ---- the stream: actions pulled one at a time ------------------------------------------------
//
// An interpreter calls next() when it is ready for the next action. The walker runs only as far
// as that action needs; the buffer holds the actions of one statement at most.
class ActionStream {
public:
    // The stream owns its program: the walker's frames point into it.
    // With a target, a context's stages are checked against the machine's sites.
    explicit ActionStream(Program ast, std::optional<Target> target = std::nullopt)
        : ast_(std::move(ast)), target_(std::move(target)), sink_(buffer_),
          walker_(ast_, sink_, target_ ? &*target_ : nullptr) {}
    ActionStream(const ActionStream&) = delete;
    ActionStream& operator=(const ActionStream&) = delete;

    const TileProgram& operands() const { return walker_.operands(); }
    std::size_t capacity() const { return walker_.capacity(); }
    std::size_t l2_slots() const { return walker_.l2_slots(); }   // the machine clause's `l2 = N`

    // The next action, or nullopt when the program has ended.
    std::optional<Emission> next() {
        while (buffer_.empty()) {
            if (!walker_.step() && buffer_.empty()) {
                if (!sink_.pending_.empty())
                    throw std::logic_error("csp stream: L0 ops recorded after the program's last action");
                return std::nullopt;
            }
        }
        Emission e = std::move(buffer_.front());
        buffer_.pop_front();
        ++emitted_;
        return e;
    }
    std::size_t emitted() const { return emitted_; }
    std::size_t buffered() const { return buffer_.size(); }   // bounded by one statement's actions

private:
    struct BufferSink {
        explicit BufferSink(std::deque<Emission>& b) : b_(b) {}
        // The stream carries the ops themselves, on the next action the walker emits.
        std::size_t l0(const TileOp& op) {
            pending_.push_back(op);
            return kNone;
        }
        void emit(const Emission& e) {
            b_.push_back(e);
            b_.back().l0 = std::move(pending_);
            pending_.clear();
        }
        std::deque<Emission>& b_;
        std::vector<TileOp> pending_;
    };
    Program ast_;
    std::optional<Target> target_;
    std::deque<Emission> buffer_;
    BufferSink sink_;
    Walker<BufferSink> walker_;
    std::size_t emitted_ = 0;
};

}  // namespace sw::kpu::program::csp::lang
