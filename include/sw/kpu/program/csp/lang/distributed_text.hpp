#pragma once
// ============================================================================
// include/sw/kpu/program/csp/lang/distributed_text.hpp
// The one bound CSP format, `csp 2` (#758; docs/plans/parametric-domain-flow-program.md §3.8): a program
// bound to a mesh, the flat machine being the 1x1 node. A reader and a printer: the printer writes what the
// reader reads, and reading it back gives the same program. (It was `dcsp 1`, #605, before the two formats
// became one; a `dcsp 1` text reads after its header is changed to `csp 2`, nothing else.)
//
//   csp 2
//   // one vector from DRAM to node 3 of a 2x2 mesh: in at edge node 0, then east, then south
//   program vector_to_node3 machine mesh(2x2) {
//     tensor A[16,16] int8 tile 16x16 in;
//
//     channel ld0 : dma[0, 0] -> l3[0] slots 0;
//     channel e01 : bm.E[0]   -> l3[1] slots 0;
//     channel s13 : bm.S[1]   -> l3[3] slots 0;
//
//     process dma[0, 0] { load A[0,0] to l3[0]:0 reads 1 via ld0; }
//     process bm.E[0]   { push A[0,0] from l3[0]:0 to l3[1]:0 reads 1 via e01; }
//     process bm.S[1]   { push A[0,0] from l3[1]:0 to l3[3]:0 reads 0 via s13; }
//   }
//
// COMPACT BODIES (A1). A process body is a list of statements: an action, or a loop over a numeric range,
//   for k in 0..4 { feed A[i,k] from l3[0]:(2*i + k) to l2[0]:k reads 1 via fa; }
// with `hi` excluded, nested as deep as wanted. Every integer an action takes (a tile's index, a slot's node or
// number, a reads or merges count, a DMA engine) is an expression: integers, the enclosing loops' variables, +, -
// and *, and parentheses. Its value must be a 32-bit count, 0 or more. The reader expands the loops into the
// process's actions, which every level executes; the process keeps its body as written (BodyStmt), so the
// printer writes the loops back. A body without loops is printed flat, one action a line. The actions and what
// they mean are distributed.hpp's.
//
// Errors are SyntaxError (lex.hpp), "csp line N: ...". Structure is checked after parsing
// (validate_structure), and reported with the action's line.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/lang/lex.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <utility>
#include <string>
#include <vector>

namespace sw::kpu::program::csp::lang {

inline constexpr const char* kDistributedVersion = "2";
// The longest run of L1 lanes the reader takes, l1[t].a:lo..hi (#962): past any array's side. The printer writes no
// longer one, so its text reads back.
inline constexpr long long kMaxLanes = 1 << 16;

// One action's text, as the printer writes it (no ';').
inline std::string action_text(const DistributedProgram& p, const MeshAction& a) {
    std::ostringstream o;
    const auto tile = [&](const TileCoord& t) {
        const MeshOperand* d = p.operand(t.operand);
        if (d && d->is_vector) return t.operand + "[" + std::to_string(t.ti) + "]";
        return t.operand + "[" + std::to_string(t.ti) + "," + std::to_string(t.tj) + "]";
    };
    const auto via = [&](std::size_t c) { return " via " + p.channels.at(c).name; };
    switch (a.kind) {
        case MeshAction::Kind::Load:
            o << "load " << tile(a.tile) << (a.rows.empty() ? "" : " gather " + a.rows + " by " + a.index) << " to "
              << a.to->to_string() << " reads " << a.reads << via(a.channel);
            break;
        case MeshAction::Kind::Push:
        case MeshAction::Kind::Feed:
        case MeshAction::Kind::Drain:
            o << (a.kind == MeshAction::Kind::Push ? "push " : a.kind == MeshAction::Kind::Feed ? "feed " : "drain ")
              << tile(a.tile) << " from " << a.from->to_string() << " to ";
            if (a.to) {
                o << a.to->to_string();
                if (a.permute)
                    o << " permute " << tile(*a.permute) << " from " << a.permute_from->to_string() << " as " << tile(*a.as);
                o << " reads " << a.reads;
            } else {
                o << p.channels.at(a.channel).destination();
            }
            o << via(a.channel);
            break;
        case MeshAction::Kind::Store:
            o << "store " << tile(a.tile) << (a.rows.empty() ? "" : " scatter " + a.rows + " by " + a.index) << via(a.channel);
            break;
        case MeshAction::Kind::Stream:   // #962: one vector, one L2 row, into a lane
            o << "stream " << tile(a.tile) << (a.vector && a.vector->column ? " col " : " row ")
              << (a.vector ? a.vector->index : 0u) << " from " << a.from->to_string() << " to " << a.to->to_string()
              << " reads " << a.reads;
            break;
        case MeshAction::Kind::Collect:   // #962: a receiver's tile, through the Combiner, into L2
            o << "collect " << tile(a.tile) << " from " << a.from->to_string() << " to " << a.to->to_string() << " reads "
              << a.reads << via(a.channel);
            break;
        case MeshAction::Kind::Call:
            o << "call " << a.op << "(";
            {
                const auto operand = [&](std::size_t i) {
                    return (a.arg_tile(i) ? tile(*a.arg_tile(i)) + " at " : std::string()) + a.args[i].to_string();
                };
                // The call's own operands, then its init's, then its epilogue's (printed with their stages).
                const std::size_t ep = std::min<std::size_t>(a.epilogue_operands(), a.args.size());
                const std::size_t own = a.args.size() - ep;
                const std::size_t n = a.init && own > 0 ? own - 1 : own;
                for (std::size_t i = 0; i < n; ++i) {
                    o << (i ? ", " : "") << operand(i);
                    // A run of consecutive lanes of one side, l1[t].a:lo..hi (#962): as the reader takes it.
                    std::size_t j = i;
                    const auto next = [&](std::size_t q) {
                        return q + 1 < n && a.args[q].is_lane() && !a.arg_tile(q) && !a.arg_tile(q + 1) &&
                               a.args[q + 1].pool == a.args[q].pool && a.args[q + 1].station == a.args[q].station &&
                               a.args[q + 1].node == a.args[q].node &&
                               std::uint64_t{a.args[q + 1].slot} == std::uint64_t{a.args[q].slot} + 1;
                    };
                    while (next(j) && j + 1 - i < static_cast<std::size_t>(kMaxLanes)) ++j;
                    if (j > i) {
                        o << ".." << (std::uint64_t{a.args[j].slot} + 1);   // the end, excluded: past the 32-bit lane
                        i = j;
                    }
                }
                o << ")";
                if (a.init && own > 0) o << " init " << operand(own - 1);
            }
            if (a.accumulate) o << " acc " << a.to->to_string();
            else
                o << " to " << tile(a.tile) << " at " << a.to->to_string()
                  << (a.merges ? " merges " + std::to_string(a.merges) : std::string()) << " reads " << a.reads
                  << (a.to2 ? ", " + tile(*a.tile2) + " at " + a.to2->to_string() + " reads " + std::to_string(a.reads2)
                            : std::string())
                  << (a.channel == kNoChannel ? std::string() : via(a.channel));   // into an L1 receiver: none (#962)
            break;
    }
    // Its epilogue (#759): `then` its stages, each with its operands, the action's last.
    if (!a.epilogue.empty()) {
        std::size_t at = a.args.size() - std::min<std::size_t>(a.epilogue_operands(), a.args.size());
        const auto operand = [&](std::size_t i) {
            return (a.arg_tile(i) ? tile(*a.arg_tile(i)) + " at " : std::string()) + a.args.at(i).to_string();
        };
        o << " then ";
        for (std::size_t k = 0; k < a.epilogue.size(); ++k) {
            const EpilogueStage& st = a.epilogue[k];
            o << (k ? ", " : "") << st.op;
            if (st.op == "add") o << "(" << operand(at++) << ")";
            else if (st.op == "scale" && st.operands == 2) {
                o << "(" << operand(at) << ", " << operand(at + 1) << ")";
                at += 2;
            } else if (st.op == "scale") o << "(" << st.m << ", " << st.shift << ")";
        }
    }
    return o.str();
}

// A process's actions, flat: one a line, as the printer writes a body without loops.
inline std::string flat_actions(const DistributedProgram& p, const MeshProcess& pr) {
    std::string out;
    for (std::size_t ai : pr.actions) out += "    " + action_text(p, p.actions.at(ai)) + ";\n";
    return out;
}

// What a compact body depends on, as read: its actions, flat, and the names its text may use (the channels and
// operands, which a zero-trip body names without expanding). A body is printed only while this is unchanged.
inline std::string body_context(const DistributedProgram& p, const MeshProcess& pr) {
    std::string s = flat_actions(p, pr) + "\n// names:";
    for (const MeshChannel& c : p.channels) s += " " + c.name;
    s += " |";
    for (const MeshOperand& o : p.operands) s += " " + o.name;
    return s;
}

class DistributedParser {
public:
    explicit DistributedParser(const std::string& src) : t_(lex(src)) {}

    DistributedProgram parse() {
        DistributedProgram p;
        if (word("dcsp"))   // the mesh form before the two formats became one: the same text under a new header
            throw SyntaxError(line(), "'dcsp 1' is now 'csp 2', the one bound format: change the header, nothing else");
        expect_word("csp");
        const std::string v = take().text;
        if (v != kDistributedVersion)
            throw SyntaxError(line(), "this reader reads csp " + std::string(kDistributedVersion) + ", the bound format, not csp " + v +
                                          (v == "1" || v.rfind("1.", 0) == 0 ? " (the flat format, retired: its programs are csp 2 now, tests/program/csp2)" : ""));
        expect_word("program");
        p.name = ident("a program name");
        expect_word("machine");
        expect_word("mesh");
        expect("(");
        p.rows = dim("the mesh's rows");
        expect("x");
        p.cols = dim("the mesh's columns");
        expect(")");
        expect("{");
        while (word("tensor") || word("vector")) p.operands.push_back(operand());
        while (word("channel")) channel(p);
        while (word("preload")) preload(p);
        while (word("process")) process(p);
        expect("}");
        if (peek().kind != Token::Kind::End) throw SyntaxError(line(), "text after the program");
        if (const std::string bad = validate_structure(p); !bad.empty())
            throw SyntaxError(first_line_, "csp 2 program " + p.name + ": " + bad);
        return p;
    }

private:
    std::vector<Token> t_;
    std::size_t at_ = 0;
    int first_line_ = 1;
    std::map<std::string, long long> env_;   // the enclosing loops' variables and their values now
    // Parsing a zero-trip loop's body: its syntax is checked, nothing is evaluated or added.
    bool dry_ = false;
    // Every loop iteration the program's expansion runs, empty bodies' included, against a budget.
    static constexpr std::uint64_t kMaxIterations = 10'000'000;
    std::uint64_t iterations_ = 0;

    const Token& peek() const { return t_[at_]; }
    int line() const { return peek().line; }
    bool sym(const char* s) const { return peek().kind == Token::Kind::Sym && peek().text == s; }
    bool word(const char* s) const { return peek().kind == Token::Kind::Ident && peek().text == s; }
    Token take() { return t_[at_ < t_.size() - 1 ? at_++ : at_]; }
    void expect(const char* s) {
        if (!sym(s)) throw SyntaxError(line(), std::string("expected '") + s + "', found '" + peek().text + "'");
        take();
    }
    void expect_word(const char* s) {
        if (!word(s)) throw SyntaxError(line(), std::string("expected '") + s + "', found '" + peek().text + "'");
        take();
    }
    std::string ident(const char* what) {
        if (peek().kind != Token::Kind::Ident) throw SyntaxError(line(), std::string("expected ") + what + ", found '" + peek().text + "'");
        return take().text;
    }
    // An expression (A1): integers, the enclosing loops' variables, +, - and *, and parentheses, evaluated now.
    // Wide enough that a 32-bit count times another cannot wrap; each step is range-checked.
    static constexpr long long kExprBound = 1LL << 40;
    long long checked(long long v, int ln, const char* what) const {
        if (v > kExprBound || v < -kExprBound)
            throw SyntaxError(ln, std::string(what) + ": an expression past " + std::to_string(kExprBound) + " in magnitude");
        return v;
    }
    long long primary(const char* what) {
        const int ln = line();
        if (sym("(")) {
            take();
            const long long v = expr(what);
            expect(")");
            return v;
        }
        if (peek().kind == Token::Kind::Int) {
            const std::string s = take().text;
            long long v = 0;
            for (char c : s) v = checked(v * 10 + (c - '0'), ln, what);
            return v;
        }
        if (peek().kind == Token::Kind::Ident) {
            const std::string n = peek().text;
            const auto it = env_.find(n);
            if (it == env_.end())
                throw SyntaxError(ln, std::string("expected ") + what + ", found '" + n + "' (not a loop variable here)");
            take();
            return it->second;
        }
        throw SyntaxError(ln, std::string("expected ") + what + ", found '" + peek().text + "'");
    }
    long long term(const char* what) {
        long long v = primary(what);
        while (sym("*")) {
            const int ln = line();
            take();
            const long long r = primary(what);
            // Checked before multiplying: two bounded operands' product could pass a long long.
            if (r != 0 && (v < 0 ? -v : v) > kExprBound / (r < 0 ? -r : r))
                throw SyntaxError(ln, std::string(what) + ": an expression past " + std::to_string(kExprBound) + " in magnitude");
            v = checked(v * r, ln, what);
        }
        return v;
    }
    long long expr(const char* what) {
        long long v = term(what);
        while (sym("+") || sym("-")) {
            const int ln = line();
            const bool plus = take().text == "+";
            const long long r = term(what);
            v = checked(plus ? v + r : v - r, ln, what);
        }
        return v;
    }
    // Every count and index here is 32-bit: the value's bound is the type's.
    std::uint64_t integer(const char* what) {
        const int ln = line();
        const long long v = expr(what);
        if (dry_) return 0;   // a zero-trip body: its syntax only
        if (v < 0 || v > static_cast<long long>(std::numeric_limits<std::uint32_t>::max()))
            throw SyntaxError(ln, std::string(what) + " is " + std::to_string(v) + ": out of range (0 to " +
                                      std::to_string(std::numeric_limits<std::uint32_t>::max()) + ")");
        return static_cast<std::uint64_t>(v);
    }
    Dim dim(const char* what) { return static_cast<Dim>(integer(what)); }

    // tensor A[16,16] int8 tile 16x16 in;   vector b[16] int32 tile 16 in;
    MeshOperand operand() {
        MeshOperand o;
        o.is_vector = take().text == "vector";
        o.name = ident("an operand name");
        expect("[");
        o.rows = dim("its rows");
        if (!o.is_vector) {
            expect(",");
            o.cols = dim("its columns");
        } else {
            o.cols = 1;
        }
        expect("]");
        if (!word("tile") && !word("acc")) o.type = ident("a number system or 'tile'");
        if (word("acc")) {   // computed in another number system until an epilogue's scale (#759)
            take();
            o.acc = ident("the number system it accumulates in");
        }
        expect_word("tile");
        o.tile_rows = dim("its tile's rows");
        if (!o.is_vector) {
            expect("x");
            o.tile_cols = dim("its tile's columns");
        } else {
            o.tile_cols = 1;
        }
        o.io = ident("in, out, inout or temp");
        if (o.io != "in" && o.io != "out" && o.io != "inout" && o.io != "temp")
            throw SyntaxError(line(), "'" + o.io + "': in, out, inout or temp");
        expect(";");
        return o;
    }

    // dma[m, e]  |  bm.N[t] ... bm.c[t]  |  cf[t]
    ProcessId process_id() {
        const int ln = line();
        const std::string n = ident("a process: dma[m, e], bm.<N|E|S|W|a|b|x|c>[t], cf[t], str[t] or cmb[t]");
        const auto r = role_from(n);
        if (!r)
            throw SyntaxError(ln, "'" + n + "' is not a process: dma, bm.N, bm.E, bm.S, bm.W, bm.a, bm.b, bm.x, bm.c, cf, str or cmb");
        ProcessId id;
        id.role = *r;
        expect("[");
        if (*r == Role::Dma) {
            id.mc = dim("the memory controller");
            expect(",");
            id.engine = dim("the DMA engine");
        } else {
            id.node = dim("the node");
        }
        expect("]");
        return id;
    }

    // l3[t]:s  |  l2[t]:s  |  l1[t].a:m  |  l1[t].b:m  |  l1[t].north  |  l1[t].east  |  l1[t].south (#962)
    SlotRef slot() {
        const int ln = line();
        const std::string n = ident("a slot, l3[t]:s or l2[t]:s, or an L1 station, l1[t].a:m, l1[t].b:m or l1[t].<edge>");
        SlotRef s;
        if (n == "l3") s.pool = SlotRef::Pool::L3;
        else if (n == "l2") s.pool = SlotRef::Pool::L2;
        else if (n == "l1") s.pool = SlotRef::Pool::L1;
        else throw SyntaxError(ln, "'" + n + "' is not a slot pool: l3, l2 or l1");
        expect("[");
        s.node = dim("the node");
        expect("]");
        if (s.pool == SlotRef::Pool::L1) {
            expect(".");
            const int ls = line();
            const std::string st = ident("an L1 station: a, b (a lane), north, east or south (a receiver)");
            if (st == "a" || st == "b") {
                s.station = st == "a" ? SlotRef::Station::A : SlotRef::Station::B;
                expect(":");
                s.slot = static_cast<std::uint32_t>(integer("the lane"));
            } else if (st == "north" || st == "east" || st == "south") {
                s.station = st == "north" ? SlotRef::Station::North : st == "east" ? SlotRef::Station::East
                                                                                    : SlotRef::Station::South;
            } else {
                throw SyntaxError(ls, "'" + st + "' is not an L1 station: a, b (a lane), north, east or south (a receiver)");
            }
            return s;
        }
        expect(":");
        s.slot = static_cast<std::uint32_t>(integer("the slot"));
        return s;
    }

    // A call's operand: l2[t]:s, read by its slot alone, or X[i,j] at l2[t]:s, the tile that slot must hold; or an L1
    // lane, l1[t].a:m, or a run of them, l1[t].a:lo..hi (hi excluded, as a loop's), a pass's (#962).
    void call_operand(const DistributedProgram& p, MeshAction& a) {
        // A slot is l2[..]: or l3[..]: with ':' after its matching ']' (its node may be an expression), and an L1
        // station l1[..]. with '.'; a tile named l1, l2 or l3 is followed by 'at' instead.
        bool bare = false;
        if (peek().kind == Token::Kind::Ident && (peek().text == "l2" || peek().text == "l3" || peek().text == "l1") &&
            at_ + 1 < t_.size() && t_[at_ + 1].kind == Token::Kind::Sym && t_[at_ + 1].text == "[") {
            const char* after = peek().text == "l1" ? "." : ":";
            int depth = 0;
            for (std::size_t k = at_ + 1; k < t_.size() && t_[k].kind != Token::Kind::End; ++k) {
                if (t_[k].kind != Token::Kind::Sym) continue;
                if (t_[k].text == "[") ++depth;
                if (t_[k].text == "]" && --depth == 0) {
                    bare = k + 1 < t_.size() && t_[k + 1].kind == Token::Kind::Sym && t_[k + 1].text == after;
                    break;
                }
            }
        }
        if (bare) {
            const int ln = line();
            SlotRef s = slot();
            a.args.push_back(s);
            a.arg_tiles.emplace_back();
            if (s.is_lane() && sym("..")) {   // a run of lanes
                take();
                const long long hi = expr("the run's end lane");
                if (!dry_ && hi <= static_cast<long long>(s.slot))
                    throw SyntaxError(ln, "the lanes " + s.to_string() + ".." + std::to_string(hi) + " are an empty run");
                if (!dry_ && hi - 1 > static_cast<long long>(std::numeric_limits<std::uint32_t>::max()))
                    throw SyntaxError(ln, "the run of lanes from " + s.to_string() + " ends at " + std::to_string(hi) +
                                              ": its last lane is past the 32-bit lane index");
                if (!dry_ && hi - static_cast<long long>(s.slot) > kMaxLanes)
                    throw SyntaxError(ln, "the run of lanes from " + s.to_string() + " is longer than " +
                                              std::to_string(kMaxLanes) + " lanes, past any array's side");
                for (long long m = static_cast<long long>(s.slot) + 1; !dry_ && m < hi; ++m) {
                    s.slot = static_cast<std::uint32_t>(m);
                    a.args.push_back(s);
                    a.arg_tiles.emplace_back();
                }
            }
            return;
        }
        a.arg_tiles.emplace_back(tile(p));
        expect_word("at");
        a.args.push_back(slot());
    }

    // A[i, j]  |  b[i]
    TileCoord tile(const DistributedProgram& p) {
        TileCoord c;
        c.operand = ident("a tile");
        expect("[");
        c.ti = dim("the tile's row");
        if (sym(",")) {
            take();
            c.tj = dim("the tile's column");
        }
        expect("]");
        (void)p;
        return c;
    }

    std::size_t via(const DistributedProgram& p) {
        expect_word("via");
        const int ln = line();
        const std::string n = ident("a channel");
        const std::size_t c = p.channel_index(n);
        if (c == kNoChannel) throw SyntaxError(ln, "channel '" + n + "' is not declared");
        return c;
    }

    std::uint32_t reads() {
        expect_word("reads");
        return static_cast<std::uint32_t>(integer("the reads the residency serves"));
    }

    // channel e01 : bm.E[0] -> l3[1] slots 0, 1;     channel st0 : bm.N[0] -> dma[0, 0] credits 4;
    void channel(DistributedProgram& p) {
        take();
        MeshChannel c;
        c.name = ident("a channel name");
        expect(":");
        c.from = process_id();
        expect("->");
        const int ln = line();
        const std::string d = ident("l3[t], l2[t] or dma[m, e]");
        expect("[");
        if (d == "dma") {
            c.to = MeshChannel::To::Dma;
            c.mc = dim("the memory controller");
            expect(",");
            c.engine = dim("the DMA engine");
        } else if (d == "l3" || d == "l2") {
            c.to = d == "l3" ? MeshChannel::To::L3 : MeshChannel::To::L2;
            c.node = dim("the node");
        } else {
            throw SyntaxError(ln, "'" + d + "' is not a destination: l3[t], l2[t] or dma[m, e]");
        }
        expect("]");
        if (c.to == MeshChannel::To::Dma) {
            expect_word("credits");
            c.credits = static_cast<std::uint32_t>(integer("the store buffer's credits"));
        } else {
            expect_word("slots");
            c.slots.push_back(static_cast<std::uint32_t>(integer("a slot")));
            while (sym(",")) {
                take();
                c.slots.push_back(static_cast<std::uint32_t>(integer("a slot")));
            }
        }
        expect(";");
        if (p.channel_index(c.name) != kNoChannel) throw SyntaxError(ln, "channel " + c.name + " is declared twice");
        p.channels.push_back(c);
    }

    // preload A[0,0] to l3[1]:0 reads 1;   a tile in an L3 slot at time 0 (#1057)
    void preload(DistributedProgram& p) {
        MeshPreload pl;
        pl.line = line();
        take();
        pl.tile = tile(p);
        expect_word("to");
        pl.to = slot();
        pl.reads = reads();
        expect(";");
        p.preloads.push_back(pl);
    }

    void process(DistributedProgram& p) {
        take();
        MeshProcess pr;
        pr.id = process_id();
        expect("{");
        // The body as written, then executed: its loops expanded into the process's actions.
        std::size_t end = at_;
        std::vector<BodyStmt> body = capture(at_, end);
        const bool loops = std::any_of(body.begin(), body.end(), [](const BodyStmt& b) { return b.loop; });
        while (!sym("}")) statement(p, pr);
        expect("}");
        if (loops) {
            pr.body = std::move(body);
            pr.expanded = body_context(p, pr);   // what the body expanded to: the printer checks it is still so
        }
        p.processes.push_back(pr);
    }

    // One statement, executed: an action appended to the process, or a loop run over its range.
    void statement(DistributedProgram& p, MeshProcess& pr) {
        if (!word("for")) {
            MeshAction a = action(p);
            if (dry_) return;
            pr.actions.push_back(p.actions.size());
            p.actions.push_back(a);
            return;
        }
        const int ln = line();
        take();
        const std::string var = ident("a loop variable");
        if (env_.count(var)) throw SyntaxError(ln, "loop variable '" + var + "' is already an enclosing loop's");
        expect_word("in");
        const long long lo = expr("the loop's first value");
        expect("..");
        const long long hi = expr("the loop's end");
        expect("{");
        const std::size_t start = at_;
        if (lo >= hi || dry_) {   // no iterations (or inside one): the body's syntax, checked once, nothing added
            const bool was = dry_;
            dry_ = true;
            env_[var] = lo;
            while (!sym("}")) statement(p, pr);
            env_.erase(var);
            dry_ = was;
            expect("}");
            return;
        }
        for (long long v = lo; v < hi; ++v) {
            if (++iterations_ > kMaxIterations)
                throw SyntaxError(ln, "the program's loops run past " + std::to_string(kMaxIterations) +
                                      " iterations: a bound program is expanded in full");
            env_[var] = v;
            at_ = start;
            while (!sym("}")) statement(p, pr);
        }
        env_.erase(var);
        expect("}");
    }

    // The tokens' text, spaced as the printer writes it.
    static std::string join(const std::vector<Token>& t, std::size_t from, std::size_t to) {
        std::string out;
        for (std::size_t i = from; i < to; ++i) {
            const std::string& x = t[i].text;
            const bool tight_before = x == "," || x == ";" || x == "]" || x == ")" || x == ":" || x == "[";
            const bool tight_after = i > from && (t[i - 1].text == "[" || t[i - 1].text == "(" || t[i - 1].text == ":");
            if (i > from && !tight_before && !tight_after) out += ' ';
            out += x;
        }
        return out;
    }

    // The body as written, read without executing it: its statements, from `from` to the block's '}' (end: its
    // index). Only its shape is read here; statement() checks the rest.
    std::vector<BodyStmt> capture(std::size_t from, std::size_t& end) const {
        std::vector<BodyStmt> out;
        std::size_t i = from;
        const auto at = [&](std::size_t k) -> const Token& { return t_[std::min(k, t_.size() - 1)]; };
        const auto is = [&](std::size_t k, const char* x) { return at(k).text == x && at(k).kind != Token::Kind::End; };
        while (!(is(i, "}") && at(i).kind == Token::Kind::Sym) && at(i).kind != Token::Kind::End) {
            BodyStmt b;
            b.line = at(i).line;
            if (at(i).kind == Token::Kind::Ident && at(i).text == "for") {
                b.loop = true;
                b.var = at(i + 1).text;
                std::size_t k = i + 3;   // past 'for', the variable, 'in'
                const std::size_t lo = k;
                while (!is(k, "..") && at(k).kind != Token::Kind::End) ++k;
                b.lo = join(t_, lo, k);
                const std::size_t hi = ++k;
                while (!is(k, "{") && at(k).kind != Token::Kind::End) ++k;
                b.hi = join(t_, hi, k);
                std::size_t inner = k + 1;
                b.body = capture(inner, inner);
                i = inner + 1;   // past its '}'
            } else {
                const std::size_t s = i;
                while (!is(i, ";") && at(i).kind != Token::Kind::End) ++i;
                b.text = join(t_, s, i);
                ++i;   // past ';'
            }
            out.push_back(std::move(b));
        }
        end = i;
        return out;
    }

    // `gather E by idx` after a load's tile, `scatter W by jdx` after a store's (#616).
    void rows(MeshAction& a, const char* how) {
        if (!word(how)) return;
        take();
        a.rows = ident("the operand its rows come from or go to");
        expect_word("by");
        a.index = ident("its index vector");
    }

    // `then stage, stage, ...` (#759): add(x), relu, gelu, silu, atan, mxint8, mxfp8, scale(m, shift) or
    // scale(qm, qs); a stage's operands are appended to the action's.
    void epilogue(const DistributedProgram& p, MeshAction& a) {
        if (!word("then")) return;
        take();
        do {
            if (!a.epilogue.empty()) take();   // the ',' between stages
            const int ln = line();
            EpilogueStage st;
            st.op = ident("an epilogue stage: add, relu, gelu, silu, atan, mxint8, mxfp8 or scale");
            if (st.op == "add") {
                expect("(");
                call_operand(p, a);
                expect(")");
                st.operands = 1;
            } else if (st.op == "scale") {
                expect("(");
                // A per-channel operand is a tile or a slot, its name followed by '['; anything else is the
                // multiplier's expression (a loop variable included).
                const bool operand_next = peek().kind == Token::Kind::Ident && at_ + 1 < t_.size() &&
                                          t_[at_ + 1].kind == Token::Kind::Sym && t_[at_ + 1].text == "[";
                if (!operand_next) {   // a multiplier and a shift
                    // A signed multiplier, as the requantizer takes it: |m| < 2^31.
                    const int ln_m = line();
                    const long long m = expr("the scale's multiplier");
                    if (!dry_ && (m <= -(1LL << 31) || m >= (1LL << 31)))
                        throw SyntaxError(ln_m, "the scale's multiplier is " + std::to_string(m) + ": |m| < 2^31");
                    st.m = dry_ ? 1 : static_cast<std::int64_t>(m);
                    expect(",");
                    st.shift = static_cast<int>(integer("the scale's shift"));
                } else {                                            // per channel: two int32 vectors
                    call_operand(p, a);
                    expect(",");
                    call_operand(p, a);
                    st.operands = 2;
                }
                expect(")");
            } else if (st.op != "relu" && st.op != "gelu" && st.op != "silu" && st.op != "atan" && st.op != "mxint8" &&
                       st.op != "mxfp8") {
                throw SyntaxError(ln, "'" + st.op + "' is not an epilogue stage: add, relu, gelu, silu, atan, mxint8, mxfp8 or scale");
            }
            a.epilogue.push_back(st);
        } while (sym(","));
    }

    MeshAction action(const DistributedProgram& p) {
        MeshAction a;
        a.line = line();
        const std::string k = ident("an action: load, push, feed, drain, store, call, stream or collect");
        if (k == "stream") {   // #962: stream T row r (or col c) from l2[t]:s to l1[t].a:m reads n
            a.kind = MeshAction::Kind::Stream;
            a.tile = tile(p);
            const int ln = line();
            const std::string rc = ident("'row' or 'col': the tile's vector it streams");
            if (rc != "row" && rc != "col") throw SyntaxError(ln, "'" + rc + "': a stream names the tile's row or col");
            a.vector = MeshAction::Vector{rc == "col", static_cast<std::uint32_t>(integer("the row or column"))};
            expect_word("from");
            a.from = slot();
            expect_word("to");
            a.to = slot();
            a.reads = reads();
        } else if (k == "collect") {   // #962: collect T from l1[t].north to l2[t]:s reads n via ch [then stages]
            a.kind = MeshAction::Kind::Collect;
            a.tile = tile(p);
            expect_word("from");
            a.from = slot();
            expect_word("to");
            a.to = slot();
            a.reads = reads();
            a.channel = via(p);
            epilogue(p, a);   // the Combiner's stages, as it writes the tile into L2
        } else if (k == "load") {
            a.kind = MeshAction::Kind::Load;
            a.tile = tile(p);
            rows(a, "gather");
            expect_word("to");
            a.to = slot();
            a.reads = reads();
            a.channel = via(p);
        } else if (k == "push" || k == "feed" || k == "drain") {
            a.kind = k == "push" ? MeshAction::Kind::Push : k == "feed" ? MeshAction::Kind::Feed : MeshAction::Kind::Drain;
            a.tile = tile(p);
            expect_word("from");
            a.from = slot();
            expect_word("to");
            std::optional<std::pair<Dim, Dim>> engine;
            if (a.kind == MeshAction::Kind::Push && word("dma")) {      // out of the edge port, to a Store
                take();
                expect("[");
                const Dim mc = dim("the memory controller");
                expect(",");
                engine = std::make_pair(mc, dim("the DMA engine"));
                expect("]");
            } else {
                a.to = slot();
                // A permuted feed (docs/plans/lu-at-lca.md, step 4): its rows land in the pivot's order, and the
                // result, new values, takes a new name. `permute P[k] from l3[t]:s as T2`
                if (a.kind == MeshAction::Kind::Feed && word("permute")) {
                    take();
                    a.permute = tile(p);
                    expect_word("from");
                    a.permute_from = slot();
                    expect_word("as");
                    a.as = tile(p);
                }
                a.reads = reads();
            }
            a.channel = via(p);
            if (a.kind == MeshAction::Kind::Drain) epilogue(p, a);   // on the BlockMover's write to L3 (#759)
            if (engine) {
                const MeshChannel& c = p.channels[a.channel];
                // A zero-trip body's values are not evaluated (dry_): only the channel's kind is checked there.
                if (c.to != MeshChannel::To::Dma || (!dry_ && (c.mc != engine->first || c.engine != engine->second)))
                    throw SyntaxError(a.line, "the push names dma[" + std::to_string(engine->first) + ", " +
                                              std::to_string(engine->second) + "], but channel " + c.name + " goes to " +
                                              c.destination());
            }
        } else if (k == "store") {
            a.kind = MeshAction::Kind::Store;
            a.tile = tile(p);
            rows(a, "scatter");
            a.channel = via(p);
        } else if (k == "call") {
            a.kind = MeshAction::Kind::Call;
            a.op = ident("a tile function");
            expect("(");
            call_operand(p, a);
            while (sym(",")) {
                take();
                call_operand(p, a);
            }
            expect(")");
            if (word("init")) {   // a gemm's accumulators' start (#759): its last operand
                take();
                a.init = true;
                call_operand(p, a);
            }
            if (word("acc")) {
                take();
                a.accumulate = true;
                a.to = slot();
            } else {
                expect_word("to");
                a.tile = tile(p);
                expect_word("at");
                a.to = slot();
                if (word("merges")) {
                    take();
                    a.merges = static_cast<std::uint32_t>(integer("the merges the result expects"));
                }
                a.reads = reads();
                if (sym(",")) {   // a second result: getrf's pivot (docs/plans/lu-at-lca.md, step 3)
                    take();
                    a.tile2 = tile(p);
                    expect_word("at");
                    a.to2 = slot();
                    a.reads2 = reads();
                }
                // Into an L1 receiver (#962) the call names no channel: the receiver's one writer holds its credit.
                if (a.to->pool != SlotRef::Pool::L1 || word("via")) a.channel = via(p);
                epilogue(p, a);   // on the Combiner's write of the whole result (#759)
            }
        } else {
            throw SyntaxError(a.line, "'" + k + "' is not an action: load, push, feed, drain, store, call, stream or collect");
        }
        // Its operands' names, once every operand is read (its call's, its init's, its epilogue's): one a operand,
        // or none when it names none.
        bool named = false;
        for (const auto& t : a.arg_tiles) named |= t.has_value();
        if (!named) a.arg_tiles.clear();
        expect(";");
        return a;
    }
};

inline DistributedProgram parse_distributed(const std::string& text) { return DistributedParser(text).parse(); }

// The canonical text: one declaration or action per line, channels, then preloads, before processes, each in the
// program's own order; a process read with loops keeps them (BodyStmt), while its actions are still what they
// expanded to.
inline std::string print_distributed(const DistributedProgram& p) {
    std::ostringstream o;
    o << "csp " << kDistributedVersion << "\n";
    o << "program " << p.name << " machine mesh(" << p.rows << "x" << p.cols << ") {\n";
    for (const MeshOperand& d : p.operands) {
        if (d.is_vector)
            o << "  vector " << d.name << "[" << d.rows << "] " << d.type << (d.acc.empty() ? "" : " acc " + d.acc) << " tile "
              << d.tile_rows << " " << d.io << ";\n";
        else
            o << "  tensor " << d.name << "[" << d.rows << "," << d.cols << "] " << d.type << (d.acc.empty() ? "" : " acc " + d.acc)
              << " tile " << d.tile_rows << "x"
              << d.tile_cols << " " << d.io << ";\n";
    }
    if (!p.channels.empty()) o << "\n";
    for (const MeshChannel& c : p.channels) {
        o << "  channel " << c.name << " : " << c.from.to_string() << " -> " << c.destination();
        if (c.to == MeshChannel::To::Dma) {
            o << " credits " << c.credits;
        } else {
            o << " slots ";
            for (std::size_t i = 0; i < c.slots.size(); ++i) o << (i ? ", " : "") << c.slots[i];
        }
        o << ";\n";
    }
    if (!p.preloads.empty()) o << "\n";
    for (const MeshPreload& pl : p.preloads)
        o << "  preload " << pl.tile.to_string() << " to " << pl.to.to_string() << " reads " << pl.reads << ";\n";
    // A compact body, as written: its loops and its actions' text.
    const auto body = [&o](const std::vector<BodyStmt>& b, int depth, const auto& self) -> void {
        for (const BodyStmt& s : b) {
            o << std::string(std::size_t(depth) * 2, ' ');
            if (s.loop) {
                o << "for " << s.var << " in " << s.lo << ".." << s.hi << " {\n";
                self(s.body, depth + 1, self);
                o << std::string(std::size_t(depth) * 2, ' ') << "}\n";
            } else {
                o << s.text << ";\n";
            }
        }
    };
    for (const MeshProcess& pr : p.processes) {
        o << "\n  process " << pr.id.to_string() << " {\n";
        const std::string flat = flat_actions(p, pr);
        // The body as written, unless the actions were changed since it was read: then it no longer says them.
        if (!pr.body.empty() && body_context(p, pr) == pr.expanded) body(pr.body, 2, body);
        else o << flat;
        o << "  }\n";
    }
    o << "}\n";
    return o.str();
}

} // namespace sw::kpu::program::csp::lang
