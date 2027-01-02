// ============================================================================
// tests/cycle/test_cycle_l2_ports.cpp
// The L2's BlockMover ports on the cycle core (#618, step 2b; docs/plans/noc-rework-mesh-periphery.md
// §7, decision 5): one port per BlockMover, and a concurrency manager that writes every port's head
// row whose bank has a port free, serializing only the rows that meet in a bank, counted per bank.
//
// Four BlockMovers (a DMM node's feeds a, b, x and its drain), each with its own L3 stand-in, its own
// links and its own credits, into one L2:
//   - four tiles whose rows land in different banks clock by clock: no bank conflict, and the four take
//     the time of one;
//   - the same four in slots whose rows meet in a bank: the conflicts counted, the time longer, every
//     value still written back bit for bit;
//   - a slot's credit, at its Release, goes to the port that runs the slot's next Move;
//   - the run is the same whatever order the movers are built in;
//   - the refusals: an action on a port the L2 does not have, an unconnected port;
//   - bank groups of two-port (1R1W) macros (l2.hpp's BANK GROUPS): two fills into slots of different groups never
//     meet in a bank, and two into one group do.
// One port is the single-tile system's, whose timing every other cycle test pins.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/compute/block_mover.hpp>
#include <sw/kpu/cycle/compute/combiner.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/l3_standin.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/simulator.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace sw::kpu::cycle;
using Catch::Matchers::ContainsSubstring;
using sw::kpu::isa::MatrixID;

namespace {

constexpr Picoseconds kLimit = 1'000'000'000;
constexpr std::uint64_t kIn = 0x10000, kOut = 0x400000;
constexpr std::uint32_t kRow = 256, kRows = 8;

TileID tile(std::uint32_t t) { return TileID{t % 2 ? MatrixID::B : MatrixID::A, t, 0, 0}; }

std::vector<std::uint8_t> row_bytes(std::uint32_t t, std::uint32_t r) {
    std::vector<std::uint8_t> v(kRow);
    for (std::uint32_t i = 0; i < kRow; ++i) v[i] = static_cast<std::uint8_t>(t * 41 + r * 19 + i * 5);
    return v;
}

// One Move, Writeback and Release of tile `t` into `slot`, on port `mover`.
void tile_through(L2Program& p, std::uint32_t t, std::uint32_t slot, std::uint32_t mover) {
    L2Action m = l2_move(slot, tile(t), kIn + std::uint64_t(t) * 0x10000, kRow, kRows);
    L2Action w = l2_writeback(slot, tile(t), kOut + std::uint64_t(t) * 0x10000, kRow, kRows);
    m.mover = w.mover = mover;
    p.push_back(m);
    p.push_back(w);
    p.push_back(l2_release(slot, tile(t)));
}

// `movers` BlockMovers, each with its own L3 stand-in, into one L2 of `slots` slots of `rows_per_slot`.
struct PortsRig {
    Simulator sim;
    Domain& kpu = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    Domain& l2d = sim.add_domain(Domain::from_ghz("l2", 0.25));
    L2* l2 = nullptr;
    std::vector<BlockMover*> bms;
    std::vector<L3Standin*> l3s;

    PortsRig(const L2Program& p, std::uint32_t movers, std::uint32_t slots, std::uint32_t rows_per_slot,
             bool reverse = false, std::uint32_t banks = 4, const std::function<void(L2::Config&)>& edit = {}) {
        L2::Config c;
        c.slots = slots;
        c.rows_per_slot = rows_per_slot;
        c.banks = banks;
        c.movers = movers;
        if (edit) edit(c);
        bms.assign(movers, nullptr);
        l3s.assign(movers, nullptr);
        auto build_mover = [&](std::uint32_t k) {
            l3s[k] = &sim.add<L3Standin>("l3." + std::to_string(k), kpu, 64);
            BlockMover::Config b{slots, rows_per_slot, kRow, 64, 2, 8};
            b.port = k;
            bms[k] = &sim.add<BlockMover>("bm." + std::to_string(k), kpu, b, p);
        };
        if (reverse)
            for (std::uint32_t k = movers; k-- > 0;) build_mover(k);
        else
            for (std::uint32_t k = 0; k < movers; ++k) build_mover(k);
        l2 = &sim.add<L2>("l2", l2d, c, p);
        for (std::uint32_t i = 0; i < movers; ++i) {
            const std::uint32_t k = reverse ? movers - 1 - i : i;
            const std::string n = std::to_string(k);
            auto& r3 = sim.link<L3RowRead>("bm." + n + "->l3 reads", *bms[k], *l3s[k], 2);
            auto& d3 = sim.link<Beat>("l3->bm." + n, *l3s[k], *bms[k], 2);
            auto& w3 = sim.link<Beat>("bm." + n + "->l3 writes", *bms[k], *l3s[k], 2);
            auto& w2 = sim.crossing<L2RowWrite>("bm." + n + "->l2 writes", *bms[k], *l2, 4);
            auto& r2 = sim.crossing<L2RowRead>("bm." + n + "->l2 reads", *bms[k], *l2, 4);
            auto& d2 = sim.crossing<L2RowData>("l2->bm." + n, *l2, *bms[k], 4);
            auto& cr = sim.crossing<SlotCredit>("l2 credits->bm." + n, *l2, *bms[k], slots, 2, 2);
            l3s[k]->connect(r3, d3, w3);
            bms[k]->connect(r3, d3, w3, w2, r2, d2, cr);
            l2->connect_mover(k, w2, r2, d2, cr);
        }
        sim.add_invariant("l2 slot credits", [this] { check_l2_slot_credits(bms, *l2); });
    }
    void load(std::uint32_t t, std::uint32_t mover) {
        for (std::uint32_t r = 0; r < kRows; ++r) l3s[mover]->load(kIn + std::uint64_t(t) * 0x10000 + r * kRow, row_bytes(t, r));
    }
    void check_written_back(std::uint32_t t, std::uint32_t mover) const {
        for (std::uint32_t r = 0; r < kRows; ++r) {
            CAPTURE(t, r);
            CHECK(l3s[mover]->peek(kOut + std::uint64_t(t) * 0x10000 + r * kRow, kRow) == row_bytes(t, r));
        }
    }
    [[nodiscard]] std::uint64_t conflicts() const {
        std::uint64_t n = 0;
        for (const auto& b : l2->banks()) n += b.stalls;
        return n;
    }
};

// Tile k through slot k on port k, for k < movers.
struct Four {
    L2Program p;
    std::unique_ptr<PortsRig> r;
    Cycle cycles = 0;
    Four(std::uint32_t movers, std::uint32_t rows_per_slot, std::uint32_t banks, bool reverse = false) {
        for (std::uint32_t k = 0; k < movers; ++k) tile_through(p, k, k, k);
        r = std::make_unique<PortsRig>(p, movers, 4, rows_per_slot, reverse, banks);
        for (std::uint32_t k = 0; k < movers; ++k) r->load(k, k);
        REQUIRE(r->sim.run_until_idle(kLimit));
        cycles = r->l2d.cycle();
        for (std::uint32_t k = 0; k < movers; ++k) r->check_written_back(k, k);
    }
};

}  // namespace

TEST_CASE("L2 ports: four BlockMovers write rows bound for different banks in the same clock", "[cycle][l2][ports]") {
    // Slot s's row k is in bank (s * rows_per_slot + k) mod banks: 8 rows a slot in 32 banks give each
    // slot banks of its own, so the four movers never meet in a bank.
    const Four one(1, 8, 32), four(4, 8, 32);
    CHECK(four.r->conflicts() == 0);
    CHECK(four.cycles == one.cycles);                       // four tiles in the time of one
    std::uint64_t writes = 0;
    for (const auto& b : four.r->l2->banks()) writes += b.writes;
    CHECK(writes == 4 * kRows);
}

TEST_CASE("L2 ports: rows that meet in a bank are serialized, and every conflict is counted", "[cycle][l2][ports]") {
    // 16 rows a slot in 4 banks put every slot's row k in bank k mod 4: the movers meet there.
    const Four free_banks(4, 8, 32), shared(4, 16, 4);
    CHECK(shared.r->conflicts() > 0);
    CHECK(shared.cycles > free_banks.cycles);
    // The conflicts are on the banks, each served its writes in turn.
    std::uint64_t writes = 0;
    for (const auto& b : shared.r->l2->banks()) writes += b.writes;
    CHECK(writes == 4 * kRows);
}

TEST_CASE("L2 ports: a slot's credit goes to the port that runs its next Move", "[cycle][l2][ports]") {
    // Slot 0 carries tile 0 on port 0, then tile 1 on port 2: port 2's Move waits for the credit of
    // the first tile's Release, which the L2 sends to port 2.
    L2Program p;
    tile_through(p, 0, 0, 0);
    tile_through(p, 1, 0, 2);
    PortsRig r(p, 4, 4, 16);
    r.load(0, 0);
    r.load(1, 2);
    CHECK_FALSE(r.bms[2]->holds(0));                        // at the start, slot 0's credit is port 0's
    CHECK(r.bms[0]->holds(0));
    REQUIRE(r.sim.run_until_idle(kLimit));
    r.check_written_back(0, 0);
    r.check_written_back(1, 2);
    CHECK(r.bms[0]->counts().completions == 2);             // its Move and Writeback
    CHECK(r.bms[2]->counts().completions == 2);
    CHECK(r.bms[1]->counts().completions == 0);
    CHECK(r.l2->releases() == 2);
    CHECK(r.bms[0]->holds(0));                              // the last Release: no Move follows, port 0
}

TEST_CASE("L2 ports: a Writeback reads its own residency, not an earlier one of the same tile", "[cycle][l2][ports]") {
    // Tile 0 into slot 0 on port 0, written back and released; then tile 0 again, from other bytes,
    // into slot 0 on port 1, written back on port 2. Port 2 starts at once, while the slot still holds
    // the first residency: it must wait for the second.
    constexpr std::uint64_t kSecondIn = 0x200000, kSecondOut = 0x600000;
    L2Program p;
    tile_through(p, 0, 0, 0);
    L2Action m = l2_move(0, tile(0), kSecondIn, kRow, kRows);
    L2Action w = l2_writeback(0, tile(0), kSecondOut, kRow, kRows);
    m.mover = 1;
    w.mover = 2;
    p.push_back(m);
    p.push_back(w);
    p.push_back(l2_release(0, tile(0)));
    PortsRig r(p, 4, 4, 16);
    r.load(0, 0);
    for (std::uint32_t k = 0; k < kRows; ++k) r.l3s[1]->load(kSecondIn + k * kRow, row_bytes(7, k));
    REQUIRE(r.sim.run_until_idle(kLimit));
    r.check_written_back(0, 0);
    for (std::uint32_t k = 0; k < kRows; ++k) {
        CAPTURE(k);
        CHECK(r.l3s[2]->peek(kSecondOut + k * kRow, kRow) == row_bytes(7, k));   // the second residency's bytes
    }
    CHECK(r.l2->releases() == 2);
}

TEST_CASE("L2 ports: the feed check models each port's own order", "[cycle][l2][ports]") {
    // Port 0 moves A into slot 0 and, after A's Release, C; port 1 moves B into slot 1. One command reads
    // A and B. In program order Move C comes before Move B: one queue would leave B behind C, C behind
    // A's Release, and the Release behind the command, which needs B. Ports of their own complete it.
    const TileID a{MatrixID::A, 0, 0, 0}, b{MatrixID::B, 0, 0, 0}, c{MatrixID::A, 1, 0, 0};
    auto on = [](L2Action x, std::uint32_t port) {
        x.mover = port;
        return x;
    };
    const auto program = [&](std::uint32_t b_port) {
        return L2Program{on(l2_move(0, a, kIn, kRow, 1), 0), l2_feed(0, a, 1), l2_release(0, a),
                         on(l2_move(0, c, kIn, kRow, 1), 0), on(l2_move(1, b, kIn, kRow, 1), b_port),
                         l2_feed(1, b, 1), l2_release(1, b), l2_release(0, c)};
    };
    const StreamerCommand read_ab{{0, a, 0, 1}, {1, b, 0, 1}, 16, true, true, std::nullopt};
    CHECK_NOTHROW(check_feeds({read_ab}, program(1)));
    // On one port, B's Move is behind C's: the schedule cannot complete.
    CHECK_THROWS_WITH(check_feeds({read_ab}, program(0)), ContainsSubstring("the schedule cannot complete"));
}

TEST_CASE("L2 ports: a BlockMover checks its bus against its own port's actions only", "[cycle][l2][ports]") {
    // A 64-byte dense Move on port 1; port 0's bus is 128 bytes, which does not divide it.
    Simulator sim;
    Domain& kpu = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    L2Action m = l2_move_dense(0, tile(0), kIn, 1, 16, 4, false);   // 1 x 16 fp32: 64 bytes
    m.mover = 1;
    const L2Program p{m, l2_release(0, tile(0))};
    BlockMover::Config wide{4, 16, kRow, 128, 2, 8};
    wide.port = 0;
    CHECK_NOTHROW(sim.add<BlockMover>("bm.0", kpu, wide, p));
    BlockMover::Config narrow{4, 16, kRow, 64, 2, 8};
    narrow.port = 1;
    CHECK_NOTHROW(sim.add<BlockMover>("bm.1", kpu, narrow, p));
    // Its own action, on the wide bus, is refused.
    wide.port = 1;
    CHECK_THROWS_WITH(sim.add<BlockMover>("bm.1w", kpu, wide, p), ContainsSubstring("in 128-byte beats"));
}

TEST_CASE("L2 ports: the run is the same whatever order the movers are built in", "[cycle][l2][ports]") {
    const Four forward(4, 16, 4, false), backward(4, 16, 4, true);
    CHECK(forward.cycles == backward.cycles);
    CHECK(forward.r->conflicts() == backward.r->conflicts());
}

TEST_CASE("L2 merge: a merge goes into the live tile of its slot, its rows those of the tile", "[cycle][l2][merge]") {
    // validate_l2_program: a merge needs the slot to hold its tile, and as many rows.
    L2Program ok{l2_result(0, tile(0), 4), l2_merge(0, tile(0), 4), l2_release(0, tile(0))};
    CHECK_NOTHROW(validate_l2_program(ok, 2, 16, kRow, "test"));
    L2Program into_free{l2_merge(0, tile(0), 4)};
    CHECK_THROWS_WITH(validate_l2_program(into_free, 2, 16, kRow, "test"), ContainsSubstring("a merge into a slot that holds no tile"));
    L2Program other_tile{l2_result(0, tile(0), 4), l2_merge(0, tile(1), 4)};
    CHECK_THROWS_WITH(validate_l2_program(other_tile, 2, 16, kRow, "test"), ContainsSubstring("a merge into a slot that holds"));
    L2Program other_rows{l2_result(0, tile(0), 4), l2_merge(0, tile(0), 3)};
    CHECK_THROWS_WITH(validate_l2_program(other_rows, 2, 16, kRow, "test"), ContainsSubstring("a merge of 3 rows into a tile of 4"));
    // The slot protocol: a merge REACQUIREs a READY tile, never a FREE slot.
    sw::kpu::timing::SlotPool pool(1);
    CHECK_THROWS_AS(pool.reacquire(0, tile(0)), sw::kpu::timing::SlotFault);
    pool.acquire(0, tile(0));
    pool.signal(0, tile(0));
    pool.reacquire(0, tile(0));
    CHECK(pool.state(0) == sw::kpu::timing::SlotPool::State::Owned);
}

namespace {

// Stands in for the Combiner: pushes its tiles' rows into the L2's result link, one a clock, a tile only
// once `gate` says so.
class RowWriter : public Component {
public:
    struct Tile {
        std::uint32_t slot, rows;
        TileID tile;
        bool merge;
    };
    RowWriter(Domain& d, std::vector<Tile> tiles) : Component("rows", d), tiles_(std::move(tiles)) {}
    Link<L2RowWrite>* out = nullptr;
    std::function<bool(std::size_t)> gate = [](std::size_t) { return true; };
    void evaluate(Cycle now) override {
        if (t_ == tiles_.size() || !gate(t_) || !out->can_push(now)) return;
        const Tile& t = tiles_[t_];
        out->push(now, L2RowWrite{++id_, t.slot, row_, t.rows, t.tile, std::vector<std::uint8_t>(kRow, std::uint8_t(t_ + 1)), t.merge});
        counters().busy();
        if (++row_ == t.rows) {
            row_ = 0;
            ++t_;
        }
    }
    bool idle() const override { return t_ == tiles_.size(); }
    std::size_t written() const { return t_; }

private:
    std::vector<Tile> tiles_;
    std::size_t t_ = 0;
    std::uint32_t row_ = 0;
    std::uint64_t id_ = 0;
};

// Takes whatever arrives.
template <class T>
class Drain : public Component {
public:
    explicit Drain(Domain& d) : Component("drain", d) {}
    Link<T>* in = nullptr;
    void evaluate(Cycle now) override {
        while (in && in->can_pop(now)) in->pop(now);
    }
    bool idle() const override { return true; }
};

}  // namespace

TEST_CASE("L2 merge: a Release after a merge frees the merged tile, never the one before", "[cycle][l2][merge]") {
    // Result(C), Merge(C), Release(C): the Release waits for the merge's last row, though the Result's
    // residency has no consumers of its own. Before the fix it freed the slot at once, and the merge's
    // rows then faulted on a FREE slot.
    Simulator sim;
    Domain& l2d = sim.add_domain(Domain::from_ghz("l2", 0.25));
    const TileID c = tile(0);
    const L2Program p{l2_result(0, c, 4), l2_merge(0, c, 4), l2_release(0, c)};
    L2::Config cfg;
    cfg.slots = 2;
    cfg.rows_per_slot = 16;
    cfg.row_bytes = kRow;
    L2& l2 = sim.add<L2>("l2", l2d, cfg, p);
    RowWriter& w = sim.add<RowWriter>(l2d, std::vector<RowWriter::Tile>{{0, 4, c, false}, {0, 4, c, true}});
    // The merge's rows come well after the Result's: the Release must still wait for them.
    bool freed_early = false;
    w.gate = [&](std::size_t t) { return t == 0 || l2d.cycle() > 40; };
    auto& rows = sim.link<L2RowWrite>("rows", w, l2, 4);
    w.out = &rows;
    auto& dw = sim.add<Drain<L2RowWrite>>(l2d);
    auto& dr = sim.add<Drain<L2RowData>>(l2d);
    auto& dc = sim.add<Drain<SlotCredit>>(l2d);
    auto& bw = sim.link<L2RowWrite>("bm writes", dw, l2, 2);
    auto& br = sim.link<L2RowRead>("bm reads", dw, l2, 2);
    auto& bd = sim.link<L2RowData>("bm data", l2, dr, 2);
    auto& bc = sim.link<SlotCredit>("bm credits", l2, dc, 2);
    dr.in = &bd;
    dc.in = &bc;
    l2.connect(bw, br, bd, bc);
    l2.connect_combiner(rows);
    sim.add_invariant("not freed before the merge", [&] {
        if (w.written() < 2 && l2.releases() > 0) freed_early = true;
    });
    REQUIRE(sim.run_until_idle(kLimit));
    CHECK_FALSE(freed_early);
    CHECK(l2.releases() == 1);
    CHECK(l2.state(0) == L2::State::Free);
}

TEST_CASE("L2 merge: the feed check fires a merge only once its partial is staged", "[cycle][l2][merge]") {
    // A command whose merge partial P can only arrive after the command's own reads free a slot: the
    // hardware fires a merge on its staged partial, so this cannot run, and check_feeds says so (before
    // the fix it consumed the operands first and disagreed with the run).
    const TileID a{MatrixID::A, 0, 0, 0}, b{MatrixID::B, 0, 0, 0}, d{MatrixID::A, 1, 0, 0}, pt{MatrixID::C, 0, 0, 0};
    auto on = [](L2Action x, std::uint32_t port) {
        x.mover = port;
        return x;
    };
    const L2Program prog{on(l2_move(0, a, kIn, kRow, 1), 0), on(l2_move(1, b, kIn, kRow, 1), 1), l2_feed(0, a, 1),
                         l2_feed(1, b, 1), l2_release(0, a), on(l2_move(0, d, kIn, kRow, 1), 0),
                         on(l2_move(2, pt, kIn, kRow, 1), 0), l2_merge(2, pt, 1), l2_release(1, b), l2_release(0, d),
                         l2_release(2, pt)};
    StreamerCommand cmd{{0, a, 0, 1}, {1, b, 0, 1}, 16, true, true, StreamerCommand::Result{2, pt, {}, true}};
    CHECK_THROWS_WITH(check_feeds({cmd}, prog), ContainsSubstring("the schedule cannot complete"));
}

namespace {

// The Combiner alone on a vector command: rows into its L1 vector buffer, its result rows captured.
struct VectorRig {
    struct Feeder : Component {
        explicit Feeder(Domain& d) : Component("feeder", d) {}
        Link<VectorRow>* out = nullptr;
        std::vector<VectorRow> rows;
        std::size_t next = 0, limit = ~std::size_t{0};
        void evaluate(Cycle now) override {
            if (next < std::min(limit, rows.size()) && out->can_push(now)) out->push(now, rows[next++]);
        }
        bool idle() const override { return next >= std::min(limit, rows.size()); }
        void reset() override { next = 0; }
    };
    struct Capture : Component {
        explicit Capture(Domain& d) : Component("capture", d) {}
        Link<L2RowWrite>* in = nullptr;
        std::vector<L2RowWrite> got;
        void evaluate(Cycle now) override {
            while (in->can_pop(now)) got.push_back(in->pop(now));
        }
        bool idle() const override { return true; }
        void reset() override { got.clear(); }
    };
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    Feeder* feeder = nullptr;
    Capture* capture = nullptr;
    Combiner* combiner = nullptr;

    VectorRig(const StreamerCommand& c, const std::vector<std::vector<std::int32_t>>& rows) {
        feeder = &sim.add<Feeder>(d);
        capture = &sim.add<Capture>(d);
        combiner = &sim.add<Combiner>("combiner", d, Combiner::Config{4, 4, 64}, StreamerProgram{c});
        std::vector<Link<ArrayResult>*> north;
        for (int j = 0; j < 4; ++j) north.push_back(&sim.link<ArrayResult>("north" + std::to_string(j), *feeder, *combiner, 2));
        auto& a = sim.link<VectorRow>("vec A", *feeder, *combiner, 16);
        auto& b = sim.link<VectorRow>("vec B", *feeder, *combiner, 16);
        auto& w = sim.link<L2RowWrite>("writes", *combiner, *capture, 16);
        combiner->connect(north, w);
        combiner->connect_vector(a, b);
        feeder->out = &a;
        capture->in = &w;
        for (std::uint32_t r = 0; r < rows.size(); ++r) {
            std::vector<std::uint8_t> bytes(64, 0);
            for (std::size_t j = 0; j < rows[r].size(); ++j)
                for (int k = 0; k < 4; ++k) bytes[j * 4 + k] = static_cast<std::uint8_t>(std::uint32_t(rows[r][j]) >> (8 * k));
            feeder->rows.push_back(VectorRow{r + 1, 0, 'A', r, bytes});
        }
    }
    std::int32_t at(std::size_t row, std::size_t j) const {
        std::uint32_t v = 0;
        for (int k = 0; k < 4; ++k) v |= std::uint32_t(capture->got.at(row).bytes[j * 4 + k]) << (8 * k);
        return static_cast<std::int32_t>(v);
    }
};

StreamerCommand vector_command(StreamerCommand::Vector v, std::uint32_t rows, std::uint32_t k,
                               StreamerCommand::Epilogue e = {}) {
    StreamerCommand c{{0, tile(0), 0, rows}, {}, k, true, true, StreamerCommand::Result{1, tile(1), e, false}};
    c.vector = v;
    return c;
}

}  // namespace

TEST_CASE("Combiner vector: a rowsum with no width given sums its row of k words", "[cycle][combiner][vector]") {
    // in_cols 0 means k, the documented fallback: a 1-word rowsum of [7] is [7], not 0.
    VectorRig r(vector_command({StreamerCommand::Vector::Op::Rowsum, false, 0}, 1, 1), {{7}});
    REQUIRE(r.sim.run_until_idle(kLimit));
    REQUIRE(r.capture->got.size() == 1);
    CHECK(r.at(0, 0) == 7);
}

TEST_CASE("Combiner vector: an overwrite applies its epilogue, bias then ReLU", "[cycle][combiner][vector]") {
    VectorRig r(vector_command({StreamerCommand::Vector::Op::Sum, false}, 1, 2, {{1, 5}, true}), {{-3, 2}});
    REQUIRE(r.sim.run_until_idle(kLimit));
    REQUIRE(r.capture->got.size() == 1);
    CHECK(r.at(0, 0) == 0);   // -3 + 1, ReLU'd
    CHECK(r.at(0, 1) == 7);   // 2 + 5
    // An fp32 vector result takes no int32 epilogue: refused.
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    CHECK_THROWS_WITH(sim.add<Combiner>("c", d, Combiner::Config{4, 4, 64},
                                        StreamerProgram{vector_command({StreamerCommand::Vector::Op::Sum, true}, 1, 2, {{1, 5}, true})}),
                      ContainsSubstring("does not apply to"));
}

TEST_CASE("Combiner vector: a reset in a vertical box pass starts its line buffer afresh", "[cycle][combiner][vector]") {
    // BoxV of two rows, no halo: row 0 comes, the run stops waiting for row 1, the simulator resets, and
    // the rows come again. Before the fix the line buffer kept the first run's row 0, and the second
    // run's row 0 was a duplicate.
    VectorRig r(vector_command({StreamerCommand::Vector::Op::BoxV, false}, 2, 2), {{1, 2}, {3, 4}});
    r.feeder->limit = 1;
    for (int i = 0; i < 20; ++i) r.sim.step();
    r.sim.reset();
    r.feeder->limit = ~std::size_t{0};
    REQUIRE(r.sim.run_until_idle(kLimit));
    REQUIRE(r.capture->got.size() == 2);
    CHECK(r.at(0, 0) == 1 + 3);   // (0 + 1) + 3
    CHECK(r.at(1, 1) == 2 + 4);
}

TEST_CASE("L2 ports: the refusals", "[cycle][l2][ports]") {
    Simulator sim;
    Domain& l2d = sim.add_domain(Domain::from_ghz("l2", 0.25));
    L2Program p;
    tile_through(p, 0, 0, 3);
    L2::Config c;
    c.slots = 4;
    c.movers = 2;
    CHECK_THROWS_WITH(sim.add<L2>("l2", l2d, c, p), ContainsSubstring("runs on BlockMover port 3, of 2"));
    c.movers = 0;
    CHECK_THROWS_WITH(sim.add<L2>("l2b", l2d, c, L2Program{}), ContainsSubstring("BlockMover ports must be positive"));

    // A port left unconnected is named when the L2 runs.
    L2Program q;
    tile_through(q, 0, 0, 0);
    c.movers = 2;
    PortsRig r(q, 1, 4, 16);   // a rig of one mover...
    L2& wide = r.sim.add<L2>("l2.wide", r.l2d, c, q);   // ...and an L2 of two ports, port 1 never connected
    (void)wide;
    CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("BlockMover port 0 is not connected"));
}

namespace {
// Every access the L2 reports (#390): what the aflow recorder writes as the banks stream.
struct Accesses : L2::Observer {
    std::vector<L2::Access> got;
    std::vector<L2::SlotChange> slots;
    void on_access(const L2::Access& a) override { got.push_back(a); }
    void on_slot(const L2::SlotChange& c) override { slots.push_back(c); }
};
}  // namespace

TEST_CASE("L2 ports: the L2 reports each bank access where a port serves it, its conflicts its own (#390)",
          "[cycle][l2][ports][aflow]") {
    // Four tiles whose rows meet in a bank (16 rows a slot in 4 banks), as above: conflicts on every bank.
    L2Program p;
    for (std::uint32_t k = 0; k < 4; ++k) tile_through(p, k, k, k);
    PortsRig r(p, 4, 4, 16, false, 4);
    for (std::uint32_t k = 0; k < 4; ++k) r.load(k, k);
    Accesses seen;
    r.l2->observe(&seen);
    REQUIRE(r.sim.run_until_idle(kLimit));
    for (std::uint32_t k = 0; k < 4; ++k) r.check_written_back(k, k);
    const L2::Config& c = r.l2->config();
    REQUIRE(r.conflicts() > 0);
    // The accesses are the counters, bank by bank: reads, writes, and each client's conflicts.
    std::vector<L2::BankStats> sum(c.banks);
    std::map<std::tuple<std::uint32_t, Cycle, bool>, std::uint32_t> served;   // (bank, clock, write) -> accesses
    for (const L2::Access& a : seen.got) {
        CAPTURE(a.bank, a.served, a.write, a.port, a.slot, a.row);
        REQUIRE(a.bank < c.banks);
        CHECK(a.bank == r.l2->bank(a.slot, a.row));   // its row's bank
        CHECK(a.requested <= a.served);
        CHECK(a.stalls <= a.served - a.requested);   // a conflict is a clock it stood waiting
        if (a.stalls > 0) {
            CHECK(a.last_stall >= a.requested);
            CHECK(a.last_stall < a.served);
        } else {
            CHECK(a.last_stall == L2::kNoStall);
        }
        CHECK(a.port < c.movers);
        CHECK(a.client == (a.write ? L2::Waiter::MoverWrite : L2::Waiter::WritebackRead));
        CHECK(a.tile == tile(a.port));   // port k runs tile k
        (a.write ? sum[a.bank].writes : sum[a.bank].reads) += 1;
        sum[a.bank].stalls += a.stalls;
        sum[a.bank].waited[static_cast<std::size_t>(a.client)] += a.stalls;
        ++served[{a.bank, a.served, a.write}];
    }
    CHECK(seen.got.size() == 2 * 4 * kRows);   // every row written and read back, once
    for (std::uint32_t b = 0; b < c.banks; ++b) {
        CAPTURE(b);
        const L2::BankStats& k = r.l2->banks()[b];
        CHECK(sum[b].reads == k.reads);
        CHECK(sum[b].writes == k.writes);
        CHECK(sum[b].stalls == k.stalls);
        CHECK(sum[b].waited == k.waited);
    }
    for (const auto& [key, n] : served) CHECK(n <= (std::get<2>(key) ? c.write_ports : c.read_ports));
    // In the clock a write last waited, its bank's write ports were all taken.
    for (const L2::Access& a : seen.got)
        if (a.write && a.stalls > 0) CHECK(served[{a.bank, a.last_stall, true}] == c.write_ports);

    SECTION("observing changes nothing the L2 does") {
        PortsRig plain(p, 4, 4, 16, false, 4);
        for (std::uint32_t k = 0; k < 4; ++k) plain.load(k, k);
        REQUIRE(plain.sim.run_until_idle(kLimit));
        CHECK(plain.l2d.cycle() == r.l2d.cycle());
        CHECK(plain.conflicts() == r.conflicts());
    }
}

TEST_CASE("L2 ports: the L2 reports each slot-pool operation, its state before and after (#390 step 2)",
          "[cycle][l2][ports][aflow]") {
    using State = L2::State;
    using Op = L2::SlotOp;
    // Slot 0 carries tile 0 then tile 1 (its credit passes from port 0 to port 2); slots 1 and 2 one tile each.
    L2Program p;
    tile_through(p, 0, 0, 0);
    tile_through(p, 1, 0, 2);
    tile_through(p, 2, 1, 1);
    tile_through(p, 3, 2, 3);
    PortsRig r(p, 4, 4, 16);
    for (std::uint32_t t = 0; t < 4; ++t) r.load(t, t);
    Accesses seen;
    r.l2->observe(&seen);
    REQUIRE(r.sim.run_until_idle(kLimit));
    std::map<std::uint32_t, State> state;   // a slot is FREE when the run starts
    std::map<std::uint32_t, TileID> holds;
    std::map<Op, std::size_t> ops;
    Cycle prev = 0;
    for (const L2::SlotChange& c : seen.slots) {
        CAPTURE(c.clock, c.slot, static_cast<int>(c.op), static_cast<int>(c.from), static_cast<int>(c.to));
        CHECK(c.clock >= prev);   // in the order the L2 made them
        prev = c.clock;
        const State before = state.count(c.slot) ? state[c.slot] : State::Free;
        CHECK(c.from == before);   // each starts where the slot's last left it
        switch (c.op) {
            case Op::Acquire: CHECK((c.from == State::Free && c.to == State::Owned)); holds[c.slot] = c.tile; break;
            case Op::Signal: CHECK((c.from == State::Owned && c.to == State::Ready)); break;
            case Op::Take: CHECK(((c.from == State::Ready || c.from == State::Reading) && c.to == State::Reading)); break;
            case Op::Done: CHECK((c.from == State::Reading && (c.to == State::Reading || c.to == State::Ready))); break;
            case Op::Release: CHECK((c.from == State::Ready && c.to == State::Free)); break;
            case Op::Reacquire: CHECK((c.from == State::Ready && c.to == State::Owned)); break;
        }
        CHECK(c.tile == holds[c.slot]);   // one tile from its acquire to its release
        state[c.slot] = c.to;
        ++ops[c.op];
    }
    for (const auto& [slot, st] : state) CHECK(st == State::Free);   // every tile released
    CHECK(ops[Op::Acquire] == r.l2->acquires());
    CHECK(ops[Op::Release] == r.l2->releases());
    CHECK(ops[Op::Acquire] == 4);
    CHECK(ops[Op::Signal] == 4);
    CHECK(ops[Op::Take] == 4);   // each tile's Writeback
    CHECK(ops[Op::Done] == 4);
}

// Design B (docs/plans/l2-bank-architecture.md §3.1): 16 banks of one read and one write port, in 4 groups of 4, two
// slots a group. Each fill's rows cycle over its group's 4 banks, one bank an L2 clock a row, so two fills into
// different groups are written in the same clocks, and two into one group take turns at its 4 write ports.
TEST_CASE("L2 ports: two fills into slots of different bank groups never meet in a bank", "[cycle][l2][ports][groups]") {
    const auto grouped = [](L2::Config& c) {
        c.read_ports = c.write_ports = 1;
        c.group = 4;
        c.slot_groups = {0, 0, 1, 1, 2, 2, 3, 3};
    };
    const auto two = [&](std::uint32_t second_slot) {
        L2Program p;
        tile_through(p, 0, 0, 0);
        tile_through(p, 1, second_slot, 1);
        PortsRig r(p, 2, 8, kRows, false, 16, grouped);
        r.load(0, 0);
        r.load(1, 1);
        REQUIRE(r.sim.run_until_idle(kLimit));
        r.check_written_back(0, 0);
        r.check_written_back(1, 1);
        for (std::uint32_t k = 0; k < kRows; ++k) {   // each row in its slot's group
            CHECK(r.l2->bank(0, k) == k % 4);
            CHECK(r.l2->bank(second_slot, k) == (second_slot / 2) * 4 + k % 4);
        }
        std::uint64_t writes_outside = 0;   // only the two groups' banks are written
        for (std::uint32_t b = 0; b < 16; ++b)
            if (b / 4 != 0 && b / 4 != second_slot / 2) writes_outside += r.l2->banks()[b].writes;
        CHECK(writes_outside == 0);
        return std::pair{r.conflicts(), r.l2d.cycle()};
    };
    const auto apart = two(2);   // slot 2: group 1
    const auto shared = two(1);  // slot 1: group 0, with slot 0
    CHECK(apart.first == 0);
    CHECK(shared.first > 0);
    CHECK(apart.second <= shared.second);
}

TEST_CASE("L2 ports: a grouped L2 refuses a map it cannot build", "[cycle][l2][ports][groups]") {
    const auto build = [](const std::function<void(L2::Config&)>& edit) {
        L2Program p;
        tile_through(p, 0, 0, 0);
        PortsRig r(p, 1, 8, kRows, false, 16, [&](L2::Config& c) {
            c.group = 4;
            c.slot_groups = {0, 0, 1, 1, 2, 2, 3, 3};
            edit(c);
        });
    };
    CHECK_NOTHROW(build([](L2::Config&) {}));
    CHECK_THROWS_WITH(build([](L2::Config& c) { c.group = 3; }), ContainsSubstring("do not divide its 16 banks"));
    CHECK_THROWS_WITH(build([](L2::Config& c) { c.group = 16, c.slot_groups.assign(8, 0); }),
                      ContainsSubstring("rows a multiple of 16"));
    CHECK_THROWS_WITH(build([](L2::Config& c) { c.bank_skew = true; }), ContainsSubstring("replace the bank skew"));
    CHECK_THROWS_WITH(build([](L2::Config& c) { c.slot_groups.pop_back(); }), ContainsSubstring("name 7 slots' groups"));
    CHECK_THROWS_WITH(build([](L2::Config& c) { c.slot_groups[5] = 4; }), ContainsSubstring("put slot 5 in group 4"));
    CHECK_THROWS_WITH(build([](L2::Config& c) { c.group = 0; }), ContainsSubstring("with no group size"));
}
