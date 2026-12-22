// The movement ladder (#937): single-transformation programs, one data movement each, with their expected
// observations written by hand from the architecture, in a sidecar beside each program (tests/program/ladder/
// <rung>.expect.json; the user's decision, 2026-12-20). Every rung is checked at every level:
//   L-B   the held tiles are the named slots' (and their words the input tile's), the named free slots are free,
//         and the stored tiles are in DRAM, as the input's
//   L-T1  its legs, in order: leg, process, tile, the slot it fills
//   L-T2  its legs' transactions: leg, tile, 64-byte blocks, and each block's path of resources and verbs
//   L-CA  the machine runs it to the end, its values as L-B's
// An expectation is never read back from a run: a level that disagrees with one is a finding, at that level or in
// the expectation's reasoning. The sidecar's format is in tests/program/ladder/README.md.

#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/backdoor.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/csp/tile_values.hpp>
#include <sw/kpu/program/numeric.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace csp = sw::kpu::program::csp;
namespace platform = sw::kpu::program::platform;
using sw::kpu::program::TensorOperand;
using sw::kpu::program::TileCoord;
using sw::kpu::program::TileProgram;
using Leg = csp::DistributedTransactional::Leg;

const fs::path kLadder = "tests/program/ladder";

std::string text_of(const fs::path& f) {
    std::ifstream in(f, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// "l3[0]:5", "l1[0].a:5" (an L1 lane, #962) or "l1[0].north" (a receiver) -> the slot; "A[0,0]" -> the tile.
csp::SlotRef slot_of(const std::string& s) {
    using Station = csp::SlotRef::Station;
    csp::SlotRef r;
    r.pool = s.rfind("l2", 0) == 0 ? csp::SlotRef::Pool::L2 : s.rfind("l1", 0) == 0 ? csp::SlotRef::Pool::L1
                                                                                     : csp::SlotRef::Pool::L3;
    const auto lb = s.find('['), rb = s.find(']'), colon = s.find(':');
    REQUIRE((lb != std::string::npos && rb != std::string::npos));
    r.node = static_cast<sw::kpu::program::Dim>(std::stoul(s.substr(lb + 1, rb - lb - 1)));
    if (r.pool == csp::SlotRef::Pool::L1) {
        REQUIRE(s.size() > rb + 2);
        REQUIRE(s[rb + 1] == '.');
        const std::string st = s.substr(rb + 2, colon == std::string::npos ? std::string::npos : colon - rb - 2);
        const std::vector<std::pair<std::string, Station>> names{
            {"a", Station::A}, {"b", Station::B}, {"north", Station::North}, {"east", Station::East}, {"south", Station::South}};
        const auto it = std::find_if(names.begin(), names.end(), [&](const auto& n) { return n.first == st; });
        REQUIRE(it != names.end());
        r.station = it->second;
        REQUIRE((colon == std::string::npos) == (r.station != Station::A && r.station != Station::B));
        if (colon != std::string::npos) r.slot = static_cast<std::uint32_t>(std::stoul(s.substr(colon + 1)));
        return r;
    }
    REQUIRE(colon != std::string::npos);
    r.slot = static_cast<std::uint32_t>(std::stoul(s.substr(colon + 1)));
    return r;
}
TileCoord tile_of(const std::string& s) {
    const auto lb = s.find('['), comma = s.find(','), rb = s.find(']');
    REQUIRE((lb != std::string::npos && comma != std::string::npos && rb != std::string::npos));
    return TileCoord{s.substr(0, lb), static_cast<sw::kpu::program::Dim>(std::stoul(s.substr(lb + 1, comma - lb - 1))),
                     static_cast<sw::kpu::program::Dim>(std::stoul(s.substr(comma + 1, rb - comma - 1)))};
}
std::vector<float> tile_values(const TileProgram& t, const TileCoord& c) {
    return csp::extract_tile(t.operand(c.operand), c.ti, c.tj);
}

// The rungs: every program here, each with its sidecar (a program without one is a rung that checks nothing; a
// sidecar without its program fails to read it).
// A held tile as the sidecar states it. A plain string is a tile held as it was read. An object names the tile
// ("tile") and how its values follow from the inputs, worked out by hand:
//   "rows_of" + "order"  another tile's rows in an order (a permuted feed's, M4b; a pass's rows, M6 and M7): row i of
//                        the held tile is row order[i] of `rows_of`
//   "vector_of" + "row"  one row of a tile, as an L1 lane holds it (a stream's, M6); "col" for a column
//   "product_of"         [A, B]: the product of two tiles, each element its sum in the result's number system (M7a)
// and "relu": true takes each element's max with 0, in the held tile's number system (M7b, M7).
std::vector<float> stated_values(const TileProgram& in, const nlohmann::json& t) {
    namespace numeric = sw::kpu::program::numeric;
    if (t.is_string()) return tile_values(in, tile_of(t.get<std::string>()));
    std::vector<float> out;
    std::string type;   // the held tile's number system
    if (t.contains("rows_of") || t.contains("vector_of")) {
        const TileCoord c = tile_of(t.at(t.contains("rows_of") ? "rows_of" : "vector_of").get<std::string>());
        const TensorOperand& o = in.operand(c.operand);
        type = o.type;
        const std::vector<float> v = tile_values(in, c);
        const auto cols = static_cast<std::size_t>(o.col_end(c.tj) - o.col_begin(c.tj));
        const auto rows = static_cast<std::size_t>(o.row_end(c.ti) - o.row_begin(c.ti));
        std::vector<std::size_t> order;
        if (t.contains("order"))
            for (const auto& r : t.at("order")) order.push_back(r.get<std::size_t>());
        else if (t.contains("row")) order.push_back(t.at("row").get<std::size_t>());
        for (std::size_t r : order) {
            REQUIRE(r < rows);
            out.insert(out.end(), v.begin() + static_cast<std::ptrdiff_t>(r * cols),
                       v.begin() + static_cast<std::ptrdiff_t>((r + 1) * cols));
        }
        if (t.contains("col")) {
            const auto k = t.at("col").get<std::size_t>();
            REQUIRE(k < cols);
            for (std::size_t r = 0; r < rows; ++r) out.push_back(v[r * cols + k]);
        }
    } else {
        const auto& f = t.at("product_of");
        REQUIRE(f.size() == 2);
        const TileCoord ca = tile_of(f[0].get<std::string>()), cb = tile_of(f[1].get<std::string>());
        const TileCoord cc = tile_of(t.at("tile").get<std::string>());
        const TensorOperand &a = in.operand(ca.operand), &b = in.operand(cb.operand), &c = in.operand(cc.operand);
        type = c.type;
        const sw::kpu::program::Dim m = a.row_end(ca.ti) - a.row_begin(ca.ti), k = a.col_end(ca.tj) - a.col_begin(ca.tj);
        const sw::kpu::program::Dim n = b.col_end(cb.tj) - b.col_begin(cb.tj);
        REQUIRE(k == b.row_end(cb.ti) - b.row_begin(cb.ti));
        for (sw::kpu::program::Dim i = 0; i < m; ++i)
            for (sw::kpu::program::Dim j = 0; j < n; ++j) {
                double sum = 0;   // integers: exact in a double for these sizes
                for (sw::kpu::program::Dim x = 0; x < k; ++x)
                    sum += a.value(a.row_begin(ca.ti) + i, a.col_begin(ca.tj) + x) *
                           b.value(b.row_begin(cb.ti) + x, b.col_begin(cb.tj) + j);
                const numeric::Word w = numeric::encode(type, sum);
                float f32;
                std::memcpy(&f32, &w, sizeof f32);
                out.push_back(f32);
            }
    }
    if (t.value("relu", false))
        for (float& f : out) {
            numeric::Word w;
            std::memcpy(&w, &f, sizeof w);
            if (numeric::decode(type, w) < 0) {
                w = numeric::encode(type, 0.0);
                std::memcpy(&f, &w, sizeof f);
            }
        }
    return out;
}

// Bit equality: a move repeats no computation, so a tile arrives with its words unchanged (CLAUDE.md), and float
// equality would take a -0.0f for a +0.0f (CodeRabbit on #959).
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<std::string> rungs() {
    std::vector<std::string> v;
    for (const auto& e : fs::directory_iterator(kLadder))
        if (e.path().extension() == ".dcsp") {
            const std::string name = e.path().stem().string();
            CAPTURE(name);
            CHECK(fs::exists(kLadder / (name + ".expect.json")));
            v.push_back(name);
        }
    std::sort(v.begin(), v.end());
    return v;
}

}  // namespace

TEST_CASE("The movement ladder: each rung's one data movement, observed as stated at L-B, L-T1, L-T2 and L-CA (#937)",
          "[ladder][program][cycle]") {
    const std::vector<std::string> all = rungs();
    REQUIRE(all.size() >= 7);
    for (const std::string& name : all) {
        const fs::path ef = kLadder / (name + ".expect.json");
        if (!fs::exists(ef)) continue;   // failed in rungs()
        DYNAMIC_SECTION(name) {   // a rung's failures are its own; the others still run
        const nlohmann::json e = nlohmann::json::parse(text_of(ef));
        const std::string text = text_of(kLadder / (name + ".dcsp"));
        // A twin refused as it is read: its structure breaks the language's own rules.
        if (e.contains("refused") && e.at("refused").at("by").get<std::string>() == "parse") {
            const std::string what = e.at("refused").at("message").get<std::string>();
            CAPTURE(what);
            std::string got;
            try {
                (void)csp::lang::parse_distributed(text);
            } catch (const std::exception& x) {
                got = x.what();
            }
            CHECK(got.find(what) != std::string::npos);
            CHECK_FALSE(got.empty());
            continue;
        }
        const csp::DistributedProgram p = csp::lang::parse_distributed(text);
        const platform::DeviceSpecification d =
            platform::read_spec_file("tests/program/deploy/" + e.at("deck").get<std::string>()).device(0);
        // csp-check: a rung is a sound program on its deck; its negative twin is refused, by the rule it breaks.
        const std::vector<csp::DistributedViolation> v = csp::check_distributed(p, d);
        std::string why;
        for (const auto& x : v) why += x.rule + ": " + x.message + "\n";
        INFO(why);
        if (e.contains("refused")) {
            const auto& f = e.at("refused");
            REQUIRE(f.at("by").get<std::string>() == "csp-check");
            const std::string rule = f.at("rule").get<std::string>(), what = f.at("message").get<std::string>();
            CAPTURE(rule, what);
            CHECK(std::any_of(v.begin(), v.end(), [&](const csp::DistributedViolation& x) {
                return x.rule == rule && x.message.find(what) != std::string::npos;
            }));
            continue;
        }
        CHECK(v.empty());
        TileProgram in = csp::distributed_inputs(p, 3);
        // A tile the sidecar states as another's rows in an order gets distinct rows (CodeRabbit on #959): the inputs'
        // pattern repeats every nine rows, so a mover that swapped rows 4 and 13 would pass. Row r of the source holds
        // r * cols + c, wrapped into int8, so no two of its rows are alike.
        std::vector<nlohmann::json> stated;
        for (const auto& [at, t] : e.at("lb").at("held").items()) stated.push_back(t);
        for (const auto& t : e.at("lb").at("stored")) stated.push_back(t);
        for (const auto& t : stated) {
            if (t.is_string() || !(t.contains("rows_of") || t.contains("vector_of"))) continue;
            TensorOperand& o = in.operand(tile_of(t.at(t.contains("rows_of") ? "rows_of" : "vector_of").get<std::string>()).operand);
            for (sw::kpu::program::Dim r = 0; r < o.rows; ++r)
                for (sw::kpu::program::Dim c = 0; c < o.cols; ++c)
                    o.set_value(r, c, static_cast<double>(static_cast<long long>((r * o.cols + c) % 256) - 128));
        }

        // L-B: where the tiles are at the end.
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        // Every named held slot is checked below, so as many live slots as named means L-B holds no other tile
        // (CodeRabbit on #955: a stray copy in an unnamed slot would pass the named checks).
        CHECK(lb.values().slots().size() == e.at("lb").at("held").size());
        // An L1 station is read only through the harness's backdoor (#962's decision 2a): a rung that names one says
        // it is observed that way, and the reads are logged as the backdoor's.
        csp::backdoor::Log door;
        const auto held_at = [&](const std::string& at) -> std::optional<std::pair<std::string, std::vector<float>>> {
            const csp::SlotRef s = slot_of(at);
            if (s.pool != csp::SlotRef::Pool::L1) return lb.slot(s);
            const auto c = csp::backdoor::l1(lb.values(), s, door);
            if (!c) return std::nullopt;
            return std::make_pair(c->name, c->value);
        };
        for (const auto& [at, t] : e.at("lb").at("held").items()) {
            CAPTURE(at);
            if (slot_of(at).pool == csp::SlotRef::Pool::L1) CHECK(e.value("observed", std::string()) == "backdoor");
            const auto held = held_at(at);
            CHECK(held.has_value());
            if (!held) continue;
            CHECK(held->first == (t.is_string() ? t.get<std::string>() : t.at("tile").get<std::string>()));
            CHECK(same_bits(held->second, stated_values(in, t)));
        }
        for (const auto& at : e.at("lb").at("free")) {
            CAPTURE(at.get<std::string>());
            CHECK_FALSE(held_at(at.get<std::string>()).has_value());
        }
        for (const auto& t : e.at("lb").at("stored")) {
            const std::string name = t.is_string() ? t.get<std::string>() : t.at("tile").get<std::string>();
            CAPTURE(name);
            CHECK(same_bits(tile_values(lb.result(), tile_of(name)), stated_values(in, t)));
        }

        // L-T1: its legs, in its order.
        platform::DeploymentSpec one;
        one.devices = {d};
        csp::DistributedTransactional lt(one.device_view(0));
        lt.run(p, in, lb.executed());
        std::vector<std::string> got1, want1;
        for (const auto& r : lt.records())
            got1.push_back(std::string(csp::DistributedTransactional::name(r.leg)) + " " + r.process + " " +
                           r.tile.to_string() + " " + (r.slot ? r.slot->to_string() : std::string("-")));
        for (const auto& l : e.at("lt1"))
            want1.push_back(l.at("leg").get<std::string>() + " " + l.at("process").get<std::string>() + " " +
                            l.at("tile").get<std::string>() + " " +
                            (l.at("slot").is_null() ? std::string("-") : l.at("slot").get<std::string>()));
        CHECK(got1 == want1);

        // L-T2: each leg's blocks and their path.
        csp::Resources res(d, p.node_count());
        std::vector<std::string> got2, want2;
        for (const csp::LegPath& l : csp::decompose(p, in, lb.executed(), res)) {
            std::string s = std::string(csp::DistributedTransactional::name(l.leg)) + " " + l.tile.to_string() + " x" +
                            std::to_string(l.blocks) + ":";
            for (const csp::Hop& h : l.path) s += " " + h.resource.to_string() + " " + csp::name(h.verb) + ",";
            got2.push_back(s);
        }
        for (const auto& l : e.at("lt2")) {
            std::string s = l.at("leg").get<std::string>() + " " + l.at("tile").get<std::string>() + " x" +
                            std::to_string(l.at("blocks").get<std::uint32_t>()) + ":";
            for (const auto& h : l.at("path")) s += " " + h.get<std::string>() + ",";
            want2.push_back(s);
        }
        CHECK(got2 == want2);

        // L-T2's schedule: each leg's span, the makespan, and every transaction's start and finish, worked out by hand
        // from the decks' rates and the plan's rules (tests/program/ladder/lt2_by_hand.py, which writes this section;
        // never from a run). The paths above pass a schedule that runs the hops one after another, uses one DRAM
        // channel, or writes a permuted tile before it holds its pivot; these times do not.
        CHECK(e.contains("lt2_timed"));
        if (e.contains("lt2_timed")) {
            const nlohmann::json& w = e.at("lt2_timed");
            csp::DistributedResource rt(d);
            const auto sum = rt.run(p, in, lb.executed());
            CHECK(sum.makespan == w.at("makespan").get<csp::DistributedTransactional::Cycle>());
            std::vector<std::string> gotl, wantl;
            for (const auto& r : rt.records())
                gotl.push_back(std::string(csp::DistributedTransactional::name(r.leg)) + " " + r.tile.to_string() + " [" +
                               std::to_string(r.start) + ", " + std::to_string(r.finish) + ")");
            for (const auto& l : w.at("legs"))
                wantl.push_back(l.at("leg").get<std::string>() + " " + l.at("tile").get<std::string>() + " [" +
                                std::to_string(l.at("start").get<std::uint64_t>()) + ", " +
                                std::to_string(l.at("finish").get<std::uint64_t>()) + ")");
            CHECK(gotl == wantl);
            // In the run's order: leg by leg (a leg's side operands first), hop by hop, block by block. A time agrees
            // within 1e-3 cycle (the sidecar's four decimals); a disagreement shows both sides in full.
            const auto& tx = rt.transactions();
            const nlohmann::json& wt = w.at("transactions");
            CHECK(tx.size() == wt.size());
            std::vector<std::string> gott, wantt;
            for (std::size_t i = 0; i < std::min(tx.size(), wt.size()); ++i) {
                const auto& t = tx[i];
                const nlohmann::json& x = wt[i];
                const std::string g = std::string(csp::DistributedTransactional::name(t.txn.leg)) + " " +
                                      t.txn.tile.to_string() + " " + t.txn.resource.to_string() + " " +
                                      csp::name(t.txn.verb) + " b" + std::to_string(t.txn.block);
                const std::string k = x.at(0).get<std::string>() + " " + x.at(1).get<std::string>() + " " +
                                      x.at(2).get<std::string>() + " " + x.at(3).get<std::string>() + " b" +
                                      std::to_string(x.at(4).get<std::uint32_t>());
                const double ws = x.at(5).get<double>(), wf = x.at(6).get<double>();
                const bool same = g == k && std::abs(t.start - ws) <= 1e-3 && std::abs(t.finish - wf) <= 1e-3;
                gott.push_back(std::to_string(i) + ": " + g + " [" + std::to_string(t.start) + ", " + std::to_string(t.finish) + ")");
                wantt.push_back(same ? gott.back()
                                     : std::to_string(i) + ": " + k + " [" + std::to_string(ws) + ", " + std::to_string(wf) + ")");
            }
            CHECK(gott == wantt);
        }

        // L-CA: the machine runs it, its values L-B's.
        const sw::kpu::cycle::DistributedRun r = sw::kpu::cycle::run_distributed(p, d, in);
        INFO(r.failure);
        CHECK(r.ok == e.at("lca").at("ok").get<bool>());
        // A rung observed through the harness's backdoor (an L1 lane held to the end, M6) says so: L-CA's lanes are
        // compared with L-B's, one line each side for each held lane. No other rung reaches it.
        CHECK(r.backdoor.size() == 2 * e.at("lca").value("backdoor_lanes", std::size_t{0}));
        CHECK((e.value("observed", std::string()) == "backdoor") == e.at("lca").contains("backdoor_lanes"));
        }
    }
}

TEST_CASE("The movement ladder's sweep: M1, a load into every node and slot of the 1x1, 2x2 and 4x4, as the rules "
          "state (#937)", "[cycle][program][ladder]") {
    // One rung, generated across a table instead of a file a case. The expectations come from three rules, stated
    // here and not read from the code under test: a DMA engine reaches the mesh only at an edge node (D2), so an
    // interior node's load is refused; an L3 slot s is in bank s % banks; and dma[c, e] reads memory controller c.
    // Every accepted case holds the input tile in its slot at L-B, takes one load leg at L-T1, four 64-byte blocks
    // memory[c] -> dma[c, e] -> l3[n].bank[s % banks] at L-T2, and runs at L-CA with L-B's values.
    struct Deck {
        const char* file;
        sw::kpu::program::Dim rows, cols;
    };
    for (const Deck& k : {Deck{"kpu_dmm_1x1.json", 1, 1}, Deck{"kpu_dmm_2x2.json", 2, 2}, Deck{"kpu_dmm_4x4.json", 4, 4}}) {
        const platform::DeviceSpecification d = platform::read_spec_file(std::string("tests/program/deploy/") + k.file).device(0);
        const auto controllers = static_cast<std::uint32_t>(d.memory.controllers.value_or(1));
        const auto engines = static_cast<std::uint32_t>(d.dma.engines) / std::max<std::uint32_t>(1, controllers);
        const auto slots = static_cast<std::uint32_t>(d.cluster->l3_tile.capacity_tiles);
        const auto banks = static_cast<std::uint32_t>(d.cluster->l3_tile.banks);
        REQUIRE((controllers > 0 && engines > 0 && slots > 0 && banks > 0));
        for (sw::kpu::program::Dim n = 0; n < k.rows * k.cols; ++n) {
            const sw::kpu::program::Dim r = n / k.cols, c = n % k.cols;
            const bool edge = r == 0 || c == 0 || r + 1 == k.rows || c + 1 == k.cols;
            const std::uint32_t mc = static_cast<std::uint32_t>(n) % controllers, e = static_cast<std::uint32_t>(n) % engines;
            for (std::uint32_t s = 0; s < slots; ++s) {
                const std::string dma = "dma[" + std::to_string(mc) + ", " + std::to_string(e) + "]";
                const std::string at = "l3[" + std::to_string(n) + "]:" + std::to_string(s);
                DYNAMIC_SECTION(k.file << " node " << n << " slot " << s) {
                    const std::string text =
                        "csp 2\nprogram sweep machine mesh(" + std::to_string(k.rows) + "x" + std::to_string(k.cols) + ") {\n"
                        "  tensor A[16,16] int8 tile 16x16 in;\n"
                        "  channel ld : " + dma + " -> l3[" + std::to_string(n) + "] slots " + std::to_string(s) + ";\n"
                        "  process " + dma + " {\n    load A[0,0] to " + at + " reads 0 via ld;\n  }\n}\n";
                    const csp::DistributedProgram p = csp::lang::parse_distributed(text);
                    const std::vector<csp::DistributedViolation> v = csp::check_distributed(p, d);
                    if (!edge) {
                        CHECK(std::any_of(v.begin(), v.end(), [](const csp::DistributedViolation& x) {
                            return x.rule == "D2" && x.message.find("has no edge port") != std::string::npos;
                        }));
                        continue;
                    }
                    std::string why;
                    for (const auto& x : v) why += x.rule + ": " + x.message + "\n";
                    INFO(why);
                    REQUIRE(v.empty());
                    const TileProgram in = csp::distributed_inputs(p, 3);
                    csp::DistributedBehavioral lb;
                    lb.run(p, in);
                    const auto held = lb.slot(slot_of(at));
                    REQUIRE(held.has_value());
                    CHECK(held->first == "A[0,0]");
                    CHECK(same_bits(held->second, tile_values(in, tile_of("A[0,0]"))));
                    CHECK(lb.values().slots().size() == 1);

                    platform::DeploymentSpec one;
                    one.devices = {d};
                    csp::DistributedTransactional lt(one.device_view(0));
                    lt.run(p, in, lb.executed());
                    REQUIRE(lt.records().size() == 1);
                    CHECK(lt.records()[0].leg == csp::DistributedTransactional::Leg::Load);   // CodeRabbit on #959
                    CHECK(lt.records()[0].tile.to_string() == "A[0,0]");
                    CHECK(lt.records()[0].process == dma);
                    CHECK((lt.records()[0].slot && lt.records()[0].slot->to_string() == at));

                    csp::Resources res(d, p.node_count());
                    const std::vector<csp::LegPath> legs = csp::decompose(p, in, lb.executed(), res);
                    REQUIRE(legs.size() == 1);
                    CHECK(std::string(csp::DistributedTransactional::name(legs[0].leg)) == "load");
                    CHECK(legs[0].tile.to_string() == "A[0,0]");
                    CHECK(legs[0].blocks == 4);
                    std::vector<std::string> path;
                    for (const csp::Hop& h : legs[0].path) path.push_back(h.resource.to_string() + " " + csp::name(h.verb));
                    CHECK(path == std::vector<std::string>{"memory[" + std::to_string(mc) + "] read", dma + " write",
                                                           "l3[" + std::to_string(n) + "].bank[" + std::to_string(s % banks) +
                                                               "] write"});

                    const sw::kpu::cycle::DistributedRun run = sw::kpu::cycle::run_distributed(p, d, in);
                    INFO(run.failure);
                    CHECK(run.ok);
                }
            }
        }
    }
}

TEST_CASE("The movement ladder compares tiles by their bits: a -0 is not a +0 (#937)", "[cycle][program][ladder]") {
    // Float equality takes the two zeros for one, so a move that flipped a zero's sign would pass it (CodeRabbit on
    // #959).
    CHECK(std::vector<float>{0.0f} == std::vector<float>{-0.0f});
    CHECK_FALSE(same_bits({0.0f}, {-0.0f}));
    CHECK(same_bits({1.0f, -2.0f}, {1.0f, -2.0f}));
    CHECK_FALSE(same_bits({1.0f}, {1.0f, 1.0f}));
}
