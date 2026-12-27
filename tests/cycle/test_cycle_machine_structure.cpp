// ============================================================================
// tests/cycle/test_cycle_machine_structure.cpp
// The cycle core's blocks (docs/plans/debug-server-hierarchy-views.md §3.1, step 1): every component
// and link a DMM machine builds names its block in the structure record, and the run's record (the
// floorplan's plus the machine's blocks) holds every one of them under a parent it has.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/system/machine_structure.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <nlohmann/json.hpp>

#include <fstream>
#include <map>
#include <set>
#include <string>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;
using Catch::Matchers::ContainsSubstring;

namespace {

pf::DeploymentSpec spec(const std::string& name) {
    return pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + name);
}

// P6's add on the deck: every node runs its compute tile too, so the machine builds all it can.
DmmProgram add_program(const pf::DeviceSpecification& d, Dim n) {
    const dist::DistributedProgram p = dist::gen::generate_distributed_add({n, n, 16}, d);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    return plan_distributed(p, d, lb.executed()).program;
}

}  // namespace

TEST_CASE("Machine structure: every component and link of a DMM machine names a block the record holds",
          "[cycle][dmm][structure]") {
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{16}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name);
    const pf::DeploymentSpec s = spec(name);
    const pf::DeviceSpecification& d = s.device(0);
    DmmMachine m(d, add_program(d, n), {});

    const std::string rec = machine_structure(s, 0, m.sim());
    const std::vector<pf::StructureBlock> all = pf::structure_blocks(rec);
    std::map<std::string, std::string> kind;   // id -> kind
    for (const auto& b : all) {
        CHECK(kind.count(b.id) == 0);   // ids are unique
        kind[b.id] = b.kind;
    }
    for (const auto& b : all)
        if (!b.parent.empty()) CHECK(kind.count(b.parent) == 1);

    std::size_t components = 0, links = 0;
    std::set<std::string> blocks;   // two components never share a block
    m.sim().for_each_component([&](const Component& x) {
        ++components;
        CAPTURE(x.name());
        REQUIRE(!x.block().empty());
        CHECK(blocks.insert(x.block()).second);
        REQUIRE(kind.count(x.block()) == 1);
        CHECK(kind[x.block()] == x.block_kind());
    });
    m.sim().for_each_link([&](const LinkBase& l) {
        ++links;
        CAPTURE(l.name());
        REQUIRE(kind.count(link_block(l)) == 1);
        CHECK(kind[link_block(l)] == "link");
    });
    CHECK(components > 0);
    CHECK(links > 0);

    // The blocks the floorplan already has keep its kinds: the cycle core's L3 tiles, BlockMovers and
    // DMA engines are its l3_tile, block_mover and dma_engine blocks, not new ones.
    CHECK(kind.at(d.name + "/l3[0]") == "l3_tile");
    CHECK(kind.at(d.name + "/l3[0]/bm[1]") == "block_mover");
    CHECK(kind.at(d.name + "/mc[0]/dma[0]") == "dma_engine");
    CHECK(kind.at(d.name + "/cf[0]/combiner") == "combiner");
    CHECK(kind.at(d.name + "/mc[0]/dma[0]/channel") == "dram_channel");

    // The 2x2's record, for structure_check.py (CTest: structure_check_machine_dmm2x2).
    if (name == "kpu_dmm_2x2.json") {
        std::ofstream(std::string(KPU_BINARY_DIR) + "/dmm2x2_machine.structure.json") << rec;
    }
}

TEST_CASE("Machine structure: each network link names the machine's links that carry it", "[cycle][dmm][structure]") {
    // So a view draws a link's traffic (its link blocks' counts) where the floorplan draws the link.
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{16}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name);
    const pf::DeploymentSpec s = spec(name);
    const pf::DeviceSpecification& d = s.device(0);
    DmmMachine m(d, add_program(d, n), {});
    const nlohmann::json rec = nlohmann::json::parse(machine_structure(s, 0, m.sim()));
    std::map<std::string, std::string> kind, parent;
    for (const auto& b : rec["blocks"]) {
        kind[b["id"].get<std::string>()] = b["kind"].get<std::string>();
        if (b.contains("parent")) parent[b["id"].get<std::string>()] = b["parent"].get<std::string>();
    }
    // What a network's carriers carry, read from their senders' blocks (a link's block is under its
    // sender's): the mesh's data is sent by a send mover or, into the mesh at an edge port, a ring stop;
    // its credits by a receive port, back the other way; the ring's by its stops. A data link and a
    // credit link placed on each other's network fail here (#695's review).
    const std::map<std::string, std::set<std::string>> senders = {
        {"mesh", {"block_mover", "ring_stop"}}, {"credit", {"receive_port"}}, {"periphery", {"ring_stop"}}};

    std::size_t tagged = 0;
    m.sim().for_each_link([&](const LinkBase& l) { tagged += l.network().empty() ? 0 : 1; });
    std::size_t named = 0;
    std::set<std::string> seen;
    for (const auto& net : rec["networks"]) {
        const std::string id = net["id"];
        CAPTURE(id);
        for (const auto& l : net["links"]) {
            const std::vector<std::string> carriers = l.value("blocks", std::vector<std::string>{});
            CAPTURE(l["id"].get<std::string>());
            for (const std::string& b : carriers) {
                CHECK(kind.count(b) == 1);
                CHECK(kind[b] == "link");
                CHECK(seen.insert(b).second);   // a link carries one network link
                CAPTURE(b);
                REQUIRE(parent.count(b) == 1);
                CHECK(senders.at(id).count(kind[parent[b]]) == 1);
            }
            named += carriers.size();
            if (id == "mesh" || id == "credit") CHECK(carriers.size() == 1);   // one link each way
            if (id == "periphery") CHECK(carriers.size() == 2);                // the ring's two directions
        }
    }
    CHECK(named == tagged);   // every link the machine tagged is placed on its network
    CHECK(tagged > 0);
    CHECK_THAT(rec["provenance"]["details"]["carriers"].get<std::string>(),
               ContainsSubstring(std::to_string(tagged) + " of " + std::to_string(tagged)));
}

TEST_CASE("Machine structure: carriers are placed by the record's parents, whatever the ids' spelling",
          "[cycle][structure]") {
    // Local review: ancestry was read from the ids' '/' separators; an RTL record's ids are instance
    // paths (soc.a.tx), and a malformed networks field was replaced, not refused.
    const std::string rec = R"({"blocks": [
        {"id": "soc", "kind": "die"}, {"id": "soc.a", "kind": "l3_tile", "parent": "soc"},
        {"id": "soc.b", "kind": "l3_tile", "parent": "soc"}, {"id": "soc.a.tx", "kind": "block_mover", "parent": "soc.a"},
        {"id": "soc.b.rx", "kind": "receive_port", "parent": "soc.b"}, {"id": "soc.ab", "kind": "link", "parent": "soc.a.tx"}],
      "networks": [{"id": "mesh", "nodes": [{"id": "na", "block": "soc.a"}, {"id": "nb", "block": "soc.b"}],
                    "links": [{"id": "l0", "from": "nb", "to": "na"}, {"id": "l1", "from": "na", "to": "nb"}]}]})";
    const nlohmann::json out = nlohmann::json::parse(
        pf::structure_with_carriers(rec, {{"soc.ab", "mesh", "soc.a.tx", "soc.b.rx"}, {"soc.ab2", "credit", "soc.a.tx", "soc.b.rx"}}, "c"));
    CHECK(out["networks"][0]["links"][0].contains("blocks") == false);
    CHECK(out["networks"][0]["links"][1]["blocks"] == nlohmann::json::array({"soc.ab"}));
    CHECK(out["provenance"]["details"]["c"].get<std::string>().rfind("1 of 2", 0) == 0);   // no credit network
    // A prefix of an id is not an ancestor: soc.a does not hold soc.ab's sibling soc.abx.
    const std::string sib = R"({"blocks": [{"id": "s", "kind": "die"}, {"id": "s/a", "kind": "l3_tile", "parent": "s"},
        {"id": "s/ab", "kind": "l3_tile", "parent": "s"}],
      "networks": [{"id": "n", "nodes": [{"id": "x", "block": "s/a"}], "links": [{"id": "l", "from": "x", "to": "x"}]}]})";
    CHECK(nlohmann::json::parse(pf::structure_with_carriers(sib, {{"k", "n", "s/ab", "s/ab"}}, "c"))["networks"][0]["links"][0]
              .contains("blocks") == false);
    CHECK_THROWS_AS(pf::structure_with_carriers(R"({"blocks": [], "networks": {}})", {}, "c"), pf::FloorplanError);
}

TEST_CASE("Machine structure: a component with no block is refused, naming it", "[cycle][dmm][structure]") {
    const pf::DeploymentSpec s = spec("kpu_dmm_1x1.json");
    const pf::DeviceSpecification& d = s.device(0);
    DmmMachine m(d, add_program(d, 16), {});
    Component* first = nullptr;
    m.sim().for_each_component([&](const Component& x) {
        if (!first) first = const_cast<Component*>(&x);
    });
    REQUIRE(first);
    const std::string who = first->name();
    first->set_block("", "");
    CHECK_THROWS_WITH(machine_structure(s, 0, m.sim()), ContainsSubstring("component " + who + " names no block"));
    first->set_block(d.name + "/nowhere/x", "streamer");
    CHECK_THROWS_WITH(machine_structure(s, 0, m.sim()),
                      ContainsSubstring("block " + d.name + "/nowhere/x's parent " + d.name + "/nowhere is not in the record"));
    // A block id with no parent in it: refused, naming it (not an out_of_range).
    first->set_block("orphan", "streamer");
    CHECK_THROWS_WITH(machine_structure(s, 0, m.sim()), ContainsSubstring("block orphan names no parent"));
}

TEST_CASE("Machine structure: a child block named before its parent is accepted", "[cycle][dmm][structure]") {
    // CodeRabbit on #668: the record took the blocks in the simulator's visit order, so a component whose
    // block's parent was another component's, visited later, was refused.
    const pf::DeploymentSpec s = spec("kpu_dmm_1x1.json");
    const pf::DeviceSpecification& d = s.device(0);
    DmmMachine m(d, add_program(d, 16), {});
    std::vector<Component*> two;
    m.sim().for_each_component([&](const Component& x) {
        if (two.size() < 2) two.push_back(const_cast<Component*>(&x));
    });
    REQUIRE(two.size() == 2);
    two[0]->set_block(d.name + "/cf[0]/extra/child", "streamer");   // visited first, its parent second
    two[1]->set_block(d.name + "/cf[0]/extra", "combiner");
    const std::vector<pf::StructureBlock> all = pf::structure_blocks(machine_structure(s, 0, m.sim()));
    std::map<std::string, std::string> parent;
    for (const auto& b : all) parent[b.id] = b.parent;
    CHECK(parent.at(d.name + "/cf[0]/extra/child") == d.name + "/cf[0]/extra");
}

TEST_CASE("Machine structure: a record whose block field is not a string is a FloorplanError", "[cycle][structure]") {
    const std::string bad = R"({"blocks": [{"id": 7, "kind": "die"}]})";
    CHECK_THROWS_AS(pf::structure_blocks(bad), pf::FloorplanError);
    CHECK_THROWS_AS(pf::structure_with_blocks(bad, {}, "k", "v"), pf::FloorplanError);
}


TEST_CASE("Machine structure: every station is its block's resource, with its capacity (#1023)", "[cycle][dmm][structure]") {
    // The places the machine holds values (docs/plans/station-view-and-dependency-flows.md §3.1): each component's
    // stations on its own block, each link's credits on its link block, and the capacities the deck states.
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{16}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name);
    const pf::DeploymentSpec s = spec(name);
    const pf::DeviceSpecification& d = s.device(0);
    DmmMachine m(d, add_program(d, n), {});
    const nlohmann::json rec = nlohmann::json::parse(machine_structure(s, 0, m.sim()));
    std::map<std::string, std::map<std::string, nlohmann::json>> res;   // block -> resource id -> resource
    for (const auto& b : rec["blocks"])
        for (const auto& r : b.value("resources", nlohmann::json::array())) {
            const std::string id = r["id"];
            CHECK(res[b["id"]].count(id) == 0);   // unique within its block
            res[b["id"]][id] = r;
        }
    std::size_t stations = 0;
    m.sim().for_each_component([&](const Component& x) {
        CAPTURE(x.name());
        for (const Station& st : x.stations()) {
            ++stations;
            REQUIRE(res[x.block()].count(st.id) == 1);
            const nlohmann::json& r = res[x.block()][st.id];
            CHECK(r["kind"] == st.kind);
            for (const auto& [k, v] : st.fields) CHECK(r[k] == v);
        }
    });
    m.sim().for_each_link([&](const LinkBase& l) {
        CAPTURE(l.name());
        REQUIRE(res[link_block(l)].count("credits") == 1);
        CHECK(res[link_block(l)]["credits"]["depth"] == l.capacity());
    });
    CHECK(stations > 0);
    // The deck's capacities, where it states them: every L3 tile's slots, and every L2's.
    const auto& cl = *d.cluster;
    std::size_t l3 = 0, l2 = 0;
    for (const auto& [block, rs] : res) {
        if (!rs.count("slots")) continue;
        const nlohmann::json& r = rs.at("slots");
        if (r.contains("slot_bytes")) {
            ++l3;
            CHECK(r["slots"] == cl.l3_tile.capacity_tiles);
            CHECK(r["slot_bytes"] == cl.l3_tile.slot_bytes);
        } else {
            ++l2;
            CHECK(r["rows_per_slot"] == cl.compute_tile.l2.rows_per_slot);
            CHECK(r["row_bytes"] == cl.compute_tile.l2.row_bytes);
        }
    }
    const std::size_t nodes = pf::MeshLayout::of(d)->rows() * pf::MeshLayout::of(d)->cols();
    CHECK(l3 == nodes);
    CHECK(l2 == nodes);
}

TEST_CASE("Machine structure: a station on no block, or twice on one, is refused (#1023)", "[cycle][dmm][structure]") {
    const std::string rec = R"({"blocks": [{"id": "s", "kind": "die"}, {"id": "s/l2", "kind": "l2", "parent": "s"}]})";
    const nlohmann::json out =
        nlohmann::json::parse(pf::structure_with_resources(rec, {{"s/l2", "slots", "slot_pool", {{"slots", 4}}}}, "st"));
    CHECK(out["blocks"][1]["resources"][0] == nlohmann::json({{"id", "slots"}, {"kind", "slot_pool"}, {"slots", 4}}));
    CHECK_THROWS_WITH(pf::structure_with_resources(rec, {{"s/none", "slots", "slot_pool", {}}}, "st"),
                      ContainsSubstring("s/none is not in the record"));
    CHECK_THROWS_WITH(pf::structure_with_resources(rec, {{"s/l2", "slots", "slot_pool", {}}, {"s/l2", "slots", "queue", {}}}, "st"),
                      ContainsSubstring("already has a resource slots"));
}
