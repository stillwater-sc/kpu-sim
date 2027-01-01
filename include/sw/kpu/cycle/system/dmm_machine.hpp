#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/dmm_machine.hpp
// The DMM machine on the cycle core (#618, step 4; docs/plans/noc-rework-mesh-periphery.md §3.5): the
// whole SoC of a `dmm_mesh` deployment, built from its spec and its MeshLayout.
//
//   DRAM (one LPDDR5 channel per DMA engine)  -- dram domain, 3.2 GHz
//     | crossings
//   DMA engines + their DmaPorts, the periphery's data ring and credit ring  -- mc domain, memory.controller_ghz
//     | one crossing each way at each edge port
//   the nodes (L3Node: L3, receive ports, send movers, feed and drain movers)  -- kpu domain
//     and their L2s  -- l2 domain
//   the mesh: a data link and a credit link per directed adjacency (MeshLayout::links())
//
// One channel per engine: the deck's memory.dram.channels per controller are the engines' (the
// engines_per_controller each have their own). A DMA engine carries one flow (check D1): its Loads
// go to one node, through the node's load port (the first of its W, N, E, S sides on the edge), and its
// Stores come from that node's edge send mover.
//
// Every edge port is wired whether the program uses it or not: its node's receive port takes the data
// ring's ejections there, and its send mover may push only Stores onto the ring (a send to a slot
// across an edge port is the mesh's wraparound, which the periphery does not carry).
//
// What the machine runs is a DmmProgram: a NodeProgram per node and, per DMA engine, its L3 program
// and its flow. run_distributed (step 5) writes them from a program bound to a mesh; the tests write them by
// hand. A device that is not a dmm_mesh is refused, with the reason.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/memory/dma_engine.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>
#include <sw/kpu/cycle/memory/lpddr5_channel.hpp>
#include <sw/kpu/cycle/mesh/l3_node.hpp>
#include <sw/kpu/cycle/periphery/dma_port.hpp>
#include <sw/kpu/cycle/periphery/periphery_ring.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/platform/mesh_layout.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

struct DmmProgram {
    struct Engine {
        L3Program program;
        DmaPort::Flow flow;
    };
    std::vector<NodeProgram> nodes;     // one per mesh node
    std::vector<Engine> engines;        // one per DMA engine, controller-major
};

struct DmmOptions {
    double kpu_ghz = 1.0, l2_ghz = 0.25, dram_ghz = 3.2;
    std::size_t window = 16, store_buffer_beats = 4;
    std::uint64_t deadlock_window = 10'000;
    // Added to the Streamer's init lead (streamer.hpp), for the tests of the init stream's timing only.
    std::int32_t init_lead_adjust = 0;
    // Each node's L2 slots start at bank s mod banks (L2::Config::bank_skew), for the bank-placement measurement only
    // (docs/plans/result-path.md §3.4): a placement the deployment adopts is its own change.
    bool l2_bank_skew = false;
    // run_distributed refuses, before the machine runs, a program whose results its receiver cannot hold
    // (receiver_refusal, #891 and #1018). False lets a test run such a program, so the machine shows the fault, or its
    // absence, for itself (#1025's measurement of the drain). Test-only: a deployment keeps the refusal.
    bool refuse_receiver = true;
};

class DmmMachine {
public:
    using Options = DmmOptions;

    DmmMachine(const program::platform::DeviceSpecification& d, const DmmProgram& p, const Options& o = Options{}) {
        std::string why;
        auto L = program::platform::MeshLayout::of(d, &why);
        if (!L) throw std::invalid_argument("cycle::DmmMachine: device \"" + d.name + "\" is not a DMM mesh: " + why);
        layout_ = std::make_unique<program::platform::MeshLayout>(*L);
        const std::uint32_t nodes = static_cast<std::uint32_t>(L->node_count());
        const std::uint32_t mcs = static_cast<std::uint32_t>(L->controller_count());
        const std::uint32_t engines = static_cast<std::uint32_t>(d.dma.engines);
        if (mcs == 0 || engines % mcs != 0)
            throw std::invalid_argument("cycle::DmmMachine: " + std::to_string(engines) + " DMA engines over " +
                                        std::to_string(mcs) + " controllers");
        per_ = engines / mcs;
        if (p.nodes.size() != nodes)
            throw std::invalid_argument("cycle::DmmMachine: " + std::to_string(p.nodes.size()) + " node programs for " +
                                        std::to_string(nodes) + " nodes");
        if (p.engines.size() != engines)
            throw std::invalid_argument("cycle::DmmMachine: " + std::to_string(p.engines.size()) +
                                        " engine programs for " + std::to_string(engines) + " DMA engines");
        sim_.set_deadlock_window(o.deadlock_window);
        dram_ = &sim_.add_domain(Domain::from_ghz("dram", o.dram_ghz));
        mc_ = &sim_.add_domain(Domain::from_ghz("mc", controller_ghz(d)));
        kpu_ = &sim_.add_domain(Domain::from_ghz("kpu", o.kpu_ghz));
        l2_ = &sim_.add_domain(Domain::from_ghz("l2", o.l2_ghz));
        map_ = std::make_unique<PeripheryMap>(*L);

        // The nodes, every side linked: a neighbour or an edge port.
        for (std::uint32_t t = 0; t < nodes; ++t) {
            NodeConfig c = NodeConfig::from(d, t);
            c.init_lead_adjust = o.init_lead_adjust;
            c.l2.bank_skew = o.l2_bank_skew;
            c.mover_l2_link = mover_crossing_entries(o.kpu_ghz, o.l2_ghz);   // a row a clock at these clocks
            node_.push_back(std::make_unique<L3Node>(sim_, *kpu_, *l2_, c, p.nodes[t]));
        }
        // The mesh: each directed adjacency's data link and its credit link, reversed.
        const std::size_t q = d.mesh_noc ? d.mesh_noc->link_queue_blocks : 2;
        const std::size_t cq = d.mesh_noc ? d.mesh_noc->credit_queue : 2;
        for (const program::platform::MeshLink& m : L->links()) {
            const std::uint32_t out = static_cast<std::uint32_t>(m.dir), in = (out + 2) % 4;
            SendMover& tx = node_[m.from]->tx(out);
            ReceivePort& rx = node_[m.to]->rx(in);
            auto& data = sim_.link<MeshBeat>(tx.name() + "->" + rx.name(), tx, rx, q);
            auto& credit = sim_.link<MeshCredit>(rx.name() + "->" + tx.name(), rx, tx, cq);
            data.set_network("mesh");   // the floorplan's networks (machine_structure.hpp)
            credit.set_network("credit");
            tx.connect(data, credit);
            rx.connect(data, credit);
        }

        // The periphery: the data ring and the credit ring on the same stops.
        std::vector<std::uint32_t> locals;
        for (const PeripheryStop& s : L->stops()) locals.push_back(s.kind == PeripheryStop::Kind::Controller ? per_ : 1);
        const std::uint32_t queue = d.periphery ? d.periphery->queue_blocks : 2;
        const PeripheryMap* map = map_.get();
        const std::uint32_t per = per_;
        data_ = std::make_unique<PeripheryRing<MeshBeat>>(
            sim_, *mc_, "periphery", L->stops(), PeripheryRing<MeshBeat>::Config{queue, true, "periphery"},
            [map, per](const MeshBeat& b) {
                if (b.engine) return map->controller_stop(*b.engine / per);
                const auto port = map->load_port(b.node);
                if (!port) throw std::logic_error("periphery: a beat for node " + std::to_string(b.node) + ", off the edge");
                return map->port_stop(*port);
            },
            [per](const MeshBeat& b) { return b.engine ? *b.engine % per : 0u; }, locals);
        credits_ = std::make_unique<PeripheryRing<MeshCredit>>(
            sim_, *mc_, "periphery.credit", L->stops(), PeripheryRing<MeshCredit>::Config{queue, true},
            [map, per](const MeshCredit& c) { return map->controller_stop(c.to / per); },
            [per](const MeshCredit& c) { return c.to % per; }, locals);
        // The ring stops' blocks: under the edge port or the controller each stop serves.
        for (std::uint32_t i = 0; i < L->stops().size(); ++i) {
            const PeripheryStop& st = L->stops()[i];
            const std::string at = d.name + (st.kind == PeripheryStop::Kind::EdgePort ? "/noc/port[" : "/mc[") +
                                   std::to_string(st.of) + "]";
            data_->stop(i).set_block(at + "/stop", "ring_stop");
            credits_->stop(i).set_block(at + "/credit_stop", "ring_stop");
        }

        // Each edge port: the one clock crossing of its flows, each way.
        for (const program::platform::EdgePort& e : L->edge_ports()) {
            const std::uint32_t stop = map_->port_stop(static_cast<std::uint32_t>(e.index));
            const std::uint32_t side = static_cast<std::uint32_t>(e.side);
            L3Node& n = *node_[e.node];
            RingStop<MeshBeat>& ds = data_->stop(stop);
            RingStop<MeshCredit>& cs = credits_->stop(stop);
            auto& in = sim_.crossing<MeshBeat>(ds.name() + "->" + n.rx(side).name(), ds, n.rx(side), queue);
            auto& back = sim_.crossing<MeshCredit>(n.rx(side).name() + "->" + cs.name(), n.rx(side), cs, cq);
            auto& out = sim_.crossing<MeshBeat>(n.tx(side).name() + "->" + ds.name(), n.tx(side), ds, queue);
            in.set_network("mesh");   // the floorplan draws the edge ports' hops on the mesh
            out.set_network("mesh");
            n.rx(side).connect(in, back);
            n.tx(side).connect(out);   // Stores only: refused otherwise
            ds.connect_local(0, &out, &in);
            cs.connect_local(0, &back, nullptr);
        }

        // The DMA engines, each with its channel and its port at its controller's stop.
        for (std::uint32_t e = 0; e < engines; ++e) {
            const DmmProgram::Engine& eng = p.engines[e];
            if (eng.flow.engine != e)
                throw std::invalid_argument("cycle::DmmMachine: engine " + std::to_string(e) + "'s flow names engine " +
                                            std::to_string(eng.flow.engine));
            if (eng.flow.node >= nodes || !map_->load_port(eng.flow.node))
                throw std::invalid_argument("cycle::DmmMachine: engine " + std::to_string(e) + "'s flow goes to node " +
                                            std::to_string(eng.flow.node) + ", which has no edge port");
            const NodeConfig c = node_[eng.flow.node]->config();
            const std::string n = "dma" + std::to_string(e);
            Lpddr5Channel::Controller::Config mc = lpddr5_one_channel();
            mc.write_batch = d.memory.write_batch.value_or(mc.write_batch);
            mc.read_idle_clocks = d.memory.read_idle_clocks.value_or(mc.read_idle_clocks);
            auto& ch = sim_.add<Lpddr5Channel>(n + ".lpddr5", *dram_, mc);
            auto& dma = sim_.add<DmaEngine>(n, *mc_,
                                            DmaEngine::Config{c.l3_slots, c.l3_slot_bytes, o.window, o.store_buffer_beats, o.window},
                                            eng.program);
            auto& port = sim_.add<DmaPort>(n + ".port", *mc_, eng.flow, eng.program);
            // Engine e is controller e / per's engine e % per (run_distributed.hpp's numbering).
            const std::string eb = d.name + "/mc[" + std::to_string(e / per_) + "]/dma[" + std::to_string(e % per_) + "]";
            dma.set_block(eb, "dma_engine");
            ch.set_block(eb + "/channel", "dram_channel");
            port.set_block(eb + "/port", "dma_port");
            auto& req = sim_.crossing<DramRequest>(n + "->lpddr5", dma, ch, 4);
            auto& rsp = sim_.crossing<DramResponse>("lpddr5->" + n, ch, dma, 4);
            auto& loads = sim_.link<L3Beat>(n + "->port", dma, port, 2);
            auto& stores = sim_.link<L3Beat>("port->" + n, port, dma, 2);
            auto& slot_credits = sim_.link<SlotCredit>("port->" + n + " credits", port, dma, c.l3_slots);
            ch.connect(req, rsp);
            dma.connect(req, rsp, loads, stores, slot_credits);
            port.connect_engine(loads, stores, slot_credits);
            const std::uint32_t stop = map_->controller_stop(e / per_), k = e % per_;
            auto& to_ring = sim_.link<MeshBeat>(n + ".port->" + data_->stop(stop).name(), port, data_->stop(stop), queue);
            auto& from_ring = sim_.link<MeshBeat>(data_->stop(stop).name() + "->" + n + ".port", data_->stop(stop), port, queue);
            auto& ring_credits =
                sim_.link<MeshCredit>(credits_->stop(stop).name() + "->" + n + ".port", credits_->stop(stop), port, queue);
            port.connect_ring(to_ring, &from_ring, ring_credits);
            data_->stop(stop).connect_local(k, &to_ring, &from_ring);
            credits_->stop(stop).connect_local(k, nullptr, &ring_credits);
            channel_.push_back(&ch);
            engine_.push_back(&dma);
            engine_block_.push_back(eb);
            port_.push_back(&port);
        }
    }

    [[nodiscard]] Simulator& sim() { return sim_; }
    [[nodiscard]] L3Node& node(std::uint32_t t) const { return *node_.at(t); }
    [[nodiscard]] Lpddr5Channel& channel(std::uint32_t e) const { return *channel_.at(e); }
    [[nodiscard]] DmaEngine& engine(std::uint32_t e) const { return *engine_.at(e); }
    [[nodiscard]] DmaPort& port(std::uint32_t e) const { return *port_.at(e); }
    [[nodiscard]] const PeripheryRing<MeshBeat>& data_ring() const { return *data_; }
    [[nodiscard]] const PeripheryRing<MeshCredit>& credit_ring() const { return *credits_; }
    [[nodiscard]] const program::platform::MeshLayout& layout() const { return *layout_; }
    [[nodiscard]] Domain& kpu() const { return *kpu_; }
    [[nodiscard]] Domain& dram() const { return *dram_; }
    [[nodiscard]] Domain& controller() const { return *mc_; }   // the DMA engines' and ports' clock
    [[nodiscard]] std::uint32_t engines() const { return static_cast<std::uint32_t>(engine_.size()); }
    // Engine e's block in the structure record: <device>/mc[e / per]/dma[e % per].
    [[nodiscard]] const std::string& engine_block(std::uint32_t e) const { return engine_block_.at(e); }
    [[nodiscard]] Domain& mc() const { return *mc_; }

private:
    Simulator sim_;
    Domain* dram_ = nullptr;
    Domain* mc_ = nullptr;
    Domain* kpu_ = nullptr;
    Domain* l2_ = nullptr;
    std::unique_ptr<program::platform::MeshLayout> layout_;
    std::unique_ptr<PeripheryMap> map_;
    std::uint32_t per_ = 1;
    std::vector<std::unique_ptr<L3Node>> node_;
    std::unique_ptr<PeripheryRing<MeshBeat>> data_;
    std::unique_ptr<PeripheryRing<MeshCredit>> credits_;
    std::vector<Lpddr5Channel*> channel_;
    std::vector<std::string> engine_block_;
    std::vector<DmaEngine*> engine_;
    std::vector<DmaPort*> port_;
};

}  // namespace sw::kpu::cycle
