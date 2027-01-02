#pragma once
// ============================================================================
// include/sw/kpu/cycle/record/aflow_recorder.hpp
// The PE-array dataflow record, `aflow` (#836; docs/plans/pe-array-dataflow-view.md §3; the format:
// docs/02-simulation/aflow-format.md): an L-CA node's L1 stream buffers and PE array, as they happen.
//
// For each node it records, the recorder observes the node's Streamer and PE array (array_observer.hpp) and keeps:
//   rows    every L2 row's transaction: its read, its return from L2, its write, whole, into its L1 stream buffer
//           (or onto the init links, or into the L1 vector buffer), and its first and last element's stream;
//   lanes   each clock the stream buffers hold or move anything: every lane's state at the end of the clock;
//   pes     each clock any PE holds anything: every occupied location, as the PEs compute on it;
//   edges   every element that crosses the array's edges: west and north in, south in (inits), north out (results),
//           east out (a pass's elements, version 8);
//   words   each written row's words, as the Streamer wrote them (version 2);
//   fires   each Streamer command's firing: its clock, and the first clock each of its gates held (version 3);
//   results each array result row in the receiving L1 stream buffer: its first word in, whole, and written (version 4);
//   rwords  every result word into a phase FIFO, steered to its tile and row (version 4);
//   fifos   each clock the phase FIFOs hold anything or change: every column's two FIFOs' occupancy (version 4);
//   banks   every L2 bank access, as a port served it: its request's landing, its service, its bank conflicts (version 6);
//   slots   every L2 slot-pool operation, as the L2 makes it: the slot's state before and after, and why (version 7);
//   east    each row a pass hands into the east receiver: its first element in, whole, and written (version 8).
// Version 2 adds the values, for the value view: each PE location's and edge element's bits, and the rows' words.
// Version 3 adds the fires, for the array schedule view (#879): what each command waited on, so a bubble names its
// cause. Version 4 adds the result side (#891 step 5, docs/plans/result-path.md §3.5): the Combiner's receiving
// buffer, so a result's interleave with the other phase, its assembly into a row and its wait for the L2 are seen.
// Version 5 (docs/plans/block-algebra-programs.md §3.1) has version 4's streams and widths, and a stream buffer as deep
// as its side of the array: an A or B row is one vector, one tile's row (A) or column (B), so a command's lane is
// written with one row a tile of its sequence, in turn, and an element's k is its place in the command's stream. The
// manifest's a_lane_depth and b_lane_depth replace lane_capacity.
// Version 6 (#390, docs/plans/resource-occupancy-per-clock.md §3.1) adds the L2's banks: each access a bank port served,
// in L2 clocks, with the clocks it waited for its bank's port; the manifest's l2 (the geometry and its clock) and
// bank_stats (the L2's own counters, which the stream's accesses sum to).
// Version 7 (#390 step 2) adds the L2's slots: each slot-pool operation (acquire, signal, take, done, release,
// reacquire) in L2 clocks, with the slot's state before and after and its tile; and the l2 entry's clock phases.
// Version 8 (#1001 step 3) adds the east receiver: each row a pass hands out of the array's east edge, its first
// element in, whole and written, in an `east` stream; and the edges stream's east edge (4), each element leaving it.
//
// It copies the components' state; it never rebuilds it from a formula (the RTL's clocks are a test of the record,
// test_cycle_aflow_recorder.cpp). It records what the window asks for, the nodes and the clocks [from, to), and stops
// at the clock its byte cap is reached, saying so in the manifest (truncated_at): a record is never thinned quietly.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/compute/array_observer.hpp>
#include <sw/kpu/cycle/compute/combiner.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/compute/pe_array.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/program/record/bundle_format.hpp>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

// What to record: the nodes, the clocks [from, to), and the byte cap.
struct AflowWindow {
    std::vector<std::uint32_t> nodes = {0};
    Cycle from = 0;
    Cycle to = std::numeric_limits<Cycle>::max();
    std::uint64_t cap_bytes = std::uint64_t(256) << 20;   // 256 MB
};

// A finished record: its manifest, and each stream's bytes by file name. write_aflow writes it as a bundle.
struct AflowRecord {
    nlohmann::json manifest;
    std::map<std::string, std::vector<std::uint8_t>> streams;
    [[nodiscard]] std::uint64_t bytes() const {
        std::uint64_t n = 0;
        for (const auto& [name, b] : streams) n += b.size();
        return n;
    }
};

inline constexpr std::uint32_t kAflowVersion = 8;
inline constexpr std::uint32_t kAflowNever = 0xFFFFFFFFu;   // a row clock that never came (the run stopped first)
inline constexpr std::size_t kAflowRowBytes = 36, kAflowPeBytes = 16, kAflowLaneBytes = 8, kAflowEdgeBytes = 16,
                             kAflowFireBytes = 44, kAflowResultBytes = 20, kAflowRwordBytes = 12, kAflowBankBytes = 38,
                             kAflowSlotBytes = 16, kAflowEastBytes = 24;

// A bank access's flags (version 6).
namespace aflow_bank_flag {
inline constexpr std::uint8_t first = 1u << 0;     // a read: its consumer's first row
inline constexpr std::uint8_t last = 1u << 1;      // a read: its last
inline constexpr std::uint8_t merge = 1u << 2;     // a write: a merge's row
inline constexpr std::uint8_t partial = 1u << 3;   // a read: the Combiner's read of a partial
}  // namespace aflow_bank_flag

// A result row's flags (version 4).
namespace aflow_result_flag {
inline constexpr std::uint8_t merge = 1u << 0;   // added to its slot's partial before the write
}  // namespace aflow_result_flag
// An east receiver row's flags (version 8).
namespace aflow_east_flag {
inline constexpr std::uint8_t relu = 1u << 0;   // the Combiner writes it with ReLU
}  // namespace aflow_east_flag
// A result word's flags (version 4).
namespace aflow_rword_flag {
inline constexpr std::uint8_t padded = 1u << 0;   // a column past its tile's: counted and dropped, never held
}  // namespace aflow_rword_flag

// A row's flags.
namespace aflow_row_flag {
inline constexpr std::uint8_t first = 1u << 0;
inline constexpr std::uint8_t last = 1u << 1;
inline constexpr std::uint8_t init = 1u << 2;
inline constexpr std::uint8_t negate = 1u << 3;
inline constexpr std::uint8_t seamless = 1u << 4;
inline constexpr std::uint8_t copy = 1u << 5;
inline constexpr unsigned buffer_shift = 6;   // bits 6-7: a vector row's lane of the L1 vector buffer (0 A, 1 B, 2 C)
}  // namespace aflow_row_flag

// A fire's binding gates (version 3, #879): the gates that held last, in the clock the command fired. Bit 15: the slot
// gate is a merge's staged partial.
namespace aflow_gate {
inline constexpr std::uint16_t order = 1u << 0;
inline constexpr std::uint16_t interval = 1u << 1;
inline constexpr std::uint16_t a = 1u << 2;
inline constexpr std::uint16_t b = 1u << 3;
inline constexpr std::uint16_t init = 1u << 4;
inline constexpr std::uint16_t halo = 1u << 5;
inline constexpr std::uint16_t slot = 1u << 6;
inline constexpr std::uint16_t drain = 1u << 7;
inline constexpr std::uint16_t buffer = 1u << 8;
inline constexpr std::uint16_t merge = 1u << 15;
}  // namespace aflow_gate

namespace detail {
// A test's fault point: when set to n > 0, the n-th row the recorder appends from then on fails as an allocation
// would (std::bad_alloc), so a test can drive the recorder's out-of-memory path. 0, the default, never fails.
inline thread_local std::uint64_t aflow_fail_row = 0;
inline void aflow_fault_point() {
    if (aflow_fail_row > 0 && --aflow_fail_row == 0) throw std::bad_alloc();
}
inline std::string out_of_memory(Cycle now) {
    return "the recorder could not hold clock " + std::to_string(now) + "'s record (out of memory)";
}
inline std::string past_u32(Cycle now) {
    return "clock " + std::to_string(now) + " is past the record's u32 clocks";
}
inline void put8(std::vector<std::uint8_t>& b, std::uint32_t v) { b.push_back(static_cast<std::uint8_t>(v)); }
inline void put16(std::vector<std::uint8_t>& b, std::uint32_t v) {
    b.push_back(static_cast<std::uint8_t>(v));
    b.push_back(static_cast<std::uint8_t>(v >> 8));
}
inline void put32(std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (unsigned i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
// A clock as the record's u32. The recorder stops (truncated_at) before a clock that does not fit (a run of 2^32 KPU
// clocks is 4 s at 1 GHz), so every clock it writes does.
inline std::uint32_t clock32(Cycle c) { return static_cast<std::uint32_t>(c); }
}  // namespace detail

class AflowRecorder {
public:
    AflowRecorder(AflowWindow w, double period_ps, std::string producer)
        : window_(std::move(w)), period_ps_(period_ps), producer_(std::move(producer)) {
        if (window_.from >= window_.to) throw std::invalid_argument("cycle::AflowRecorder: an empty clock window");
        if (window_.cap_bytes == 0) throw std::invalid_argument("cycle::AflowRecorder: a cap of 0 bytes");
    }
    AflowRecorder(const AflowRecorder&) = delete;
    AflowRecorder& operator=(const AflowRecorder&) = delete;
    // Not detached on destruction: the components may already be gone (a machine dies before its run's records). A
    // recorder that dies before the components it observes is detached first, by its owner.
    ~AflowRecorder() = default;

    [[nodiscard]] const AflowWindow& window() const { return window_; }
    // Whether the window asks for node `node`.
    [[nodiscard]] bool wants(std::uint32_t node) const {
        for (std::uint32_t n : window_.nodes)
            if (n == node) return true;
        return false;
    }

    // Whether node `node`'s components fit the record's fields: its commands, elements, lanes, L2 slots and L2 rows are
    // u16s. "" when they
    // do, else why not.
    [[nodiscard]] static std::string unrecordable(const Streamer& st) {
        if (st.program().size() > 0xFFFF)
            return std::to_string(st.program().size()) + " Streamer commands, past the record's 65535";
        if (Streamer::elements_per_row(st.config()) > 0xFFFF || st.config().a_lanes > 0xFFFF || st.config().b_lanes > 0xFFFF)
            return "stream buffers of " + std::to_string(Streamer::elements_per_row(st.config())) + " elements on " +
                   std::to_string(st.config().a_lanes) + " x " + std::to_string(st.config().b_lanes) +
                   " lanes, past the record's u16 counts";
        if (st.config().slots > 0x10000 || st.config().rows_per_slot > 0x10000)
            return "an L2 of " + std::to_string(st.config().slots) + " slots of " + std::to_string(st.config().rows_per_slot) +
                   " rows, past the record's u16 slot and row";
        return "";
    }

    // Observe node `node`'s Streamer and array, its Combiner's receiving buffer when given (version 4's result side; a
    // node without one records none) and its L2 when given (version 6's banks; a node without one records none, and
    // its manifest says l2: null): `block` is the array's structure-record block.
    void attach(std::uint32_t node, const std::string& block, PEArray& array, Streamer& st, Combiner* combiner = nullptr,
                L2* l2 = nullptr) {
        if (const std::string why = unrecordable(st); !why.empty())
            throw std::invalid_argument("cycle::AflowRecorder: node " + std::to_string(node) + " has " + why);
        for (const auto& n : nodes_)
            if (n->node == node) throw std::invalid_argument("cycle::AflowRecorder: node " + std::to_string(node) + " attached twice");
        if (st.config().a_lanes != array.config().rows || st.config().b_lanes != array.config().cols)
            throw std::invalid_argument("cycle::AflowRecorder: node " + std::to_string(node) + "'s Streamer and array disagree on the lanes");
        if (combiner && combiner->config().cols != array.config().cols)
            throw std::invalid_argument("cycle::AflowRecorder: node " + std::to_string(node) + "'s Combiner and array disagree on the columns");
        if (combiner && combiner->config().fifo_depth > 0xFFFF)   // a frame's occupancy is a u16 (CodeRabbit on #901)
            throw std::invalid_argument("cycle::AflowRecorder: node " + std::to_string(node) + "'s phase FIFOs hold " +
                                        std::to_string(combiner->config().fifo_depth) + " words, past the record's u16 occupancy");
        if (l2 && (l2->config().slots > 0x10000 || l2->config().rows_per_slot > 0x10000 || l2->config().banks > 0x10000 ||
                   l2->config().movers > 0x10000))
            throw std::invalid_argument("cycle::AflowRecorder: node " + std::to_string(node) + "'s L2 has " +
                                        std::to_string(l2->config().banks) + " banks and " +
                                        std::to_string(l2->config().movers) + " BlockMover ports, past the record's u16s");
        nodes_.push_back(std::make_unique<Node>(*this, node, block, array, st, combiner, l2));
        try {
            array.observe(&nodes_.back()->array_tap);
            st.observe(&nodes_.back()->stream_tap);
            if (combiner) combiner->observe(&nodes_.back()->combiner_tap);
            if (l2) l2->observe(&nodes_.back()->l2_tap);
        } catch (...) {   // a node is attached whole or not at all: nothing observes a node the record drops
            array.observe(nullptr);
            st.observe(nullptr);
            if (combiner) combiner->observe(nullptr);
            if (l2) l2->observe(nullptr);
            nodes_.pop_back();
            throw;
        }
    }
    // Stop observing: every component's observer back to null, and each L2's counters kept (the manifest's
    // bank_stats: the components die before the record is finished). Idempotent.
    void detach() {
        for (auto& n : nodes_) {
            if (n->array) n->array->observe(nullptr);
            if (n->st) n->st->observe(nullptr);
            if (n->combiner) n->combiner->observe(nullptr);
            if (n->l2) {
                n->l2->observe(nullptr);
                n->bank_stats = n->l2->banks();
            }
            n->array = nullptr;
            n->st = nullptr;
            n->combiner = nullptr;
            n->l2 = nullptr;
        }
    }

    // Each node's commands' program steps (machine_command_steps: node n's command c is its c-th call): the manifest
    // names command c's step, the domain-flow debugger's for its STREAM event, so the two views link to each other. A
    // command with none (a node not given, a command past its steps) names null.
    void command_steps(std::map<std::uint32_t, std::vector<std::uint64_t>> steps) { steps_ = std::move(steps); }
    // The run's tile keys' names (#390 step 3): a mesh run's L2 names a tile by its key (matrix A, ti the key), and the
    // manifest's "tiles" names each ("A[0,1]", as the dflow's tiles are named), so the occupancy page lights a tile's
    // bank accesses and slot states with the rest of its life. A run that names none writes no "tiles".
    void tile_names(std::map<std::uint64_t, std::string> names) { tile_names_ = std::move(names); }

    [[nodiscard]] std::optional<Cycle> truncated_at() const { return truncated_at_; }
    // Why the recording stopped short of its cap, if it did ("" otherwise): the manifest's "incomplete". Formatted
    // here, after the run, since the stop itself allocates nothing (it may be an allocation's failure).
    [[nodiscard]] std::string incomplete() const {
        switch (stop_why_) {
            case StopWhy::out_of_memory: return detail::out_of_memory(stopped_at_);
            case StopWhy::past_u32: return detail::past_u32(stopped_at_);
            case StopWhy::cap:
            case StopWhy::none: break;
        }
        return {};
    }
    [[nodiscard]] std::uint64_t bytes() const { return bytes_; }

    // The record as it stands: `end` is the clock the run stopped at (the manifest's "end"); `failure` the run's,
    // if it stopped on one ("" when it did not).
    // The streams are moved into the record (a second copy of a large record could fail where the recording did not),
    // so finish() is called once, after detach().
    [[nodiscard]] AflowRecord finish(Cycle end, const std::string& failure = "") {
        AflowRecord r;
        nlohmann::json nodes = nlohmann::json::array();
        for (const auto& n : nodes_) {
            const std::string base = "node" + std::to_string(n->node);
            std::vector<std::uint8_t> rows;
            rows.reserve(n->rows.size() * kAflowRowBytes);
            for (const Row& w : n->rows) {
                detail::put32(rows, w.issued);
                detail::put32(rows, w.returned);
                detail::put32(rows, w.written);
                detail::put32(rows, w.first_out);
                detail::put32(rows, w.last_out);
                detail::put8(rows, static_cast<std::uint8_t>(w.side));
                detail::put16(rows, w.lane);
                detail::put16(rows, w.command);
                detail::put16(rows, w.l2_slot);
                detail::put16(rows, w.l2_row);
                detail::put16(rows, w.elements);
                detail::put8(rows, w.flags);
                detail::put32(rows, w.words_at);
            }
            std::vector<std::uint8_t> fires;
            fires.reserve(n->fires.size() * kAflowFireBytes);
            for (const Fire& f : n->fires) {
                for (std::uint32_t v : f.clocks) detail::put32(fires, v);
                detail::put16(fires, f.command);
                detail::put16(fires, f.binding);
            }
            std::vector<std::uint8_t> results;
            results.reserve(n->results.size() * kAflowResultBytes);
            for (const Result& w : n->results) {
                detail::put32(results, w.first_in);
                detail::put32(results, w.whole);
                detail::put32(results, w.written);
                detail::put16(results, w.command);
                detail::put16(results, w.row);
                detail::put16(results, w.slot);
                detail::put8(results, w.phase);
                detail::put8(results, w.flags);
            }
            std::vector<std::uint8_t> east;
            east.reserve(n->east.size() * kAflowEastBytes);
            for (const East& w : n->east) {
                detail::put32(east, w.first_in);
                detail::put32(east, w.whole);
                detail::put32(east, w.written);
                detail::put16(east, w.command);
                detail::put16(east, w.lane);
                detail::put16(east, w.row);
                detail::put16(east, w.slot);
                detail::put16(east, w.elements);
                detail::put8(east, w.flags);
                detail::put8(east, 0);
            }
            // Version 6: the L2's counters, as it kept them: each bank's reads, writes and conflicts, by who waited.
            nlohmann::json bank_stats = nullptr;
            if (!n->l2_config.is_null()) {
                bank_stats = nlohmann::json::array();
                for (std::size_t b = 0; b < n->bank_stats.size(); ++b) {
                    const L2::BankStats& k = n->bank_stats[b];
                    nlohmann::json waited = nlohmann::json::array();
                    for (std::uint64_t w : k.waited) waited.push_back(w);
                    bank_stats.push_back({{"bank", b}, {"reads", k.reads}, {"writes", k.writes}, {"stalls", k.stalls},
                                          {"waited", waited}});
                }
            }
            nlohmann::json commands = nlohmann::json::array();
            const auto steps = steps_.find(n->node);
            for (std::size_t i = 0; i < n->program.size(); ++i) {
                const StreamerCommand& c = n->program[i];
                const nlohmann::json step = steps != steps_.end() && i < steps->second.size() ? nlohmann::json(steps->second[i])
                                                                                              : nlohmann::json(nullptr);
                // Version 3: the L2 slot each operand is read from and the result's, so a fire's gate names the
                // slot it waited on. The tiles are named by the command's program step (the dflow's STREAM event):
                // the machine's own tile ids are its residencies', not the program's tensor coordinates.
                nlohmann::json operands = nlohmann::json::object();
                const std::pair<const char*, const StreamerCommand::Operand*> ops[] = {
                    {"a", &c.a}, {"b", &c.b}, {"init", &c.init}, {"halo", &c.halo2}};
                for (const auto& [key, o] : ops)
                    if (o->lanes > 0) operands[key] = {{"slot", o->slot}};
                nlohmann::json result = nullptr;
                if (c.result)
                    result = {{"slot", c.result->slot}, {"merge", c.result->merge}};
                nlohmann::json entry = {{"id", i}, {"k", c.k}, {"a_lanes", c.a.lanes}, {"b_lanes", c.b.lanes},
                                        {"init_lanes", c.init.lanes}, {"first", c.first}, {"last", c.last},
                                        {"vector", c.vector.has_value()}, {"stream", c.stream.has_value()},
                                        {"pass", c.pass.has_value()}, {"result", c.result.has_value()},
                                        {"step", step}, {"operands", operands}, {"result_tile", result}};
                // #1001: the lane a stream holds its row in, and the lanes a pass starts, [lane, lane + a_lanes).
                if (c.stream) {
                    entry["side"] = std::string(1, c.stream->side);
                    entry["lane"] = c.stream->lane;
                }
                if (c.pass) entry["lane"] = c.pass->first;
                commands.push_back(std::move(entry));
            }
            nodes.push_back({{"node", n->node},
                             {"block", n->block},
                             {"array", n->array_name},
                             {"rows", n->R},
                             {"cols", n->C},
                             // Version 5: each side's stream buffers' depth, the elements one vector holds (R and C).
                             {"a_lane_depth", n->a_depth},
                             {"b_lane_depth", n->b_depth},
                             {"read_delay", n->read_delay},
                             // The array's space-time map (#917): the clock tau.x of each point x = (i, j, k), and the
                             // axis u it projects out. A19 checks every edge element against it.
                             {"schedule", {{"tau", {n->map.tau[0], n->map.tau[1], n->map.tau[2]}},
                                           {"u", {n->map.proj[0], n->map.proj[1], n->map.proj[2]}}}},
                             {"values", {{"element", n->element_format}, {"accumulator", n->accumulator_format}}},
                             {"commands", commands},
                             // Version 4: the receiving buffer's shape (null: the node's Combiner was not observed).
                             {"receiver", n->fifo_depth ? nlohmann::json{{"fifo_depth", n->fifo_depth},
                                                                         {"phase_tiles", Combiner::kPhaseTiles}}
                                                        : nlohmann::json(nullptr)},
                             {"counts", {{"rows", n->rows.size()}, {"pes_frames", n->pes_frames},
                                         {"lanes_frames", n->lanes_frames}, {"edges", n->edges_count},
                                         {"words", n->words.size() / 4}, {"fires", n->fires.size()},
                                         {"results", n->results.size()}, {"rwords", n->rwords_count},
                                         {"fifos_frames", n->fifos_frames}, {"banks", n->banks_count},
                                         {"slots", n->slots_count}, {"east", n->east.size()}}},
                             // Version 6: the L2 (null: not observed), and its counters at the run's end.
                             {"l2", n->l2_config},
                             {"bank_stats", bank_stats},
                             {"streams", {{"rows", base + ".rows"}, {"lanes", base + ".lanes"}, {"pes", base + ".pes"},
                                          {"edges", base + ".edges"}, {"words", base + ".words"},
                                          {"fires", base + ".fires"}, {"results", base + ".results"},
                                          {"rwords", base + ".rwords"}, {"fifos", base + ".fifos"},
                                          {"banks", base + ".banks"}, {"slots", base + ".slots"},
                                          {"east", base + ".east"}}}});
            r.streams[base + ".rows"] = std::move(rows);
            r.streams[base + ".lanes"] = std::move(n->lanes);
            r.streams[base + ".pes"] = std::move(n->pes);
            r.streams[base + ".edges"] = std::move(n->edges);
            r.streams[base + ".words"] = std::move(n->words);
            r.streams[base + ".fires"] = std::move(fires);
            r.streams[base + ".results"] = std::move(results);
            r.streams[base + ".rwords"] = std::move(n->rwords);
            r.streams[base + ".fifos"] = std::move(n->fifos);
            r.streams[base + ".banks"] = std::move(n->banks);
            r.streams[base + ".slots"] = std::move(n->slots);
            r.streams[base + ".east"] = std::move(east);
        }
        nlohmann::json win = {{"from", window_.from}};
        if (window_.to != std::numeric_limits<Cycle>::max()) win["to"] = window_.to;
        else win["to"] = nullptr;   // the whole run
        r.manifest = {{"format", "kpu-aflow"},
                      {"version", kAflowVersion},
                      {"producer", producer_},
                      {"clock", {{"domain", "kpu"}, {"period_ps", period_ps_}}},
                      {"window", win},
                      {"cap_bytes", window_.cap_bytes},
                      {"end", end},
                      {"nodes", nodes}};
        r.manifest["truncated_at"] = truncated_at_ ? nlohmann::json(*truncated_at_) : nlohmann::json(nullptr);
        if (!tile_names_.empty()) {
            nlohmann::json t = nlohmann::json::object();
            for (const auto& [k, name] : tile_names_) t[std::to_string(k)] = name;
            r.manifest["tiles"] = std::move(t);
        }
        if (!failure.empty()) r.manifest["failure"] = failure;
        if (const std::string why = incomplete(); !why.empty()) r.manifest["incomplete"] = why;
        return r;
    }

private:
    struct Row {
        std::uint32_t issued = kAflowNever, returned = kAflowNever, written = kAflowNever;
        std::uint32_t first_out = kAflowNever, last_out = kAflowNever;
        AflowSide side = AflowSide::A;
        std::uint16_t lane = 0, command = 0, l2_slot = 0, l2_row = 0, elements = 0;
        std::uint8_t flags = 0;
        std::uint32_t words_at = kAflowNever;   // its first word in the words stream (kAflowNever: none recorded)
    };
    // A fire's clocks, in the stream's order: fired, order, interval, a, b, init, halo, slot, drain, buffer
    // (kAflowNever: a gate the command does not have).
    struct Fire {
        std::uint32_t clocks[10] = {};
        std::uint16_t command = 0, binding = 0;
    };
    // A result row in the receiving buffer (version 4): its first word's clock, the clock its last column's word came
    // (whole), and its write into the L2's crossing (kAflowNever: not yet, when the run stopped).
    struct Result {
        std::uint32_t first_in = kAflowNever, whole = kAflowNever, written = kAflowNever;
        std::uint16_t command = 0, row = 0, slot = 0;
        std::uint8_t phase = 0, flags = 0;
        std::uint32_t words = 0;   // its columns' words in so far (not in the stream)
    };
    // An east receiver row (version 8): a pass tile's row, the receiver's row `lane`, its elements in and written.
    struct East {
        std::uint32_t first_in = kAflowNever, whole = kAflowNever, written = kAflowNever;
        std::uint16_t command = 0, lane = 0, row = 0, slot = 0, elements = 0;
        std::uint8_t flags = 0;
        std::uint32_t got = 0;   // its elements in so far (not in the stream)
    };
    struct Node;
    struct CombinerTap : CombinerObserver {
        explicit CombinerTap(Node& n) : node(n) {}
        void on_word_in(Cycle now, std::uint32_t col, std::uint32_t phase, std::uint32_t command, std::uint32_t row,
                        bool padded) override {
            node.guarded(now, [&] { node.on_word_in(now, col, phase, command, row, padded); });
        }
        void on_row_written(Cycle now, std::uint32_t command, std::uint32_t row, std::uint32_t phase, std::uint32_t slot,
                            bool merge) override {
            node.guarded(now, [&] { node.on_row_written(now, command, row, phase, slot, merge); });
        }
        void on_east_in(Cycle now, std::uint32_t lane, std::uint32_t command, std::uint32_t k) override {
            node.guarded(now, [&] { node.on_east_in(now, lane, command, k); });
        }
        void on_east_written(Cycle now, std::uint32_t command, std::uint32_t row, std::uint32_t lane,
                             std::uint32_t slot) override {
            node.guarded(now, [&] { node.on_east_written(now, command, row, lane, slot); });
        }
        void on_fifos(Cycle now, std::span<const std::uint16_t> occupancy) override {
            node.guarded(now, [&] { node.on_fifos(now, occupancy); });
        }
        Node& node;
    };
    struct L2Tap : L2::Observer {
        explicit L2Tap(Node& n) : node(n) {}
        void on_access(const L2::Access& a) override { node.on_access(a); }
        void on_slot(const L2::SlotChange& c) override { node.on_slot(c); }
        Node& node;
    };
    struct ArrayTap : ArrayObserver {
        explicit ArrayTap(Node& n) : node(n) {}
        void on_pes(Cycle now, const std::vector<AflowPeEntry>& occupied) override {
            node.guarded(now, [&] { node.on_pes(now, occupied); });
        }
        void on_edge(Cycle now, AflowEdge e, std::uint32_t index, std::uint32_t command, std::uint32_t k_or_row,
                     std::uint8_t flags, std::uint32_t value) override {
            node.guarded(now, [&] { node.on_edge(now, e, index, command, k_or_row, flags, value); });
        }
        void on_lost(Cycle now) override { node.rec.stop(now, StopWhy::out_of_memory); }
        Node& node;
    };
    struct StreamTap : StreamerObserver {
        explicit StreamTap(Node& n) : node(n) {}
        void on_read(Cycle now, std::uint32_t row, AflowSide side, std::uint32_t lane, std::uint32_t buffer,
                     std::uint32_t command, std::uint32_t slot, std::uint32_t l2_row, bool copy) override {
            node.guarded(now, [&] { node.on_read(now, row, side, lane, buffer, command, slot, l2_row, copy); });
        }
        void on_return(Cycle now, std::uint32_t row) override { node.on_return(now, row); }
        void on_fire(const AflowFire& f) override {
            node.guarded(f.fired, [&] { node.on_fire(f); });
        }
        void on_write(Cycle now, std::uint32_t row, std::uint32_t elements, bool seamless,
                      std::span<const std::uint8_t> bytes, std::uint32_t word_bytes) override {
            node.guarded(now, [&] { node.on_write(now, row, elements, seamless, bytes, word_bytes); });
        }
        void on_stream(Cycle now, AflowSide side, std::uint32_t lane, std::uint32_t k, bool emptied) override {
            node.on_stream(now, side, lane, k, emptied);
        }
        void on_lanes(Cycle now, const L1LaneBuffers& a, const L1LaneBuffers& b) override {
            node.guarded(now, [&] { node.on_lanes(now, a, b); });
        }
        Node& node;
    };
    // A lane's events this clock, for its frame.
    struct LaneNow {
        bool loaded = false;
        std::uint32_t streamed_k = 0xFFFF;
    };

    struct Node {
        Node(AflowRecorder& r, std::uint32_t n, std::string b, PEArray& a, Streamer& s, Combiner* c, L2* l)
            : rec(r), node(n), block(std::move(b)), array_name(a.name()), array(&a), st(&s), combiner(c), l2(l),
              l2_config(l ? l2_json(*l, s) : nlohmann::json(nullptr)),
              bank_stats(l ? l->banks() : std::vector<L2::BankStats>{}),   // sized here: detach's copy allocates nothing
              fifo_depth(c ? c->config().fifo_depth : 0), program(s.program()), R(a.config().rows),
              C(a.config().cols), a_depth(s.a_lanes().capacity()), b_depth(s.b_lanes().capacity()), read_delay(s.config().read_delay),
              map(s.derivation().map), element_format(a.config().fp32 ? "fp32" : "int" + std::to_string(8 * a.config().element_bytes)),
              accumulator_format(a.config().fp32 ? "fp32" : "int32"), array_tap(*this), stream_tap(*this), combiner_tap(*this), l2_tap(*this), lane_now(std::size_t(R) + C), current(std::size_t(R) + C, kNone) {}

        static constexpr std::size_t kNone = ~std::size_t{0};

        // Run `f`, which appends to the streams, as one transaction: an allocation that fails takes back what `f`
        // appended, and stops the recording at `now`, saying why. The run goes on (CodeRabbit on #842).
        template <class F>
        void guarded(Cycle now, F&& f) {
            const std::size_t np = pes.size(), nl = lanes.size(), ne = edges.size(), nr = rows.size(), nw = words.size(),
                              nf = fires.size(), nres = results.size(), nrw = rwords.size(), nff = fifos.size(),
                              nb = banks.size(), ns = slots.size(), nea = east.size();
            const std::uint64_t bytes = rec.bytes_, fp = pes_frames, fl = lanes_frames, fe = edges_count,
                                frw = rwords_count, fff = fifos_frames, fb = banks_count, fs = slots_count;
            const std::size_t open_rows = open.size(), open_east = east_open.size();
            try {
                f();
            } catch (const std::bad_alloc&) {
                pes.resize(np);   // shrinking allocates nothing
                lanes.resize(nl);
                edges.resize(ne);
                rows.resize(nr);
                words.resize(nw);
                fires.resize(nf);
                results.resize(nres);
                rwords.resize(nrw);
                fifos.resize(nff);
                banks.resize(nb);
                slots.resize(ns);
                east.resize(nea);
                rec.bytes_ = bytes;
                pes_frames = fp;
                lanes_frames = fl;
                edges_count = fe;
                rwords_count = frw;
                fifos_frames = fff;
                banks_count = fb;
                slots_count = fs;
                if (open.size() != open_rows) open.clear();   // a row's index the failed append took back: none kept
                if (east_open.size() != open_east) east_open.clear();
                rec.stop(now, StopWhy::out_of_memory);
            }
        }

        // Room for `n` more bytes under the cap, at clock `now`; past it, or at a clock past the record's u32, the
        // recording stops at `now`. The run goes on: a recorder never stops what it records.
        bool room(Cycle now, std::size_t n) {
            if (rec.truncated_at_) return false;
            if (now >= kAflowNever) {
                rec.stop(now, StopWhy::past_u32);
                return false;
            }
            if (rec.bytes_ + n > rec.window_.cap_bytes) {
                rec.stop(now, StopWhy::cap);
                return false;
            }
            rec.bytes_ += n;
            return true;
        }
        [[nodiscard]] bool in_window(Cycle now) const { return now >= rec.window_.from && now < rec.window_.to; }

        // The L2's geometry and clock, for the manifest (version 6).
        static nlohmann::json l2_json(const L2& l, const Streamer& st) {
            const L2::Config& c = l.config();
            // The clocks' phases and exact periods (version 7): an L2 clock's edge and a KPU clock's are joined in
            // picoseconds (A25), each as cycle::Domain::edge computes it, not from the rounded period_ps.
            const Domain& d = l.domain();
            const Domain& k = st.domain();
            nlohmann::json j = {{"period_ps", d.period_ps()}, {"phase_ps", d.edge(0)}, {"slots", c.slots},
                                {"rows_per_slot", c.rows_per_slot}, {"banks", c.banks}, {"row_bytes", c.row_bytes},
                                {"read_latency", c.read_latency}, {"read_ports", c.read_ports},
                                {"write_ports", c.write_ports}, {"movers", c.movers}, {"bank_skew", c.bank_skew},
                                {"period", {d.period_num(), d.period_den()}},
                                {"kpu_period", {k.period_num(), k.period_den()}}, {"kpu_phase_ps", k.edge(0)}};
            // A grouped L2's map (l2.hpp's BANK GROUPS), only when it has one: an ungrouped record's bytes stay as they were.
            if (c.group != 0) {
                j["group"] = c.group;
                j["slot_groups"] = c.slot_groups;
            }
            return j;
        }
        // The KPU clock an L2 clock's edge falls in: the cap and the u32 stop at KPU clocks, as every other stream's.
        [[nodiscard]] Cycle kpu_clock(Cycle l2_now) const {
            const Picoseconds t = l2->domain().edge(l2_now);
            const Domain& kpu = st->domain();
            return t < kpu.edge(0) ? 0 : kpu.first_after(t) - 1;
        }
        // Each access, recorded whole, whatever the clock window, as the rows are, until the cap stops the recording.
        // Its clocks are the L2's.
        void on_access(const L2::Access& a) {
            if (!l2) return;
            const Cycle now = kpu_clock(a.served);
            guarded(now, [&] {
                if (a.served >= kAflowNever) {
                    rec.stop(now, StopWhy::past_u32);
                    return;
                }
                if (!room(now, kAflowBankBytes)) return;
                const auto u16 = [](std::uint64_t v) { return static_cast<std::uint32_t>(v > 0xFFFF ? 0xFFFF : v); };
                detail::put32(banks, a.requested);
                detail::put32(banks, a.served);
                detail::put32(banks, a.stalls > kAflowNever ? kAflowNever : a.stalls);
                detail::put32(banks, a.last_stall == L2::kNoStall ? kAflowNever : a.last_stall);
                detail::put16(banks, a.bank);
                detail::put8(banks, a.write ? 1u : 0u);
                detail::put8(banks, static_cast<std::uint32_t>(a.client));
                detail::put16(banks, a.port);
                detail::put16(banks, a.slot);
                detail::put16(banks, a.row);
                detail::put32(banks, a.request & 0xFFFFFFFFu);
                detail::put8(banks, static_cast<std::uint32_t>(a.tile.matrix));
                detail::put8(banks, (a.first ? aflow_bank_flag::first : 0u) | (a.last ? aflow_bank_flag::last : 0u) |
                                        (a.merge ? aflow_bank_flag::merge : 0u) | (a.partial ? aflow_bank_flag::partial : 0u));
                detail::put16(banks, u16(a.tile.ti));
                detail::put16(banks, u16(a.tile.tj));
                detail::put16(banks, u16(a.tile.tk));
                ++banks_count;
            });
        }

        // Each slot-pool operation, recorded whole, as the accesses are (version 7). Its clock is the L2's.
        void on_slot(const L2::SlotChange& c) {
            if (!l2) return;
            const Cycle now = kpu_clock(c.clock);
            guarded(now, [&] {
                if (c.clock >= kAflowNever) {
                    rec.stop(now, StopWhy::past_u32);
                    return;
                }
                if (!room(now, kAflowSlotBytes)) return;
                const auto u16 = [](std::uint64_t v) { return static_cast<std::uint32_t>(v > 0xFFFF ? 0xFFFF : v); };
                detail::put32(slots, c.clock);
                detail::put16(slots, c.slot);
                detail::put8(slots, static_cast<std::uint32_t>(c.from));
                detail::put8(slots, static_cast<std::uint32_t>(c.to));
                detail::put8(slots, static_cast<std::uint32_t>(c.op));
                detail::put8(slots, static_cast<std::uint32_t>(c.tile.matrix));
                detail::put16(slots, u16(c.tile.ti));
                detail::put16(slots, u16(c.tile.tj));
                detail::put16(slots, u16(c.tile.tk));
                ++slots_count;
            });
        }

        void on_pes(Cycle now, const std::vector<AflowPeEntry>& occupied) {
            if (!in_window(now) || occupied.empty()) return;
            if (!room(now, 8 + occupied.size() * kAflowPeBytes)) return;
            detail::put32(pes, detail::clock32(now));
            detail::put32(pes, occupied.size());
            for (const AflowPeEntry& e : occupied) {
                detail::put16(pes, e.row);
                detail::put16(pes, e.col);
                detail::put8(pes, static_cast<std::uint8_t>(e.loc));
                detail::put8(pes, e.flags);
                detail::put16(pes, e.command);
                detail::put16(pes, e.k);
                detail::put16(pes, e.origin_row);
                detail::put32(pes, e.value);
            }
            ++pes_frames;
        }
        void on_edge(Cycle now, AflowEdge e, std::uint32_t index, std::uint32_t command, std::uint32_t k_or_row,
                     std::uint8_t flags, std::uint32_t value) {
            if (!in_window(now) || !room(now, kAflowEdgeBytes)) return;
            detail::put32(edges, detail::clock32(now));
            detail::put8(edges, static_cast<std::uint8_t>(e));
            detail::put16(edges, index);
            detail::put16(edges, command);
            detail::put16(edges, k_or_row);
            detail::put8(edges, flags);
            detail::put32(edges, value);
            ++edges_count;
        }
        // Rows are recorded whole, whatever the clock window (32 bytes each), until the cap stops the recording.
        void on_read(Cycle now, std::uint32_t row, AflowSide side, std::uint32_t lane, std::uint32_t buffer,
                     std::uint32_t command, std::uint32_t slot, std::uint32_t l2_row, bool copy) {
            if (row != rows.size() + dropped)
                throw std::logic_error("cycle::AflowRecorder: node " + std::to_string(node) + "'s row " + std::to_string(row) +
                                       " read out of order");
            // Counted dropped until its append succeeds: an append that fails (and stops the recording) leaves the row
            // dropped, so the reads after it keep their sequence (CodeRabbit on #842).
            ++dropped;
            if (!room(now, kAflowRowBytes)) return;
            Row w;
            w.issued = detail::clock32(now);
            if (copy) w.returned = w.issued;   // a copy reads nothing from L2: it has its row as it is "read"
            w.side = side;
            w.lane = static_cast<std::uint16_t>(lane);
            w.command = static_cast<std::uint16_t>(command);
            w.l2_slot = static_cast<std::uint16_t>(slot);
            w.l2_row = static_cast<std::uint16_t>(l2_row);
            const StreamerCommand& c = program.at(command);
            const bool init_row = side == AflowSide::Init;
            w.flags = std::uint8_t((c.first ? aflow_row_flag::first : 0) | (c.last ? aflow_row_flag::last : 0) |
                                   (!init_row && c.init.lanes > 0 ? aflow_row_flag::init : 0) |
                                   (c.negate ? aflow_row_flag::negate : 0) | (copy ? aflow_row_flag::copy : 0) |
                                   ((buffer & 3u) << aflow_row_flag::buffer_shift));
            detail::aflow_fault_point();
            rows.push_back(w);
            --dropped;
        }
        // Fires are recorded whole, whatever the clock window (44 bytes each), as rows are, until the cap stops the
        // recording. The binding gates are the ones that held last: the ones at the fire clock.
        void on_fire(const AflowFire& f) {
            if (f.command != fires.size() + fires_dropped)
                throw std::logic_error("cycle::AflowRecorder: node " + std::to_string(node) + "'s command " +
                                       std::to_string(f.command) + " fired out of order");
            // Counted dropped until its append succeeds, as a row is (on_read).
            ++fires_dropped;
            if (!room(f.fired, kAflowFireBytes)) return;
            const Cycle gate[9] = {f.order, f.interval, f.a, f.b, f.init, f.halo, f.slot, f.drain, f.buffer};
            Fire w;
            w.clocks[0] = detail::clock32(f.fired);
            for (unsigned i = 0; i < 9; ++i) {
                // A gate holds no later than the fire (it fired in the first clock all held), so each fits the u32.
                w.clocks[i + 1] = gate[i] == kAflowGateNone ? kAflowNever : detail::clock32(gate[i]);
                if (gate[i] == f.fired) w.binding |= std::uint16_t(1u << i);
            }
            if (f.merge) w.binding |= aflow_gate::merge;
            w.command = static_cast<std::uint16_t>(f.command);
            fires.push_back(w);   // guarded: an allocation that fails here stops the recording, as a row's does
            --fires_dropped;
        }
        Row* row_at(std::uint32_t row) {
            if (row >= rows.size()) return nullptr;   // dropped past the cap
            return &rows[row];
        }
        // Whether a row's clock `now` may still be written: the recording has not stopped, and `now` fits the record's
        // u32 (past it, the recording stops at `now`).
        bool live(Cycle now) {
            if (rec.truncated_at_) return false;   // the record stops whole at the clock it stopped
            if (now >= kAflowNever) {
                rec.stop(now, StopWhy::past_u32);
                return false;
            }
            return true;
        }
        void on_return(Cycle now, std::uint32_t row) {
            if (!live(now)) return;
            if (Row* w = row_at(row)) w->returned = detail::clock32(now);
        }
        void on_write(Cycle now, std::uint32_t row, std::uint32_t elements, bool seamless,
                      std::span<const std::uint8_t> bytes, std::uint32_t word_bytes) {
            if (!live(now)) return;
            Row* w = row_at(row);
            if (!w) return;
            // Its words, decoded from the bytes written (a row whose bytes do not hold its elements has none). Taken
            // first: a recording the cap stops here stops whole, before the row's write clock.
            const bool has_words = word_bytes > 0 && word_bytes <= 4 && bytes.size() >= std::size_t(elements) * word_bytes;
            if (has_words && elements > 0) {
                // The words stream's index is a u32 too: past it, the record stops as at its cap.
                if (words.size() / 4 + elements >= kAflowNever) {
                    rec.stop(now, StopWhy::cap);
                    return;
                }
                if (!room(now, std::size_t(elements) * 4)) return;
                const auto at = static_cast<std::uint32_t>(words.size() / 4);
                for (std::uint32_t k = 0; k < elements; ++k) {
                    std::uint32_t v = 0;
                    for (std::uint32_t i = 0; i < word_bytes; ++i) v |= std::uint32_t(bytes[std::size_t(k) * word_bytes + i]) << (8 * i);
                    detail::put32(words, v);
                }
                w->words_at = at;
            }
            w->written = detail::clock32(now);
            w->elements = static_cast<std::uint16_t>(elements);
            if (seamless) w->flags |= aflow_row_flag::seamless;
            if (w->side == AflowSide::Init) {   // its C words leave at once, onto the south links
                w->first_out = w->last_out = w->written;
            } else if (w->side == AflowSide::A || w->side == AflowSide::B) {
                const std::size_t l = lane_index(w->side, w->lane);
                current[l] = row;
                lane_now[l].loaded = true;
            }
        }
        void on_stream(Cycle now, AflowSide side, std::uint32_t lane, std::uint32_t k, bool emptied) {
            const std::size_t l = lane_index(side, lane);
            lane_now[l].streamed_k = k;
            if (current[l] == kNone || !live(now)) return;
            if (Row* w = row_at(static_cast<std::uint32_t>(current[l]))) {
                if (k == 0) w->first_out = detail::clock32(now);
                if (emptied) w->last_out = detail::clock32(now);
            }
            if (emptied) current[l] = kNone;   // the row is done: the buffer's next write installs its own
        }
        void on_lanes(Cycle now, const L1LaneBuffers& a, const L1LaneBuffers& b) {
            bool any = false;
            for (std::uint32_t i = 0; i < R + C && !any; ++i) {
                const L1LaneBuffers& lb = i < R ? a : b;
                const std::uint32_t m = i < R ? i : i - R;
                any = lb.left(m) > 0 || lane_now[i].loaded || lane_now[i].streamed_k != 0xFFFF;
            }
            if (any && in_window(now) && room(now, 4 + std::size_t(R + C) * kAflowLaneBytes)) {
                detail::put32(lanes, detail::clock32(now));
                for (std::uint32_t i = 0; i < R + C; ++i) {
                    const L1LaneBuffers& lb = i < R ? a : b;
                    const std::uint32_t m = i < R ? i : i - R;
                    detail::put16(lanes, lb.left(m));
                    detail::put16(lanes, lb.command(m));
                    detail::put8(lanes, lb.credit(m) ? 1 : 0);
                    detail::put8(lanes, lane_now[i].loaded ? 1 : 0);
                    detail::put16(lanes, lane_now[i].streamed_k);
                }
                ++lanes_frames;
            }
            for (LaneNow& l : lane_now) l = LaneNow{};
        }
        // The result side (version 4). Words and result rows are recorded whole, whatever the clock window, as rows
        // are; the FIFOs' frames in the window. A result row's "whole" is the clock its tile's last column's word came
        // in: the receiver writes it no earlier (aflow_check.py A15).
        void on_word_in(Cycle now, std::uint32_t col, std::uint32_t phase, std::uint32_t command, std::uint32_t row,
                        bool padded) {
            // A word that opens a row takes its result row's bytes too, in one reservation: the cap keeps both or
            // neither, so a record it stops holds no word without its row (CodeRabbit's local review).
            const std::uint64_t key = (std::uint64_t(command) << 32) | row;
            auto it = padded ? open.end() : open.find(key);
            const bool opens = !padded && it == open.end();
            if (!room(now, kAflowRwordBytes + (opens ? kAflowResultBytes : 0))) return;
            detail::put32(rwords, detail::clock32(now));
            detail::put16(rwords, col);
            detail::put16(rwords, command);
            detail::put16(rwords, row);
            detail::put8(rwords, phase);
            detail::put8(rwords, padded ? aflow_rword_flag::padded : 0);
            ++rwords_count;
            if (padded) return;
            if (opens) {
                Result w;
                w.first_in = detail::clock32(now);
                w.command = static_cast<std::uint16_t>(command);
                w.row = static_cast<std::uint16_t>(row);
                w.phase = static_cast<std::uint8_t>(phase);
                // Its destination from its command, so a row still in the FIFOs when the run stops names its slot.
                if (const auto& res = program.at(command).result) {
                    w.slot = static_cast<std::uint16_t>(res->slot);
                    if (res->merge) w.flags |= aflow_result_flag::merge;
                }
                detail::aflow_fault_point();
                results.push_back(w);
                it = open.emplace(key, results.size() - 1).first;
            }
            Result& w = results[it->second];
            if (++w.words == program.at(command).b.lanes) w.whole = detail::clock32(now);
        }
        void on_row_written(Cycle now, std::uint32_t command, std::uint32_t row, std::uint32_t phase, std::uint32_t slot,
                            bool merge) {
            (void)phase;   // the row's, from its first word
            if (!live(now)) return;
            const auto it = open.find((std::uint64_t(command) << 32) | row);
            if (it == open.end()) return;   // dropped past the cap
            Result& w = results[it->second];
            w.written = detail::clock32(now);
            w.slot = static_cast<std::uint16_t>(slot);
            if (merge) w.flags |= aflow_result_flag::merge;
            open.erase(it);
        }
        // The east receiver (version 8), recorded whole as the result rows are: a row opens with its first element.
        void on_east_in(Cycle now, std::uint32_t lane, std::uint32_t command, std::uint32_t k) {
            (void)k;   // in order: the Combiner refuses a row out of it (combiner.hpp)
            const std::uint64_t key = (std::uint64_t(command) << 32) | lane;
            auto it = east_open.find(key);
            if (it == east_open.end()) {
                if (!room(now, kAflowEastBytes)) return;
                const StreamerCommand& c = program.at(command);
                East w;
                w.first_in = detail::clock32(now);
                w.command = static_cast<std::uint16_t>(command);
                w.lane = static_cast<std::uint16_t>(lane);
                w.row = static_cast<std::uint16_t>(c.pass ? lane - c.pass->first : lane);
                w.elements = static_cast<std::uint16_t>(c.k);
                if (c.result) {
                    w.slot = static_cast<std::uint16_t>(c.result->slot);
                    if (c.result->epilogue.relu) w.flags |= aflow_east_flag::relu;
                }
                detail::aflow_fault_point();
                east.push_back(w);
                it = east_open.emplace(key, east.size() - 1).first;
            } else if (!live(now)) {
                return;
            }
            East& w = east[it->second];
            if (++w.got == w.elements) w.whole = detail::clock32(now);
        }
        void on_east_written(Cycle now, std::uint32_t command, std::uint32_t row, std::uint32_t lane, std::uint32_t slot) {
            (void)row;   // the row's, from its lane
            if (!live(now)) return;
            const auto it = east_open.find((std::uint64_t(command) << 32) | lane);
            if (it == east_open.end()) return;   // dropped past the cap
            East& w = east[it->second];
            w.written = detail::clock32(now);
            w.slot = static_cast<std::uint16_t>(slot);
            east_open.erase(it);
        }
        void on_fifos(Cycle now, std::span<const std::uint16_t> occupancy) {
            bool any = false;
            for (std::uint16_t v : occupancy) any = any || v != 0;
            // A frame when the FIFOs hold anything, and the first clock they hold nothing again: so a clock with no
            // frame held nothing.
            if (!any && !fifos_held) return;
            fifos_held = any;
            if (!in_window(now) || !room(now, 4 + occupancy.size() * 2)) return;
            detail::put32(fifos, detail::clock32(now));
            for (std::uint16_t v : occupancy) detail::put16(fifos, v);
            ++fifos_frames;
        }

        [[nodiscard]] std::size_t lane_index(AflowSide side, std::uint32_t lane) const {
            return side == AflowSide::A ? lane : std::size_t(R) + lane;
        }

        AflowRecorder& rec;
        std::uint32_t node;
        std::string block;
        std::string array_name;   // the component's name, the one a fault message names ("cycle::PEArray <name> at cycle N")
        PEArray* array;
        Streamer* st;
        Combiner* combiner;
        L2* l2;                     // null: no L2 observed
        nlohmann::json l2_config;   // its geometry and clock (null: none)
        std::vector<L2::BankStats> bank_stats;   // its counters, kept at detach
        std::uint32_t fifo_depth;   // its phase FIFOs' depth; 0: no Combiner observed
        StreamerProgram program;   // a copy: the record's commands outlive the run
        std::uint32_t R, C, a_depth, b_depth, read_delay;
        ::sw::kpu::schedule::SpaceTimeMap map;   // the Streamer's schedule's map (A19, #917)
        std::string element_format, accumulator_format;   // the values' number systems, as universal_dtypes names them
        ArrayTap array_tap;
        StreamTap stream_tap;
        CombinerTap combiner_tap;
        L2Tap l2_tap;
        std::vector<std::uint8_t> banks;   // version 6: the L2's accesses
        std::uint64_t banks_count = 0;
        std::vector<std::uint8_t> slots;   // version 7: the L2's slot-pool operations
        std::uint64_t slots_count = 0;
        std::vector<Row> rows;
        std::vector<Result> results;
        std::map<std::uint64_t, std::size_t> open;   // (command, row) -> its result row, until written
        std::vector<East> east;                      // version 8: the east receiver's rows
        std::map<std::uint64_t, std::size_t> east_open;   // (command, lane) -> its east row, until written
        std::vector<std::uint8_t> rwords, fifos;
        std::uint64_t rwords_count = 0, fifos_frames = 0;
        bool fifos_held = false;   // the last frame held a word
        std::vector<Fire> fires;
        std::size_t fires_dropped = 0;   // fires after the cap stopped the recording
        std::size_t dropped = 0;   // rows read after the cap stopped the recording
        std::vector<std::uint8_t> pes, lanes, edges, words;
        std::uint64_t pes_frames = 0, lanes_frames = 0, edges_count = 0;
        std::vector<LaneNow> lane_now;
        std::vector<std::size_t> current;   // by lane (A then B): the row its stream buffer holds
    };

    AflowWindow window_;
    double period_ps_;
    std::string producer_;
    std::vector<std::unique_ptr<Node>> nodes_;
    std::map<std::uint32_t, std::vector<std::uint64_t>> steps_;   // command_steps()
    std::map<std::uint64_t, std::string> tile_names_;             // tile_names()
    std::uint64_t bytes_ = 0;
    std::optional<Cycle> truncated_at_;
    enum class StopWhy : std::uint8_t { none, cap, out_of_memory, past_u32 };
    StopWhy stop_why_ = StopWhy::none;
    Cycle stopped_at_ = 0;
    // Stop the recording at `now`, for `why`: truncated_at, and (but for the cap) the manifest's "incomplete". The
    // first stop is the record's, clock and cause together; a later one changes nothing. It allocates nothing, so an
    // out-of-memory handler can call it (CodeRabbit on #842).
    void stop(Cycle now, StopWhy why) noexcept {
        if (truncated_at_) return;
        truncated_at_ = now;
        stop_why_ = why;
        stopped_at_ = now;
    }
};

// Write `r` as the bundle `dir`: into `dir`.tmp, then renamed over `dir` (which the caller has made sure is absent or
// its own earlier aflow bundle, and removed). A temporary already there is removed only when it is an aflow bundle
// (or empty): the manifest is written first, so one a failed write left behind is. Anything else is refused, never
// removed. Throws std::runtime_error on a write that fails.
inline void write_aflow(const AflowRecord& r, const std::string& dir) {
    namespace fs = std::filesystem;
    const std::string tmp = dir + ".tmp";
    std::error_code ec;
    const std::string k = program::record::bundle_format(tmp);
    if (k != "absent" && k != "empty" && k != "kpu-aflow")
        throw std::runtime_error("write_aflow: " + tmp + " is not a kpu-aflow bundle; it is not removed");
    fs::remove_all(tmp, ec);
    if (ec) throw std::runtime_error("write_aflow: cannot remove the earlier " + tmp + ": " + ec.message());
    fs::create_directories(tmp);
    {
        std::ofstream out(tmp + "/manifest.json");
        out << r.manifest.dump(2) << "\n";
        out.close();
        if (!out) throw std::runtime_error("write_aflow: cannot write " + tmp + "/manifest.json");
    }
    for (const auto& [name, bytes] : r.streams) {
        std::ofstream out(tmp + "/" + name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.close();
        if (!out) throw std::runtime_error("write_aflow: cannot write " + tmp + "/" + name);
    }
    fs::rename(tmp, dir, ec);
    if (ec) throw std::runtime_error("write_aflow: cannot rename " + tmp + " to " + dir + ": " + ec.message());
}

}  // namespace sw::kpu::cycle
