// ============================================================================
// src/program/deployment_json.cpp
// The JSON edge of a DeploymentSpec. See the header for the format contract.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <nlohmann/json.hpp>

#include <fstream>
#include <set>
#include <sstream>

namespace sw::kpu::program::platform {

namespace {

// ORDERED, not the default. nlohmann's `json` sorts keys, which is deterministic but puts
// "analytical" before "name" -- and a spec file is meant to be read and diffed, which is the
// same reason the tile-op trace format is text at all. Insertion order lets the canonical output read
// like the ADR's example, and the writer fixes the order, so the bytes stay deterministic.
using json = nlohmann::ordered_json;

// Every key this reader understands, per object. An unknown key is refused against
// these sets, so the vocabulary is stated ONCE rather than implied by a chain of
// if-present checks — which is what lets the refusal list the keys that would work.
const std::set<std::string>& device_keys() {
    static const std::set<std::string> k = {"name",          "topology", "compute_tiles",
                                            "macs_per_cycle", "element_bytes",
                                            "dma",           "l3",       "l2",
                                            "l1",            "movers",   "analytical",
                                            "array",         "memory",   "cpu",
                                            "noc",           "fabric",   "systolic",
                                            "combiner"};
    return k;
}
// A dmm_mesh is hierarchical (#635): SoC -> cluster -> sub-cluster -> resource. These are its keys;
// the flat ones are its views, derived from them, and refused when written.
const std::set<std::string>& mesh_device_keys() {
    static const std::set<std::string> k = {"name", "topology", "array", "cluster", "noc", "memory", "cpu", "analytical"};
    return k;
}
const std::set<std::string>& cluster_keys() {
    static const std::set<std::string> k = {"l3_tile", "compute_tile"};
    return k;
}
const std::set<std::string>& l3_tile_keys() {
    static const std::set<std::string> k = {"capacity_tiles", "slot_bytes", "banks", "bank_ports", "block_movers", "noc_ports",
                                            "l2_ports"};
    return k;
}
const std::set<std::string>& block_mover_keys() {
    static const std::set<std::string> k = {"bytes_per_cycle", "vector"};
    return k;
}
const std::set<std::string>& compute_tile_keys() {
    static const std::set<std::string> k = {"l2", "streamers", "l1", "fabric", "combiner"};
    return k;
}
const std::set<std::string>& ct_l2_keys() {
    static const std::set<std::string> k = {"slots", "banks", "rows_per_slot", "row_bytes", "sram"};
    return k;
}
const std::set<std::string>& ct_l2_sram_keys() {
    static const std::set<std::string> k = {"macro", "group", "slot_groups"};
    return k;
}
const std::set<std::string>& ct_streamer_keys() {
    static const std::set<std::string> k = {"count", "bytes_per_cycle"};
    return k;
}
const std::set<std::string>& ct_fabric_keys() {
    static const std::set<std::string> k = {"pe_rows", "pe_cols", "dataflow", "element_bytes", "mac", "schedules"};
    return k;
}
const std::set<std::string>& schedule_keys() {
    static const std::set<std::string> k = {"tau", "u"};
    return k;
}
const std::set<std::string>& mesh_noc_keys() {
    static const std::set<std::string> k = {"link_bytes_per_cycle", "link_queue_blocks", "credit_queue"};
    return k;
}
const std::set<std::string>& mesh_memory_keys() {
    static const std::set<std::string> k = {"controllers", "controller_ghz", "write_batch", "read_idle_clocks", "dram",
                                            "dma", "periphery"};
    return k;
}
const std::set<std::string>& mesh_dma_keys() {
    static const std::set<std::string> k = {"engines_per_controller", "bytes_per_cycle", "burst_bytes", "window"};
    return k;
}
const std::set<std::string>& systolic_keys() {
    static const std::set<std::string> k = {
        "dataflow",  "input_bits", "weight_bits", "acc_bits",   "grid_rows",        "grid_cols",
        "tile_rows", "tile_cols",  "l2_slots",    "acc_slots",  "sp_banks",         "sp_rows_per_bank",
        "acc_banks", "acc_rows_per_bank",         "spad_read_delay", "acc_latency", "sp_macro", "acc_macro"};
    return k;
}
const std::set<std::string>& dma_keys() {
    // "burst" is the ADR's spelling; "burst_bytes" is canonical (§ header).
    static const std::set<std::string> k = {"engines", "bytes_per_cycle", "burst",
                                            "burst_bytes", "window"};
    return k;
}
const std::set<std::string>& l3_keys() {
    static const std::set<std::string> k = {"tiles", "banks", "capacity_tiles"};
    return k;
}
const std::set<std::string>& l2_keys() {
    static const std::set<std::string> k = {"banks_per_tile"};
    return k;
}
const std::set<std::string>& l1_keys() {
    static const std::set<std::string> k = {"vectors"};
    return k;
}
const std::set<std::string>& fabric_keys() {
    static const std::set<std::string> k = {"pe_rows", "pe_cols", "dataflow"};
    return k;
}
const std::set<std::string>& array_keys() {
    static const std::set<std::string> k = {"rows", "cols"};
    return k;
}
const std::set<std::string>& memory_keys() {
    static const std::set<std::string> k = {"controllers", "controller_ghz", "write_batch", "read_idle_clocks", "dram"};
    return k;
}
const std::set<std::string>& dram_keys() {
    static const std::set<std::string> k = {
        "technology",  "channels",   "channel_width_bits", "ranks",
        "bank_groups", "banks_per_group", "page_bytes",    "burst_bytes",
        "data_rate_mtps", "capacity_bytes", "map",         "xor_folds"};
    return k;
}
const std::set<std::string>& xor_fold_keys() {
    static const std::set<std::string> k = {"into", "from", "bits", "from_lsb"};
    return k;
}
const std::set<std::string>& noc_keys() {
    static const std::set<std::string> k = {"hub_buffer_blocks", "port"};
    return k;
}
const std::set<std::string>& periphery_keys() {
    static const std::set<std::string> k = {"topology", "queue_blocks", "mc_after_port"};
    return k;
}
const std::set<std::string>& noc_port_keys() {
    static const std::set<std::string> k = {"input_queue_blocks", "output_queue_blocks",
                                            "arbitration"};
    return k;
}
const std::set<std::string>& cpu_keys() {
    static const std::set<std::string> k = {"harts"};
    return k;
}
const std::set<std::string>& mover_keys() {
    static const std::set<std::string> k = {"block_movers",   "bm_bytes_per_cycle",
                                            "streamers",      "str_bytes_per_cycle",
                                            "noc_links",      "noc_bytes_per_cycle",
                                            "vector"};
    return k;
}
const std::set<std::string>& vector_site_keys() {
    static const std::set<std::string> k = {"bm", "str"};
    return k;
}
const std::set<std::string>& vector_unit_keys() {
    static const std::set<std::string> k = {"lanes", "rate", "ops"};
    return k;
}
const std::set<std::string>& analytical_keys() {
    static const std::set<std::string> k = {"bytes_per_cycle", "pj_per_mac", "pj_per_byte"};
    return k;
}

std::string joined(const std::set<std::string>& keys) {
    std::string out;
    for (const std::string& k : keys) out += (out.empty() ? "" : ", ") + k;
    return out;
}

void reject_unknown(const json& obj, const std::set<std::string>& allowed,
                    const std::string& where) {
    if (!obj.is_object())
        throw SpecError("deployment: " + where + " must be a JSON object");
    for (auto it = obj.begin(); it != obj.end(); ++it)
        if (allowed.count(it.key()) == 0)
            throw SpecError("deployment: " + where + ": unknown key '" + it.key() +
                            "'; understood keys are " + joined(allowed));
}

// Numbers are read through these rather than json::get<>, so a wrong TYPE is a spec
// error with a field name rather than an nlohmann type exception, and so a negative
// count cannot wrap into an enormous Dim.
Dim read_dim(const json& obj, const char* key, Dim fallback, const std::string& where) {
    if (!obj.contains(key)) return fallback;
    const json& v = obj.at(key);
    if (!v.is_number_integer() && !v.is_number_unsigned())
        throw SpecError("deployment: " + where + "." + key + " must be an integer");
    const long long raw = v.get<long long>();
    if (raw < 0)
        throw SpecError("deployment: " + where + "." + key + " must not be negative (got " +
                        std::to_string(raw) + ")");
    if (raw > 0xFFFFFFFFll)
        throw SpecError("deployment: " + where + "." + key + " is out of range");
    return static_cast<Dim>(raw);
}

double read_double(const json& obj, const char* key, double fallback,
                   const std::string& where) {
    if (!obj.contains(key)) return fallback;
    const json& v = obj.at(key);
    if (!v.is_number())
        throw SpecError("deployment: " + where + "." + key + " must be a number");
    return v.get<double>();
}

std::string read_string(const json& obj, const char* key, const std::string& fallback,
                        const std::string& where) {
    if (!obj.contains(key)) return fallback;
    const json& v = obj.at(key);
    if (!v.is_string())
        throw SpecError("deployment: " + where + "." + key + " must be a string");
    return v.get<std::string>();
}

// A vector unit's object: {lanes, rate, ops}, at movers.vector.bm or combiner.
DeviceSpecification::Movers::VectorUnit read_vector_unit(const json& u, const std::string& wu) {
    reject_unknown(u, vector_unit_keys(), wu);
    DeviceSpecification::Movers::VectorUnit unit;
    unit.lanes = read_dim(u, "lanes", unit.lanes, wu);
    unit.rate = read_double(u, "rate", unit.rate, wu);
    if (u.contains("ops")) {
        const json& ops = u.at("ops");
        if (!ops.is_array()) throw SpecError("deployment: " + wu + ".ops must be an array of names");
        for (const json& op : ops) {
            if (!op.is_string()) throw SpecError("deployment: " + wu + ".ops must be an array of names");
            unit.ops.push_back(op.get<std::string>());
        }
    }
    return unit;
}

// A 64-bit count. Capacities pass 4 GiB, so read_dim's 32-bit range is not enough; the
// representability limit is 2^53, past which a JSON number is no longer an exact integer for
// every reader (the same bound the tile-flow record keeps).
std::uint64_t read_u64(const json& obj, const char* key, std::uint64_t fallback,
                       const std::string& where) {
    if (!obj.contains(key)) return fallback;
    const json& v = obj.at(key);
    if (v.is_number_unsigned()) {
        const std::uint64_t raw = v.get<std::uint64_t>();
        if (raw > (std::uint64_t{1} << 53))
            throw SpecError("deployment: " + where + "." + key + " is out of range");
        return raw;
    }
    if (v.is_number_integer())
        throw SpecError("deployment: " + where + "." + key + " must not be negative (got " +
                        std::to_string(v.get<long long>()) + ")");
    throw SpecError("deployment: " + where + "." + key + " must be an integer");
}

std::optional<Dim> read_optional_dim(const json& obj, const char* key,
                                     const std::string& where) {
    if (!obj.contains(key)) return std::nullopt;   // ABSENT means "not declared"
    return read_dim(obj, key, 0, where);
}

DeviceSpecification read_mesh_device(const json& obj, const std::string& where);

DeviceSpecification read_device(const json& obj, const std::string& where) {
    if (obj.is_object() && obj.contains("topology") && obj.at("topology").is_string() &&
        obj.at("topology").get<std::string>() == "dmm_mesh")
        return read_mesh_device(obj, where);
    reject_unknown(obj, device_keys(), where);
    DeviceSpecification d;
    d.name = read_string(obj, "name", d.name, where);
    d.topology = read_string(obj, "topology", d.topology, where);
    d.compute_tiles = read_dim(obj, "compute_tiles", d.compute_tiles, where);
    d.macs_per_cycle = read_double(obj, "macs_per_cycle", d.macs_per_cycle, where);
    d.element_bytes = read_dim(obj, "element_bytes", d.element_bytes, where);

    if (obj.contains("dma")) {
        const json& s = obj.at("dma");
        const std::string w = where + ".dma";
        reject_unknown(s, dma_keys(), w);
        if (s.contains("burst") && s.contains("burst_bytes"))
            throw SpecError("deployment: " + w +
                            ": 'burst' and 'burst_bytes' are the same field spelled two "
                            "ways; give one");
        d.dma.engines = read_dim(s, "engines", d.dma.engines, w);
        d.dma.bytes_per_cycle = read_double(s, "bytes_per_cycle", d.dma.bytes_per_cycle, w);
        d.dma.burst_bytes = s.contains("burst") ? read_optional_dim(s, "burst", w)
                                                : read_optional_dim(s, "burst_bytes", w);
        d.dma.window = read_optional_dim(s, "window", w);
    }
    if (obj.contains("l3")) {
        const json& s = obj.at("l3");
        const std::string w = where + ".l3";
        reject_unknown(s, l3_keys(), w);
        d.l3.tiles = read_optional_dim(s, "tiles", w);
        d.l3.banks = read_optional_dim(s, "banks", w);
        d.l3.capacity_tiles = read_dim(s, "capacity_tiles", d.l3.capacity_tiles, w);
    }
    if (obj.contains("l2")) {
        const json& s = obj.at("l2");
        const std::string w = where + ".l2";
        reject_unknown(s, l2_keys(), w);
        d.l2.banks_per_tile = read_optional_dim(s, "banks_per_tile", w);
    }
    if (obj.contains("l1")) {
        const json& s = obj.at("l1");
        const std::string w = where + ".l1";
        reject_unknown(s, l1_keys(), w);
        d.l1.vectors = read_optional_dim(s, "vectors", w);
    }
    if (obj.contains("movers")) {
        const json& s = obj.at("movers");
        const std::string w = where + ".movers";
        reject_unknown(s, mover_keys(), w);
        d.movers.block_movers = read_dim(s, "block_movers", d.movers.block_movers, w);
        d.movers.bm_bytes_per_cycle =
            read_double(s, "bm_bytes_per_cycle", d.movers.bm_bytes_per_cycle, w);
        d.movers.streamers = read_dim(s, "streamers", d.movers.streamers, w);
        d.movers.str_bytes_per_cycle =
            read_double(s, "str_bytes_per_cycle", d.movers.str_bytes_per_cycle, w);
        d.movers.noc_links = read_dim(s, "noc_links", d.movers.noc_links, w);
        d.movers.noc_bytes_per_cycle =
            read_double(s, "noc_bytes_per_cycle", d.movers.noc_bytes_per_cycle, w);
        if (s.contains("vector")) {
            const json& v = s.at("vector");
            const std::string wv = w + ".vector";
            reject_unknown(v, vector_site_keys(), wv);
            if (v.contains("bm")) d.movers.bm_vector = read_vector_unit(v.at("bm"), wv + ".bm");
            // movers.vector.str is the Combiner's spelling before #429 (deprecated).
            if (v.contains("str")) {
                if (obj.contains("combiner"))
                    throw SpecError("deployment: " + where + " declares both combiner and " + wv +
                                    ".str (its deprecated spelling); keep combiner");
                d.combiner = read_vector_unit(v.at("str"), wv + ".str");
            }
        }
    }
    if (obj.contains("combiner")) d.combiner = read_vector_unit(obj.at("combiner"), where + ".combiner");
    if (obj.contains("systolic")) {
        const json& s = obj.at("systolic");
        const std::string w = where + ".systolic";
        reject_unknown(s, systolic_keys(), w);
        // Every field is required: the block states the RTL tile, or is absent.
        for (const std::string& k : systolic_keys())
            if (!s.contains(k)) throw SpecError("deployment: " + w + "." + k + " is required");
        DeviceSpecification::Systolic y;
        y.dataflow = read_string(s, "dataflow", "", w);
        y.input_bits = read_dim(s, "input_bits", 0, w);
        y.weight_bits = read_dim(s, "weight_bits", 0, w);
        y.acc_bits = read_dim(s, "acc_bits", 0, w);
        y.grid_rows = read_dim(s, "grid_rows", 0, w);
        y.grid_cols = read_dim(s, "grid_cols", 0, w);
        y.tile_rows = read_dim(s, "tile_rows", 0, w);
        y.tile_cols = read_dim(s, "tile_cols", 0, w);
        y.l2_slots = read_dim(s, "l2_slots", 0, w);
        y.acc_slots = read_dim(s, "acc_slots", 0, w);
        y.sp_banks = read_dim(s, "sp_banks", 0, w);
        y.sp_rows_per_bank = read_dim(s, "sp_rows_per_bank", 0, w);
        y.acc_banks = read_dim(s, "acc_banks", 0, w);
        y.acc_rows_per_bank = read_dim(s, "acc_rows_per_bank", 0, w);
        y.spad_read_delay = read_dim(s, "spad_read_delay", 0, w);
        y.acc_latency = read_dim(s, "acc_latency", 0, w);
        y.sp_macro = read_string(s, "sp_macro", "", w);
        y.acc_macro = read_string(s, "acc_macro", "", w);
        d.systolic = y;
    }
    if (obj.contains("fabric")) {
        const json& s = obj.at("fabric");
        const std::string w = where + ".fabric";
        reject_unknown(s, fabric_keys(), w);
        d.fabric.pe_rows = read_optional_dim(s, "pe_rows", w);
        d.fabric.pe_cols = read_optional_dim(s, "pe_cols", w);
        if (s.contains("dataflow")) {
            if (!s.at("dataflow").is_string()) throw SpecError("deployment: " + w + ".dataflow must be a string");
            d.fabric.dataflow = s.at("dataflow").get<std::string>();
        }
    }
    if (obj.contains("array")) {
        const json& s = obj.at("array");
        const std::string w = where + ".array";
        reject_unknown(s, array_keys(), w);
        d.array.rows = read_optional_dim(s, "rows", w);
        d.array.cols = read_optional_dim(s, "cols", w);
    }
    if (obj.contains("memory")) {
        const json& s = obj.at("memory");
        const std::string w = where + ".memory";
        reject_unknown(s, memory_keys(), w);
        d.memory.controllers = read_optional_dim(s, "controllers", w);
        if (s.contains("controller_ghz")) d.memory.controller_ghz = read_double(s, "controller_ghz", 0.0, w);
        d.memory.write_batch = read_optional_dim(s, "write_batch", w);
        d.memory.read_idle_clocks = read_optional_dim(s, "read_idle_clocks", w);
        if (s.contains("dram")) {
            const json& r = s.at("dram");
            const std::string wd = w + ".dram";
            reject_unknown(r, dram_keys(), wd);
            DeviceSpecification::Memory::Dram m;
            m.technology = read_string(r, "technology", m.technology, wd);
            m.channels = read_dim(r, "channels", m.channels, wd);
            m.channel_width_bits = read_dim(r, "channel_width_bits", m.channel_width_bits, wd);
            m.ranks = read_dim(r, "ranks", m.ranks, wd);
            m.bank_groups = read_dim(r, "bank_groups", m.bank_groups, wd);
            m.banks_per_group = read_dim(r, "banks_per_group", m.banks_per_group, wd);
            m.page_bytes = read_dim(r, "page_bytes", m.page_bytes, wd);
            m.burst_bytes = read_dim(r, "burst_bytes", m.burst_bytes, wd);
            m.data_rate_mtps = read_dim(r, "data_rate_mtps", m.data_rate_mtps, wd);
            // Required: without it there is no top of memory and no row field.
            if (!r.contains("capacity_bytes"))
                throw SpecError("deployment: " + wd + ".capacity_bytes is required");
            m.capacity_bytes = read_u64(r, "capacity_bytes", 0, wd);
            m.map = read_string(r, "map", m.map, wd);
            if (r.contains("xor_folds")) {
                const json& folds = r.at("xor_folds");
                if (!folds.is_array())
                    throw SpecError("deployment: " + wd + ".xor_folds must be an array");
                for (std::size_t i = 0; i < folds.size(); ++i) {
                    const std::string wf = wd + ".xor_folds[" + std::to_string(i) + "]";
                    reject_unknown(folds[i], xor_fold_keys(), wf);
                    DeviceSpecification::Memory::XorFold f;
                    if (!folds[i].contains("into") || !folds[i].contains("from") ||
                        !folds[i].contains("bits"))
                        throw SpecError("deployment: " + wf + " needs into, from and bits");
                    f.into = read_string(folds[i], "into", "", wf);
                    f.from = read_string(folds[i], "from", "", wf);
                    f.bits = read_dim(folds[i], "bits", 0, wf);
                    f.from_lsb = read_dim(folds[i], "from_lsb", 0, wf);
                    m.xor_folds.push_back(f);
                }
            }
            d.memory.dram = m;
        }
    }
    if (obj.contains("noc")) {
        const json& s = obj.at("noc");
        const std::string w = where + ".noc";
        reject_unknown(s, noc_keys(), w);
        DeviceSpecification::Noc n;
        n.hub_buffer_blocks = read_dim(s, "hub_buffer_blocks", n.hub_buffer_blocks, w);
        if (s.contains("port")) {
            const json& p = s.at("port");
            const std::string wp = w + ".port";
            reject_unknown(p, noc_port_keys(), wp);
            n.port.input_queue_blocks = read_dim(p, "input_queue_blocks", n.port.input_queue_blocks, wp);
            n.port.output_queue_blocks = read_dim(p, "output_queue_blocks", n.port.output_queue_blocks, wp);
            n.port.arbitration = read_string(p, "arbitration", n.port.arbitration, wp);
        }
        d.noc = n;
    }
    if (obj.contains("cpu")) {
        const json& s = obj.at("cpu");
        const std::string w = where + ".cpu";
        reject_unknown(s, cpu_keys(), w);
        d.cpu.harts = read_optional_dim(s, "harts", w);
    }
    if (obj.contains("analytical")) {
        const json& s = obj.at("analytical");
        const std::string w = where + ".analytical";
        reject_unknown(s, analytical_keys(), w);
        d.analytical.bytes_per_cycle =
            read_double(s, "bytes_per_cycle", d.analytical.bytes_per_cycle, w);
        d.analytical.pj_per_mac = read_double(s, "pj_per_mac", d.analytical.pj_per_mac, w);
        d.analytical.pj_per_byte = read_double(s, "pj_per_byte", d.analytical.pj_per_byte, w);
    }
    return d;
}

// The periphery ring (#604), under a dmm_mesh's memory (#635).
DeviceSpecification::Periphery read_periphery(const json& s, const std::string& w) {
    reject_unknown(s, periphery_keys(), w);
    DeviceSpecification::Periphery p;
    p.topology = read_string(s, "topology", p.topology, w);
    p.queue_blocks = read_dim(s, "queue_blocks", p.queue_blocks, w);
    if (s.contains("mc_after_port")) {
        const json& a = s.at("mc_after_port");
        if (!a.is_array()) throw SpecError("deployment: " + w + ".mc_after_port must be an array of port indices");
        for (std::size_t i = 0; i < a.size(); ++i) {
            const json& v = a[i];
            const std::string wi = w + ".mc_after_port[" + std::to_string(i) + "]";
            if (!v.is_number_integer() && !v.is_number_unsigned())
                throw SpecError("deployment: " + wi + " must be an integer");
            const long long raw = v.get<long long>();
            if (raw < 0 || raw > 0xFFFFFFFFll)
                throw SpecError("deployment: " + wi + " must be an edge port index (got " + std::to_string(raw) + ")");
            p.mc_after_port.push_back(static_cast<Dim>(raw));
        }
    }
    return p;
}

// A dmm_mesh: the hierarchy, and nothing flat (#635).
DeviceSpecification read_mesh_device(const json& obj, const std::string& where) {
    static const std::set<std::string> flat = {"compute_tiles", "macs_per_cycle", "element_bytes", "dma", "l3", "l2",
                                               "l1", "movers", "combiner", "fabric", "systolic", "periphery"};
    for (const auto& [key, v] : obj.items())
        if (flat.count(key))
            throw SpecError("deployment: " + where + "." + key + ": on a dmm_mesh this is derived from the hierarchy "
                            "(cluster, noc, memory), never written; write it there");
    reject_unknown(obj, mesh_device_keys(), where);
    DeviceSpecification d;
    d.name = read_string(obj, "name", d.name, where);
    d.topology = "dmm_mesh";
    if (obj.contains("array")) {
        const json& s = obj.at("array");
        const std::string w = where + ".array";
        reject_unknown(s, array_keys(), w);
        d.array.rows = read_optional_dim(s, "rows", w);
        d.array.cols = read_optional_dim(s, "cols", w);
    }
    if (obj.contains("cluster")) {
        const json& s = obj.at("cluster");
        const std::string w = where + ".cluster";
        reject_unknown(s, cluster_keys(), w);
        DeviceSpecification::Cluster c;
        if (s.contains("l3_tile")) {
            const json& t = s.at("l3_tile");
            const std::string wt = w + ".l3_tile";
            reject_unknown(t, l3_tile_keys(), wt);
            auto& l = c.l3_tile;
            l.capacity_tiles = read_dim(t, "capacity_tiles", l.capacity_tiles, wt);
            l.slot_bytes = read_dim(t, "slot_bytes", l.slot_bytes, wt);
            if (l.slot_bytes == 0 || l.slot_bytes % 64 != 0)
                throw SpecError("deployment: " + wt + ".slot_bytes is " + std::to_string(l.slot_bytes) +
                                "; an L3 slot is whole 64-byte beats");
            l.banks = read_dim(t, "banks", l.banks, wt);
            l.bank_ports = read_dim(t, "bank_ports", l.bank_ports, wt);
            l.noc_ports = read_dim(t, "noc_ports", l.noc_ports, wt);
            l.l2_ports = read_dim(t, "l2_ports", l.l2_ports, wt);
            if (t.contains("block_movers")) {
                const json& m = t.at("block_movers");
                const std::string wm = wt + ".block_movers";
                reject_unknown(m, block_mover_keys(), wm);
                l.block_movers.bytes_per_cycle = read_double(m, "bytes_per_cycle", l.block_movers.bytes_per_cycle, wm);
                if (m.contains("vector")) l.block_movers.vector = read_vector_unit(m.at("vector"), wm + ".vector");
            }
        }
        if (s.contains("compute_tile")) {
            const json& t = s.at("compute_tile");
            const std::string wt = w + ".compute_tile";
            reject_unknown(t, compute_tile_keys(), wt);
            auto& k = c.compute_tile;
            if (t.contains("l2")) {
                const json& x = t.at("l2");
                reject_unknown(x, ct_l2_keys(), wt + ".l2");
                k.l2.slots = read_dim(x, "slots", k.l2.slots, wt + ".l2");
                k.l2.banks = read_dim(x, "banks", k.l2.banks, wt + ".l2");
                k.l2.rows_per_slot = read_dim(x, "rows_per_slot", k.l2.rows_per_slot, wt + ".l2");
                k.l2.row_bytes = read_dim(x, "row_bytes", k.l2.row_bytes, wt + ".l2");
                if (x.contains("sram")) {
                    const json& m = x.at("sram");
                    const std::string ws = wt + ".l2.sram";
                    if (!m.is_object()) throw SpecError("deployment: " + ws + " must be an object");
                    reject_unknown(m, ct_l2_sram_keys(), ws);
                    DeviceSpecification::Cluster::ComputeTile::L2::Sram sr;
                    if (!m.contains("macro") || !m.at("macro").is_string())
                        throw SpecError("deployment: " + ws + ".macro must be a string");
                    sr.macro = m.at("macro").get<std::string>();
                    sr.group = read_dim(m, "group", sr.group, ws);
                    if (!m.contains("slot_groups") || !m.at("slot_groups").is_array())
                        throw SpecError("deployment: " + ws + ".slot_groups must be an array, each slot's group");
                    for (std::size_t i = 0; i < m.at("slot_groups").size(); ++i) {
                        const json& g = m.at("slot_groups").at(i);
                        if (!g.is_number_unsigned() || g.get<std::uint64_t>() > 0xFFFFFFFFull)
                            throw SpecError("deployment: " + ws + ".slot_groups[" + std::to_string(i) +
                                            "] must be a non-negative integer, in range");
                        sr.slot_groups.push_back(static_cast<Dim>(g.get<std::uint64_t>()));
                    }
                    k.l2.sram = std::move(sr);
                }
                if (k.l2.rows_per_slot == 0 || k.l2.row_bytes == 0 || (k.l2.row_bytes % 64 != 0 && 64 % k.l2.row_bytes != 0))
                    throw SpecError("deployment: " + wt + ".l2 has " + std::to_string(k.l2.rows_per_slot) + " rows of " +
                                    std::to_string(k.l2.row_bytes) +
                                    " bytes a slot; both non-zero, a row whole 64-byte beats or dividing one (#993)");
            }
            if (t.contains("streamers")) {
                const json& x = t.at("streamers");
                reject_unknown(x, ct_streamer_keys(), wt + ".streamers");
                k.streamers.count = read_dim(x, "count", k.streamers.count, wt + ".streamers");
                k.streamers.bytes_per_cycle = read_double(x, "bytes_per_cycle", k.streamers.bytes_per_cycle, wt + ".streamers");
            }
            if (t.contains("l1")) {
                const json& x = t.at("l1");
                reject_unknown(x, l1_keys(), wt + ".l1");
                k.l1.vectors = read_dim(x, "vectors", k.l1.vectors, wt + ".l1");
            }
            if (t.contains("fabric")) {
                const json& x = t.at("fabric");
                reject_unknown(x, ct_fabric_keys(), wt + ".fabric");
                k.fabric.pe_rows = read_dim(x, "pe_rows", k.fabric.pe_rows, wt + ".fabric");
                k.fabric.pe_cols = read_dim(x, "pe_cols", k.fabric.pe_cols, wt + ".fabric");
                k.fabric.dataflow = read_string(x, "dataflow", k.fabric.dataflow, wt + ".fabric");
                k.fabric.element_bytes = read_dim(x, "element_bytes", k.fabric.element_bytes, wt + ".fabric");
                k.fabric.mac = read_string(x, "mac", k.fabric.mac, wt + ".fabric");
                if (k.fabric.mac != "int8" && k.fabric.mac != "fp32")
                    throw SpecError("deployment: " + wt + ".fabric.mac is \"" + k.fabric.mac +
                                    "\"; the PE array's MAC is \"int8\" (int8 x int8 -> int32) or \"fp32\" (fused)");
                // The array's maps as vectors (#915): [{"tau": [ti, tj, tk], "u": [ui, uj, uk]}, ...]. Checked
                // against the PE links with the rest of the cluster (cluster_problem).
                if (x.contains("schedules")) {
                    const json& ss = x.at("schedules");
                    const std::string ws = wt + ".fabric.schedules";
                    if (!ss.is_array() || ss.empty())
                        throw SpecError("deployment: " + ws + " must be a non-empty array of {\"tau\", \"u\"} entries");
                    for (std::size_t i = 0; i < ss.size(); ++i) {
                        const std::string we = ws + "[" + std::to_string(i) + "]";
                        reject_unknown(ss[i], schedule_keys(), we);
                        const auto vec3 = [&](const char* key) {
                            if (!ss[i].contains(key))
                                throw SpecError("deployment: " + we + " needs \"" + key + "\", three integers");
                            const json& v = ss[i].at(key);
                            if (!v.is_array() || v.size() != 3)
                                throw SpecError("deployment: " + we + "." + key + " must be three integers, over (i, j, k)");
                            sw::kpu::schedule::Vec3 r{};
                            for (std::size_t c = 0; c < 3; ++c) {
                                if (!v[c].is_number_integer())
                                    throw SpecError("deployment: " + we + "." + key + " must be three integers, over (i, j, k)");
                                const auto n = v[c].get<std::int64_t>();
                                if (n < -(std::int64_t(1) << 20) || n > (std::int64_t(1) << 20))
                                    throw SpecError("deployment: " + we + "." + key + "[" + std::to_string(c) + "] is " +
                                                    std::to_string(n) + "; a component is within +-2^20");
                                r[c] = static_cast<int>(n);
                            }
                            return r;
                        };
                        k.fabric.schedules.push_back({vec3("tau"), vec3("u")});
                    }
                }
            }
            if (t.contains("combiner")) k.combiner = read_vector_unit(t.at("combiner"), wt + ".combiner");
        }
        d.cluster = c;
    }
    if (obj.contains("noc")) {
        const json& s = obj.at("noc");
        const std::string w = where + ".noc";
        reject_unknown(s, mesh_noc_keys(), w);
        DeviceSpecification::MeshNoc n;
        n.link_bytes_per_cycle = read_double(s, "link_bytes_per_cycle", n.link_bytes_per_cycle, w);
        n.link_queue_blocks = read_dim(s, "link_queue_blocks", n.link_queue_blocks, w);
        n.credit_queue = read_dim(s, "credit_queue", n.credit_queue, w);
        d.mesh_noc = n;
    }
    if (obj.contains("memory")) {
        const json& s = obj.at("memory");
        const std::string w = where + ".memory";
        reject_unknown(s, mesh_memory_keys(), w);
        // controllers and dram as on any device
        json plain = json::object();
        for (const char* k : {"controllers", "controller_ghz", "write_batch", "read_idle_clocks", "dram"})
            if (s.contains(k)) plain[k] = s.at(k);
        const DeviceSpecification m = read_device(json{{"memory", plain}}, where);
        d.memory = m.memory;
        if (s.contains("dma")) {
            const json& x = s.at("dma");
            const std::string wd = w + ".dma";
            reject_unknown(x, mesh_dma_keys(), wd);
            const Dim per = read_dim(x, "engines_per_controller", 1, wd);
            const std::uint64_t engines = std::uint64_t(per) * d.memory.controllers.value_or(1);
            if (engines > 0xFFFFFFFFull)
                throw SpecError("deployment: " + wd + ".engines_per_controller (" + std::to_string(per) + ") over " +
                                std::to_string(d.memory.controllers.value_or(1)) + " controllers is more engines than the spec can count");
            d.dma.engines = static_cast<Dim>(engines);
            d.dma.bytes_per_cycle = read_double(x, "bytes_per_cycle", d.dma.bytes_per_cycle, wd);
            d.dma.burst_bytes = read_optional_dim(x, "burst_bytes", wd);
            d.dma.window = read_optional_dim(x, "window", wd);
        } else {
            d.dma.engines = d.memory.controllers.value_or(1);
        }
        if (s.contains("periphery")) d.periphery = read_periphery(s.at("periphery"), w + ".periphery");
    }
    if (obj.contains("cpu")) {
        const json& s = obj.at("cpu");
        reject_unknown(s, cpu_keys(), where + ".cpu");
        d.cpu.harts = read_optional_dim(s, "harts", where + ".cpu");
    }
    if (obj.contains("analytical")) {
        const json& s = obj.at("analytical");
        const std::string w = where + ".analytical";
        reject_unknown(s, analytical_keys(), w);
        d.analytical.bytes_per_cycle = read_double(s, "bytes_per_cycle", d.analytical.bytes_per_cycle, w);
        d.analytical.pj_per_mac = read_double(s, "pj_per_mac", d.analytical.pj_per_mac, w);
        d.analytical.pj_per_byte = read_double(s, "pj_per_byte", d.analytical.pj_per_byte, w);
    }
    derive_mesh_views(d);
    return d;
}

json memory_json(const DeviceSpecification& d) {
        json mem = json::object();
        if (d.memory.controllers) mem["controllers"] = *d.memory.controllers;
        if (d.memory.controller_ghz) mem["controller_ghz"] = *d.memory.controller_ghz;
        if (d.memory.write_batch) mem["write_batch"] = *d.memory.write_batch;
        if (d.memory.read_idle_clocks) mem["read_idle_clocks"] = *d.memory.read_idle_clocks;
        if (d.memory.dram) {
            const auto& m = *d.memory.dram;
            json r = json::object();
            r["technology"] = m.technology;
            r["channels"] = m.channels;
            r["channel_width_bits"] = m.channel_width_bits;
            r["ranks"] = m.ranks;
            r["bank_groups"] = m.bank_groups;
            r["banks_per_group"] = m.banks_per_group;
            r["page_bytes"] = m.page_bytes;
            r["burst_bytes"] = m.burst_bytes;
            r["data_rate_mtps"] = m.data_rate_mtps;
            r["capacity_bytes"] = m.capacity_bytes;
            r["map"] = m.map;
            if (!m.xor_folds.empty()) {
                json folds = json::array();
                for (const auto& f : m.xor_folds)
                    folds.push_back(json{{"into", f.into}, {"from", f.from},
                                         {"bits", f.bits}, {"from_lsb", f.from_lsb}});
                r["xor_folds"] = folds;
            }
            mem["dram"] = r;
        }
        return mem;
}

// A dmm_mesh: the hierarchy, and nothing flat (#635); the flat fields are its views.
json write_mesh_device(const DeviceSpecification& d) {
    // The hierarchy is what is written, so it must be the spec: a flat field edited to disagree with
    // it would be dropped silently, and a zero controller count would divide below.
    if (const std::string bad = mesh_problem(d); !bad.empty())
        throw SpecError("deployment: device \"" + d.name + "\": " + bad);
    if (d.memory.controllers.value_or(1) == 0) throw SpecError("deployment: device \"" + d.name + "\": memory.controllers is zero");
    json o = json::object();
    o["name"] = d.name;
    o["topology"] = d.topology;
    json arr = json::object();
    if (d.array.rows) arr["rows"] = *d.array.rows;
    if (d.array.cols) arr["cols"] = *d.array.cols;
    o["array"] = arr;
    const auto unit_json = [](const DeviceSpecification::Movers::VectorUnit& u) {
        return json{{"lanes", u.lanes}, {"rate", u.rate}, {"ops", u.ops}};
    };
    if (d.cluster) {
        const auto& t = d.cluster->l3_tile;
        const auto& k = d.cluster->compute_tile;
        json bm = json{{"bytes_per_cycle", t.block_movers.bytes_per_cycle}};
        if (t.block_movers.vector) bm["vector"] = unit_json(*t.block_movers.vector);
        json l3 = json{{"capacity_tiles", t.capacity_tiles}, {"banks", t.banks}, {"bank_ports", t.bank_ports},
                       {"block_movers", bm}, {"noc_ports", t.noc_ports}, {"l2_ports", t.l2_ports}};
        // The slot sizes only when not the defaults (#759): a default deck's bytes, and its digest, stay as they were.
        if (t.slot_bytes != 4096) l3["slot_bytes"] = t.slot_bytes;
        json ct = json::object();
        ct["l2"] = json{{"slots", k.l2.slots}, {"banks", k.l2.banks}};
        if (k.l2.rows_per_slot != 64) ct["l2"]["rows_per_slot"] = k.l2.rows_per_slot;
        if (k.l2.row_bytes != 64) ct["l2"]["row_bytes"] = k.l2.row_bytes;
        // The bank map only when the deck states one: a deck without it writes as before.
        if (k.l2.sram)
            ct["l2"]["sram"] = json{{"macro", k.l2.sram->macro}, {"group", k.l2.sram->group},
                                    {"slot_groups", k.l2.sram->slot_groups}};
        ct["streamers"] = json{{"count", k.streamers.count}, {"bytes_per_cycle", k.streamers.bytes_per_cycle}};
        ct["l1"] = json{{"vectors", k.l1.vectors}};
        ct["fabric"] = json{{"pe_rows", k.fabric.pe_rows}, {"pe_cols", k.fabric.pe_cols}, {"dataflow", k.fabric.dataflow},
                            {"element_bytes", k.fabric.element_bytes}};
        // The MAC only when it is not the default: a default deck's bytes, and its digest, stay as they were.
        if (k.fabric.mac != "int8") ct["fabric"]["mac"] = k.fabric.mac;
        // The maps only when the deck states them (#915): a deck without the field writes as before.
        if (!k.fabric.schedules.empty()) {
            json ss = json::array();
            for (const auto& m : k.fabric.schedules)
                ss.push_back(json{{"tau", {m.tau[0], m.tau[1], m.tau[2]}}, {"u", {m.u[0], m.u[1], m.u[2]}}});
            ct["fabric"]["schedules"] = ss;
        }
        if (k.combiner) ct["combiner"] = unit_json(*k.combiner);
        o["cluster"] = json{{"l3_tile", l3}, {"compute_tile", ct}};
    }
    if (d.mesh_noc)
        o["noc"] = json{{"link_bytes_per_cycle", d.mesh_noc->link_bytes_per_cycle},
                        {"link_queue_blocks", d.mesh_noc->link_queue_blocks}, {"credit_queue", d.mesh_noc->credit_queue}};
    json mem = memory_json(d);
    json dma = json{{"engines_per_controller", d.dma.engines / d.memory.controllers.value_or(1)},
                    {"bytes_per_cycle", d.dma.bytes_per_cycle}};
    if (d.dma.burst_bytes) dma["burst_bytes"] = *d.dma.burst_bytes;
    if (d.dma.window) dma["window"] = *d.dma.window;
    mem["dma"] = dma;
    if (d.periphery) {
        const auto& p = *d.periphery;
        json pj = json{{"topology", p.topology}, {"queue_blocks", p.queue_blocks}};
        if (!p.mc_after_port.empty()) pj["mc_after_port"] = p.mc_after_port;
        mem["periphery"] = pj;
    }
    o["memory"] = mem;
    if (d.cpu.harts) o["cpu"] = json{{"harts", *d.cpu.harts}};
    json an = json::object();
    an["bytes_per_cycle"] = d.analytical.bytes_per_cycle;
    an["pj_per_mac"] = d.analytical.pj_per_mac;
    an["pj_per_byte"] = d.analytical.pj_per_byte;
    o["analytical"] = an;
    return o;
}


json write_device(const DeviceSpecification& d) {
    if (d.topology == "dmm_mesh") return write_mesh_device(d);
    json o = json::object();
    o["name"] = d.name;
    o["topology"] = d.topology;
    o["compute_tiles"] = d.compute_tiles;
    o["macs_per_cycle"] = d.macs_per_cycle;
    o["element_bytes"] = d.element_bytes;

    json dma = json::object();
    dma["engines"] = d.dma.engines;
    dma["bytes_per_cycle"] = d.dma.bytes_per_cycle;
    // OMITTED when absent, which is the whole mechanism behind "declared": writing a
    // default here would turn every round trip into a declaration.
    if (d.dma.burst_bytes) dma["burst_bytes"] = *d.dma.burst_bytes;
    if (d.dma.window) dma["window"] = *d.dma.window;
    o["dma"] = dma;

    json l3 = json::object();
    if (d.l3.tiles) l3["tiles"] = *d.l3.tiles;
    if (d.l3.banks) l3["banks"] = *d.l3.banks;
    l3["capacity_tiles"] = d.l3.capacity_tiles;
    o["l3"] = l3;

    if (d.l2.banks_per_tile) o["l2"] = json{{"banks_per_tile", *d.l2.banks_per_tile}};
    if (d.l1.vectors) o["l1"] = json{{"vectors", *d.l1.vectors}};

    json movers = json::object();
    movers["block_movers"] = d.movers.block_movers;
    movers["bm_bytes_per_cycle"] = d.movers.bm_bytes_per_cycle;
    movers["streamers"] = d.movers.streamers;
    movers["str_bytes_per_cycle"] = d.movers.str_bytes_per_cycle;
    movers["noc_links"] = d.movers.noc_links;
    movers["noc_bytes_per_cycle"] = d.movers.noc_bytes_per_cycle;
    const auto unit_json = [](const DeviceSpecification::Movers::VectorUnit& u) {
        return json{{"lanes", u.lanes}, {"rate", u.rate}, {"ops", u.ops}};
    };
    if (d.movers.bm_vector) movers["vector"] = json{{"bm", unit_json(*d.movers.bm_vector)}};
    o["movers"] = movers;
    if (d.combiner) o["combiner"] = unit_json(*d.combiner);

    // The physical shape, each object written only when something in it is declared -- so a
    // spec that never mentions one keeps its canonical bytes, and every existing
    // deployment_digest with it.
    if (d.fabric.pe_rows || d.fabric.pe_cols || d.fabric.dataflow) {
        json f = json::object();
        if (d.fabric.pe_rows) f["pe_rows"] = *d.fabric.pe_rows;
        if (d.fabric.pe_cols) f["pe_cols"] = *d.fabric.pe_cols;
        if (d.fabric.dataflow) f["dataflow"] = *d.fabric.dataflow;
        o["fabric"] = f;
    }
    if (d.systolic) {
        const auto& y = *d.systolic;
        o["systolic"] = json{{"dataflow", y.dataflow},
                             {"input_bits", y.input_bits},
                             {"weight_bits", y.weight_bits},
                             {"acc_bits", y.acc_bits},
                             {"grid_rows", y.grid_rows},
                             {"grid_cols", y.grid_cols},
                             {"tile_rows", y.tile_rows},
                             {"tile_cols", y.tile_cols},
                             {"l2_slots", y.l2_slots},
                             {"acc_slots", y.acc_slots},
                             {"sp_banks", y.sp_banks},
                             {"sp_rows_per_bank", y.sp_rows_per_bank},
                             {"acc_banks", y.acc_banks},
                             {"acc_rows_per_bank", y.acc_rows_per_bank},
                             {"spad_read_delay", y.spad_read_delay},
                             {"acc_latency", y.acc_latency},
                             {"sp_macro", y.sp_macro},
                             {"acc_macro", y.acc_macro}};
    }
    if (d.array.rows || d.array.cols) {
        json a = json::object();
        if (d.array.rows) a["rows"] = *d.array.rows;
        if (d.array.cols) a["cols"] = *d.array.cols;
        o["array"] = a;
    }
    if (d.memory.controllers || d.memory.controller_ghz || d.memory.write_batch || d.memory.read_idle_clocks || d.memory.dram)
        o["memory"] = memory_json(d);
    if (d.cpu.harts) o["cpu"] = json{{"harts", *d.cpu.harts}};
    // Written in full when declared, so a round trip states the defaults it relied on.
    if (d.noc) {
        const auto& n = *d.noc;
        o["noc"] = json{{"hub_buffer_blocks", n.hub_buffer_blocks},
                        {"port", json{{"input_queue_blocks", n.port.input_queue_blocks},
                                      {"output_queue_blocks", n.port.output_queue_blocks},
                                      {"arbitration", n.port.arbitration}}}};
    }

    json an = json::object();
    an["bytes_per_cycle"] = d.analytical.bytes_per_cycle;
    an["pj_per_mac"] = d.analytical.pj_per_mac;
    an["pj_per_byte"] = d.analytical.pj_per_byte;
    o["analytical"] = an;
    return o;
}

} // namespace

std::string to_json(const DeploymentSpec& spec) {
    json root = json::object();
    json devices = json::array();
    for (const DeviceSpecification& d : spec.devices) devices.push_back(write_device(d));
    root["devices"] = devices;
    // THE CANONICAL BYTES DEPEND ON INSERTION ORDER, because `json` is ordered_json (see
    // above). Reordering an assignment in write_device() therefore changes every
    // deployment_digest -- it is a format change, not a cosmetic one, and the checked-in
    // fixture in tests/program/deploy is what makes that visible instead of silent.
    //
    // An earlier version of this comment claimed the opposite, left over from the sorted
    // default. Two spaces and a trailing newline make a spec file reviewable in a diff,
    // which is the same reason the tile-op trace format is text.
    return root.dump(2) + "\n";
}

DeploymentSpec from_json(const std::string& text) {
    json root;
    try {
        root = json::parse(text);
    } catch (const nlohmann::json::parse_error& e) {
        throw SpecError(std::string("deployment: not valid JSON: ") + e.what());
    }
    if (!root.is_object())
        throw SpecError("deployment: the top level must be a JSON object");

    DeploymentSpec spec;
    spec.devices.clear();
    if (root.contains("devices")) {
        if (root.size() != 1)
            throw SpecError("deployment: with a \"devices\" array, no other top-level key "
                            "is understood; device fields belong inside it");
        const json& arr = root.at("devices");
        if (!arr.is_array()) throw SpecError("deployment: \"devices\" must be an array");
        if (arr.empty()) throw SpecError("deployment: \"devices\" is empty");
        for (std::size_t i = 0; i < arr.size(); ++i)
            spec.devices.push_back(
                read_device(arr[i], "devices[" + std::to_string(i) + "]"));
    } else {
        // The ADR's own spelling: a flat object is one device (see the header).
        spec.devices.push_back(read_device(root, "device"));
    }

    const std::string bad = spec.validate();
    if (!bad.empty()) throw SpecError("deployment: " + bad);
    return spec;
}

DeploymentSpec read_spec_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw SpecError("deployment: cannot read '" + path + "'");
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!in && !in.eof())
        throw SpecError("deployment: failed while reading '" + path + "'");
    try {
        return from_json(ss.str());
    } catch (const SpecError& e) {
        // The path belongs in the message: a spec error with no file name is unhelpful
        // the moment a sweep reads more than one spec.
        throw SpecError(std::string(e.what()) + " (in '" + path + "')");
    }
}

std::string deployment_digest(const DeploymentSpec& spec) {
    return digest_of(to_json(spec));
}

} // namespace sw::kpu::program::platform
