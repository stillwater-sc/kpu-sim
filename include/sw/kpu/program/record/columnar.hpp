// ============================================================================
// include/sw/kpu/program/record/columnar.hpp
// The bundle container both records share: a manifest names tables, and each table is one file
// of little-endian columns, each padded to 8 bytes, so a viewer can view a column as a typed
// array without copying. The .tflow record (tile_flow_record.hpp) and the .mflow record
// (memory_flow_record.hpp) are written and read through these.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/record/tile_flow_record.hpp>   // RecordError, Cycle

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace sw::kpu::program::record::columnar {

using json = nlohmann::ordered_json;

static_assert(sizeof(double) == 8, "f64 columns");

// Times are stored as f64, which holds every integer up to 2^53 exactly; past it a time column
// would round silently, so writers refuse.
inline constexpr Cycle kMaxExactCycle = (Cycle{1} << 53);

inline bool little_endian() {
    const std::uint16_t x = 1;
    unsigned char b = 0;
    std::memcpy(&b, &x, 1);
    return b == 1;
}

// A columnar table under construction.
struct Table {
    std::string name, file;
    std::size_t rows = 0;
    struct Col { std::string name, dtype; std::string bytes; };
    std::vector<Col> cols;

    template <class T> void put(const std::string& col, const std::string& dtype, const std::vector<T>& v) {
        Col c{col, dtype, {}};
        c.bytes.resize(v.size() * sizeof(T));
        if (!v.empty()) std::memcpy(c.bytes.data(), v.data(), c.bytes.size());   // host is LE: checked by writers
        cols.push_back(std::move(c));
    }
};

// Write `t` to dir/t.file; its manifest entry.
inline json write_table(const Table& t, const std::string& dir) {
    std::string blob;
    json cols = json::array();
    for (const Table::Col& c : t.cols) {
        while (blob.size() % 8) blob.push_back('\0');
        cols.push_back(json{{"name", c.name}, {"dtype", c.dtype}, {"offset", blob.size()}});
        blob += c.bytes;
    }
    std::ofstream out(dir + "/" + t.file, std::ios::binary);
    out << blob;
    if (!out) throw RecordError("record: cannot write " + dir + "/" + t.file);
    return json{{"file", t.file}, {"rows", t.rows}, {"columns", cols}};
}

inline std::vector<double> times(const std::vector<Cycle>& v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]);
    return out;
}

inline std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw RecordError("record: cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Column `name` of a table, checked: its dtype, and that `count` values fit inside the file.
template <class T>
std::vector<T> read_col(const json& table, const std::string& blob, const std::string& name,
                        const char* dtype, std::size_t count) {
    for (const json& c : table.at("columns")) {
        if (c.at("name").get<std::string>() != name) continue;
        if (c.at("dtype").get<std::string>() != dtype)
            throw RecordError("record: column " + name + " is " + c.at("dtype").get<std::string>() +
                              ", expected " + dtype);
        const std::size_t off = c.at("offset").get<std::size_t>();
        // Checked without arithmetic that can overflow: a hostile offset or row count must
        // fail here, not wrap around and pass.
        if (off > blob.size() || count > (blob.size() - off) / sizeof(T))
            throw RecordError("record: column " + name + " runs past the end of its file");
        std::vector<T> v(count);
        if (count) std::memcpy(v.data(), blob.data() + off, count * sizeof(T));
        return v;
    }
    throw RecordError("record: no column " + name);
}

// An unsigned column at the narrowest width that holds every value: u8, u16, u32 or u64 (#715). Each
// table's column takes its own width, so a column of small counts costs a byte a row.
inline void put_uint(Table& t, const std::string& col, const std::vector<std::uint64_t>& v) {
    const std::uint64_t most = v.empty() ? 0 : *std::max_element(v.begin(), v.end());
    const auto as = [&](auto zero, const char* dtype) {
        std::vector<decltype(zero)> w(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) w[i] = static_cast<decltype(zero)>(v[i]);
        t.put(col, dtype, w);
    };
    if (most <= 0xFFu) as(std::uint8_t{}, "u8");
    else if (most <= 0xFFFFu) as(std::uint16_t{}, "u16");
    else if (most <= 0xFFFFFFFFu) as(std::uint32_t{}, "u32");
    else t.put(col, "u64", v);
}

// An unsigned column of any width (u8, u16, u32, u64), widened to 64 bits: put_uint's reader.
inline std::vector<std::uint64_t> read_uint(const json& table, const std::string& blob, const std::string& name,
                                            std::size_t count) {
    for (const json& c : table.at("columns")) {
        if (c.at("name").get<std::string>() != name) continue;
        const std::string dtype = c.at("dtype").get<std::string>();
        const auto widen = [&](auto zero) {
            const auto narrow = read_col<decltype(zero)>(table, blob, name, dtype.c_str(), count);
            return std::vector<std::uint64_t>(narrow.begin(), narrow.end());
        };
        if (dtype == "u8") return widen(std::uint8_t{});
        if (dtype == "u16") return widen(std::uint16_t{});
        if (dtype == "u32") return widen(std::uint32_t{});
        if (dtype == "u64") return read_col<std::uint64_t>(table, blob, name, "u64", count);
        throw RecordError("record: column " + name + " is " + dtype + ", not an unsigned integer");
    }
    throw RecordError("record: no column " + name);
}

// A column a later writer added (an optional, additive column): `fill` for every row when the
// record predates it, read_col otherwise.
template <typename T>
std::vector<T> read_col_or(const json& table, const std::string& blob, const std::string& name,
                           const char* dtype, std::size_t count, T fill) {
    for (const json& c : table.at("columns"))
        if (c.at("name").get<std::string>() == name) return read_col<T>(table, blob, name, dtype, count);
    return std::vector<T>(count, fill);
}

} // namespace sw::kpu::program::record::columnar
