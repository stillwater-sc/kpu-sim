// ============================================================================
// src/program/bundle_format.cpp
// What a directory holds as a record bundle (record/bundle_format.hpp).
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#include <sw/kpu/program/record/bundle_format.hpp>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>

namespace sw::kpu::program::record {

std::string bundle_format(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::file_status st = fs::status(dir, ec);   // through a link, as the run's writes go
    if (ec || !fs::exists(st)) return "absent";
    if (!fs::is_directory(st)) return "other";
    if (fs::is_empty(dir, ec)) return "empty";
    std::ifstream in(dir + "/manifest.json");
    if (!in) return "other";
    const nlohmann::json m = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
    if (!m.is_object()) return "other";
    const auto f = m.find("format");
    if (f == m.end() || !f->is_string()) return "other";
    const std::string s = f->get<std::string>();
    return s.rfind("kpu-", 0) == 0 ? s : "other";
}

}  // namespace sw::kpu::program::record
