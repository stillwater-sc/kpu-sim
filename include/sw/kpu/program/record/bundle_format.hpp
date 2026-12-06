#pragma once
// ============================================================================
// include/sw/kpu/program/record/bundle_format.hpp
// What a directory holds as a record bundle (a .dflow, .tflow, .mflow or .xue bundle): its manifest's own top-level
// "format", read by parsing the manifest, never a "format" nested inside it (the local review of the one-format
// migration's M3d-2b-2). A run writes into, and removes, only its own bundles (cycle/system/machine_run.hpp).
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <string>

namespace sw::kpu::program::record {

// "absent" (nothing there, or a dangling link), "empty" (an empty directory), the format its manifest names at its top
// level ("kpu-mflow", "kpu-dflow", ...), or "other": a file, a directory without a manifest, a manifest that does not
// parse, or one whose top-level format is not a kpu-sim record's. Links are followed, as a run's writes follow them.
std::string bundle_format(const std::string& dir);

}  // namespace sw::kpu::program::record
