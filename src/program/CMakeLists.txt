# ============================================================================
# src/program/CMakeLists.txt
# Compiled units of the L0 program layer.
#
# The program layer is otherwise header-only and standard-library only. This
# library exists so the JSON edge of a DeploymentSpec can use nlohmann WITHOUT
# handing that dependency to every consumer of a TileProgram — the declaration
# lives in include/sw/kpu/program/platform/deployment_json.hpp and nothing else
# sees <nlohmann/json.hpp>.
#
# Linked PUBLIC into kpu_simulator so every test and tool that already links
# StillwaterKPU::Simulator picks it up with no change to its link list.
# ============================================================================

# The KPU loadable container (#305) and the host orchestration built on it (KpuDevice, the orchestrator, MMIO) wait
# for v0.13.0, on csp 2 (#773, #774; the one-format migration's M4, decided 2026-12-06). Its schema,
# schemas/kpu_loadable.fbs, stays as the format's record.

add_library(kpu_program
    deployment_json.cpp
    floorplan.cpp
    dram_address_map.cpp
    dram_bridge.cpp
    tile_flow_record.cpp
    tile_flow_lod.cpp
    memory_flow_record.cpp
    bundle_format.cpp
    domain_flow_record.cpp
    xue_record.cpp
    dflow_mesh.cpp
    numeric.cpp                     # number systems and the typed MAC, on Universal (#394)
)
add_library(StillwaterKPU::Program ALIAS kpu_program)

target_include_directories(kpu_program
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
# Universal is header-only and only numeric.cpp includes it (include/sw/kpu/program/numeric.hpp)
target_include_directories(kpu_program SYSTEM PRIVATE ${UNIVERSAL_INCLUDE_DIR})

target_link_libraries(kpu_program
    PUBLIC
        # dram_bridge.cpp hosts the cycle-accurate LPDDR5 controller (DRAM plan step 2)
        kpu_memory_components
    PRIVATE
        $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>
)

kpu_set_target_options(kpu_program)

set_target_properties(kpu_program PROPERTIES
    OUTPUT_NAME stillwater_kpu_program
    FOLDER "src/Core"
    POSITION_INDEPENDENT_CODE ON
)

install(TARGETS kpu_program
    LIBRARY DESTINATION lib COMPONENT Runtime
    ARCHIVE DESTINATION lib COMPONENT Development
)
