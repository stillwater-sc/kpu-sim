# ============================================================================
# tests/program/CMakeLists.txt
# tile-op layer (tile/stream program) tests
#
# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
# ============================================================================

# TileProgram (the tile-op layer: the tile sequence) + functional reference
kpu_add_component_test(test_tile_program "program"
    test_tile_program.cpp
)

set_tests_properties(test_tile_program PROPERTIES
    LABELS "program;tile_program;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}     # reads tests/program/csp/*.csp
)

# Functional checks on tile contents: the format interpretation layer and the proximity bound
kpu_add_component_test(test_tile_check "program"
    test_tile_check.cpp
)

set_tests_properties(test_tile_check PROPERTIES
    LABELS "program;tile_program;v0.9"
)

# The domain-flow record: the oracle's L-B run, one step per action (docs/plans/domain-flow-debugger.md step 2)
kpu_add_component_test(test_domain_flow_record "program"
    test_domain_flow_record.cpp
)

target_compile_definitions(test_domain_flow_record PRIVATE KPU_V6="${CMAKE_BINARY_DIR}/tests/v6_fixtures")
set_tests_properties(test_domain_flow_record PROPERTIES
    LABELS "program;record;domainflow;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    FIXTURES_REQUIRED v6_records
)

# The shared tile-flow record's version 7 for programs bound to a mesh (docs/plans/dflow-v7-level2.md): the
# record round-trips, and its fixture passes dflow_check.py and fails it when broken.
kpu_add_component_test(test_dflow_mesh "program"
    test_dflow_mesh.cpp
)
target_compile_definitions(test_dflow_mesh PRIVATE KPU_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
                           KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_dflow_mesh PROPERTIES
    LABELS "program;record;dflow7;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    FIXTURES_SETUP dflow7_sample
)
find_program(KPU_PYTHON3 NAMES python3 python)
if(KPU_PYTHON3)
    add_test(NAME dflow_mesh_check
        COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/dflow_v7_sample)
    set_tests_properties(dflow_mesh_check PROPERTIES LABELS "program;record;dflow7;v0.10" FIXTURES_REQUIRED dflow7_sample)
    add_test(NAME dflow_mesh_selftest
        COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_mesh_check.py ${CMAKE_CURRENT_BINARY_DIR}/dflow_v7_sample
                ${CMAKE_CURRENT_BINARY_DIR}/dflow_v7_lb_gather)
    # L-B's records of mesh programs, with tile values (domain-flow-level2-and-machine-runs.md step 3): E7.
    foreach(_lb add gemm gather cut)
        add_test(NAME dflow_mesh_check_lb_${_lb}
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/dflow_v7_lb_${_lb})
        set_tests_properties(dflow_mesh_check_lb_${_lb} PROPERTIES LABELS "program;record;dflow7;v0.10" FIXTURES_REQUIRED dflow7_sample)
    endforeach()
    set_tests_properties(dflow_mesh_selftest PROPERTIES LABELS "program;record;dflow7;v0.10" FIXTURES_REQUIRED dflow7_sample)
endif()

# The KPU RTL generator's machine as a deployment (#396): kpu_soc_2x2.json, one tile of the
# generator's kpu_2x2_systolic, read and run; and the converter keeps it in step with the vendored
# generator config.
kpu_add_component_test(test_kpu_soc_deployment "program"
    test_kpu_soc_deployment.cpp
)

set_tests_properties(test_kpu_soc_deployment PROPERTIES
    LABELS "program;deploy;kpu_soc;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

find_program(KPU_PYTHON3 NAMES python3 python)
if(KPU_PYTHON3)
    execute_process(COMMAND ${KPU_PYTHON3} -c "import yaml" RESULT_VARIABLE _kpu_no_yaml OUTPUT_QUIET ERROR_QUIET)
    if(_kpu_no_yaml EQUAL 0)
        add_test(NAME kpuarch_to_deployment_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/deploy/test_kpuarch_to_deployment.py
                    ${CMAKE_SOURCE_DIR}/tests/program/deploy/generator/kpu_2x2_systolic.full.yaml
                    ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_soc_2x2.json
                    ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_soc_2x2.notes.txt)
        set_tests_properties(kpuarch_to_deployment_selftest PROPERTIES LABELS "program;deploy;kpu_soc")
        # Every deployment the converter writes, kpu-sim reads (KPU_FLOORPLAN: kpu-floorplan lays it out). It is a
        # tool: without the tools the check skips, and the converter's own checks still run.
        if(KPU_BUILD_TOOLS)
            set_tests_properties(kpuarch_to_deployment_selftest PROPERTIES ENVIRONMENT "KPU_FLOORPLAN=$<TARGET_FILE:floorplan>")
        endif()
    else()
        message(STATUS "kpuarch_to_deployment_selftest: skipped (python3 has no PyYAML)")
    endif()
endif()

# L2 staging: `stage ... in l2 { }` at L-B, in the trace and at every level
# (docs/plans/l2-reuse-and-fabric-pipeline-view.md step 3)
kpu_add_component_test(test_csp_distributed "program"
    test_csp_distributed.cpp
)

set_tests_properties(test_csp_distributed PROPERTIES
    LABELS "program;csp;distributed"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The Streamer's and the Combiner's own actions and the L1 stations, in the language and the checker
# (#962; docs/plans/streamer-combiner-instructions.md, step 2)
kpu_add_component_test(test_csp_l1_stations "program"
    test_csp_l1_stations.cpp
)

set_tests_properties(test_csp_l1_stations PROPERTIES
    LABELS "program;csp;distributed"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The L1 stations at L-T1: their legs, credits and tile-flow record (#962; docs/plans/streamer-combiner-instructions.md,
# step 4a)
kpu_add_component_test(test_csp_l1_timed "program"
    test_csp_l1_timed.cpp
)

set_tests_properties(test_csp_l1_timed PROPERTIES
    LABELS "program;csp;distributed;lt1"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The L1 stations' values at L-B, the backdoor's read, and the tile-op trace of a collect
# (#962; docs/plans/streamer-combiner-instructions.md, step 3)
kpu_add_component_test(test_csp_l1_values "program"
    test_csp_l1_values.cpp
)

set_tests_properties(test_csp_l1_values PROPERTIES
    LABELS "program;csp;distributed;behavioral"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_distributed_behavioral "program"
    test_csp_distributed_behavioral.cpp
)

set_tests_properties(test_csp_distributed_behavioral PROPERTIES
    LABELS "program;csp;distributed;behavioral"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_distributed_check "program"
    test_csp_distributed_check.cpp
)

set_tests_properties(test_csp_distributed_check PROPERTIES
    LABELS "program;csp;distributed;check"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_gemm "program"
    test_csp_gen_distributed_gemm.cpp
)

set_tests_properties(test_csp_gen_distributed_gemm PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The number systems and element kernels, and the deployment's vector units (one format, M5-2c)
kpu_add_component_test(test_numeric_kernels "program"
    test_numeric_kernels.cpp
)

set_tests_properties(test_numeric_kernels PROPERTIES
    LABELS "program;numeric;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The checked-in csp 2 programs, translated once from the flat files and LU (one format, M5-3a)
kpu_add_component_test(test_csp2_files "program"
    test_csp2_files.cpp
)

set_tests_properties(test_csp2_files PROPERTIES
    LABELS "program;csp;csp2;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# csp 2's preload: an input tile in L3 at time 0, at every level (#1057, docs/plans/csp-preload.md)
kpu_add_component_test(test_csp_preload "program"
    test_csp_preload.cpp
)

set_tests_properties(test_csp_preload PROPERTIES
    LABELS "program;csp;csp2;v0.11"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# L-T1 on csp 2: the fabric's chain pipeline, L2 double buffering, the L2 slot credits (one format, M5-2d)
kpu_add_component_test(test_csp2_pipeline "program"
    test_csp2_pipeline.cpp
)

set_tests_properties(test_csp2_pipeline PROPERTIES
    LABELS "program;csp;distributed;lt1;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# A csp 2 epilogue in the tile-op trace: REQUANT, REQUANT_CHANNELS, BIAS_ADD, ACTIVATION, BLOCK_CONVERT (M5-2c)
kpu_add_component_test(test_csp2_epilogue_trace "program"
    test_csp2_epilogue_trace.cpp
)

set_tests_properties(test_csp2_epilogue_trace PROPERTIES
    LABELS "program;csp;distributed;tileops;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The native gemm generator's sub-blocks: a node's block in sub-blocks that fit L2, in order, A staged (M5-2b)
kpu_add_component_test(test_csp_gen_distributed_subblocks "program"
    test_csp_gen_distributed_subblocks.cpp
)

set_tests_properties(test_csp_gen_distributed_subblocks PROPERTIES
    LABELS "program;csp;distributed;gen;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The native gemm generator's K tile: A tile x tile_k, B tile_k x tile, each call reducing tile_k in the PEs (#887)
kpu_add_component_test(test_csp_gen_distributed_tile_k "program"
    test_csp_gen_distributed_tile_k.cpp
)

set_tests_properties(test_csp_gen_distributed_tile_k PROPERTIES
    LABELS "program;csp;distributed;gen;v0.11"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The native gemm generator's epilogue: bias, requantization, activation, block format (one format, M5-2a)
kpu_add_component_test(test_csp_gen_distributed_epilogue "program"
    test_csp_gen_distributed_epilogue.cpp
)

set_tests_properties(test_csp_gen_distributed_epilogue PROPERTIES
    LABELS "program;csp;distributed;gen;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_broadcast "program"
    test_csp_gen_distributed_broadcast.cpp
)

set_tests_properties(test_csp_gen_distributed_broadcast PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_elementwise "program"
    test_csp_gen_distributed_elementwise.cpp
)

set_tests_properties(test_csp_gen_distributed_elementwise PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_reduction "program"
    test_csp_gen_distributed_reduction.cpp
)

set_tests_properties(test_csp_gen_distributed_reduction PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_window "program"
    test_csp_gen_distributed_window.cpp
)

set_tests_properties(test_csp_gen_distributed_window PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_distributed_coverage "program"
    test_csp_distributed_coverage.cpp
)

set_tests_properties(test_csp_distributed_coverage PROPERTIES
    LABELS "program;csp;distributed"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_gather "program"
    test_csp_gen_distributed_gather.cpp
)

set_tests_properties(test_csp_gen_distributed_gather PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_append "program"
    test_csp_gen_distributed_append.cpp
)

set_tests_properties(test_csp_gen_distributed_append PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_chained_gemm "program"
    test_csp_gen_distributed_chained_gemm.cpp
)

set_tests_properties(test_csp_gen_distributed_chained_gemm PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_csp_gen_distributed_transpose "program"
    test_csp_gen_distributed_transpose.cpp
)

set_tests_properties(test_csp_gen_distributed_transpose PROPERTIES
    LABELS "program;csp;distributed;gen"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The CSP corpus through the platform, and the canonical text (kpu-run-csp-programs step 4a)
kpu_add_component_test(test_csp_corpus "program"
    test_csp_corpus.cpp
)

set_tests_properties(test_csp_corpus PROPERTIES
    LABELS "program;csp;corpus;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The tile-op trace as a file (#265)
kpu_add_component_test(test_tileops_serialization "program"
    test_tileops_serialization.cpp
)

set_tests_properties(test_tileops_serialization PROPERTIES
    LABELS "program;serialize;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The tile-op trace golden corpus: checked-in files that CI loads and executes (#265)
kpu_add_component_test(test_tileops_corpus "program"
    test_tileops_corpus.cpp
)

# Paths are relative to the project root, following tests/compiler's convention.
set_tests_properties(test_tileops_corpus PROPERTIES
    LABELS "program;serialize;corpus;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The tile-flow record and its .tflow bundle (#286 step 2)
kpu_add_component_test(test_tile_flow_record "program"
    test_tile_flow_record.cpp
)

target_compile_definitions(test_tile_flow_record PRIVATE KPU_V6="${CMAKE_BINARY_DIR}/tests/v6_fixtures")
set_tests_properties(test_tile_flow_record PROPERTIES
    LABELS "program;record;tileflow;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    FIXTURES_REQUIRED v6_records
)

# The NoC's hubs and port controllers in the deployment (docs/plans/noc-port-arbitration.md step 2)
kpu_add_component_test(test_noc_spec "program"
    test_noc_spec.cpp
)

set_tests_properties(test_noc_spec PROPERTIES
    LABELS "program;platform;noc;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The DRAM geometry and its address map (docs/plans/dram-bank-model.md step 1)
kpu_add_component_test(test_dram_address_map "program"
    test_dram_address_map.cpp
)

set_tests_properties(test_dram_address_map PROPERTIES
    LABELS "program;platform;dram;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The level-of-detail pyramid over a tile-flow record (#286 step 3)
kpu_add_component_test(test_tile_flow_lod "program"
    test_tile_flow_lod.cpp
)

set_tests_properties(test_tile_flow_lod PROPERTIES
    LABELS "program;record;tileflow;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

kpu_add_component_test(test_floorplan "program"
    test_floorplan.cpp
)

kpu_add_component_test(test_mesh_layout "program"
    test_mesh_layout.cpp
)

set_tests_properties(test_mesh_layout PROPERTIES
    LABELS "program;platform;floorplan;mesh"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

set_tests_properties(test_floorplan PROPERTIES
    LABELS "program;platform;floorplan;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# A deployment is data: one machine description, JSON at its edge (#282)
kpu_add_component_test(test_deployment_spec "program"
    test_deployment_spec.cpp
)

# Paths are relative to the project root, following test_tileops_corpus.
set_tests_properties(test_deployment_spec PROPERTIES
    LABELS "program;platform;deploy;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# The global naming map: every declared resource, addressable (#282 increment 3)
kpu_add_component_test(test_resource_map "program"
    test_resource_map.cpp
)

set_tests_properties(test_resource_map PROPERTIES
    LABELS "program;platform;names;v0.9"
)

# The platform owns the deployment and the state (#282 increment 2)
kpu_add_component_test(test_virtual_platform "program"
    test_virtual_platform.cpp
)

set_tests_properties(test_virtual_platform PROPERTIES
    LABELS "program;platform;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}     # reads tests/program/deploy and csp/distributed (M4-2)
)

# The driver seam: one function maps a level to an interpreter (#285)
kpu_add_component_test(test_driver_run_at "program"
    test_driver_run_at.cpp
)

set_tests_properties(test_driver_run_at PROPERTIES
    LABELS "program;driver;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# tile-op dependency model (tile + pivot-slot hazards, diagnosis)
kpu_add_component_test(test_tile_dependencies "program"
    test_tile_dependencies.cpp
)

set_tests_properties(test_tile_dependencies PROPERTIES
    LABELS "program;deps;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# LU at L-CA, step 5a: getrf's fused update and the triangles' inverses, the panel unit's algorithms
kpu_add_component_test(test_lu_panel_kernels "program"
    test_lu_panel_kernels.cpp
)

set_tests_properties(test_lu_panel_kernels PROPERTIES
    LABELS "program;lu;v0.10"
)

# The tile-op trace of a csp 2 program (M3a): L-B's run, replayed by TileProgramReference to its values
kpu_add_component_test(test_csp2_tileops_trace "program"
    test_csp2_tileops_trace.cpp
)

set_tests_properties(test_csp2_tileops_trace PROPERTIES
    LABELS "program;csp;tileops;migration;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}     # reads tests/program/deploy/*.json and the hand-written programs
)

# L-T1 on csp 2 (M3b): every tile move costs what today's L-T1 charges, leg for leg
kpu_add_component_test(test_csp2_lt1 "program"
    test_csp2_lt1.cpp
)

set_tests_properties(test_csp2_lt1 PROPERTIES
    LABELS "program;csp;lt1;migration;v0.10"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}     # reads tests/program/deploy/*.json and the hand-written programs
)

# L-T2 on csp 2 (#283, docs/plans/lt2-resource-transactional.md): the resources and each leg's transactions
kpu_add_component_test(test_csp2_lt2 "program"
    test_csp2_lt2.cpp
)

set_tests_properties(test_csp2_lt2 PROPERTIES
    LABELS "program;csp;lt2;v0.11"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}     # reads tests/program/deploy/*.json and the hand-written programs
)

# TileProgram characterization (tile-DAG concurrency + modeled metrics)
kpu_add_component_test(test_tile_characterize "program"
    test_tile_characterize.cpp
)

set_tests_properties(test_tile_characterize PROPERTIES
    LABELS "program;characterize;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# stream signatures, the stream-signature layer (spatial/temporal, over the tile-op layer)
kpu_add_component_test(test_stream_signature "program"
    test_stream_signature.cpp
)

set_tests_properties(test_stream_signature PROPERTIES
    LABELS "program;stream;v0.9"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}     # reads tests/program/csp/*.csp
)

