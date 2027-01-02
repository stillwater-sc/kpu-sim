# tests/cycle/CMakeLists.txt
# The cycle core (docs/plans/cycle-based-kpu-prototype.md, epic #532)

# Step 0a (#533): time, links, the scheduler, and the test structure
add_executable(test_cycle_core test_cycle_core.cpp)
target_link_libraries(test_cycle_core PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_core PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_core)
set_target_properties(test_cycle_core PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_core COMMAND test_cycle_core)
set_tests_properties(test_cycle_core PROPERTIES LABELS "cycle;core;v0.10")

# Step 0b (#534): operational-analysis counters on every component and link
add_executable(test_cycle_counters test_cycle_counters.cpp)
target_link_libraries(test_cycle_counters PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_counters PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_counters)
set_target_properties(test_cycle_counters PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_counters COMMAND test_cycle_counters)
set_tests_properties(test_cycle_counters PROPERTIES LABELS "cycle;counters;v0.10")

# Step 0b (#534): the simulator's own throughput. The full table: build/tests/cycle/bench_cycle_core.
# CTest runs the quick sizes as a smoke test, so the benchmark keeps building and running.
add_executable(bench_cycle_core bench_cycle_core.cpp)
target_include_directories(bench_cycle_core PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(bench_cycle_core)
set_target_properties(bench_cycle_core PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME bench_cycle_core_quick COMMAND bench_cycle_core --quick)
set_tests_properties(bench_cycle_core_quick PROPERTIES LABELS "cycle;benchmark;v0.10")

# Step 0c (#535): the deadlock detector, invariant violations, the state dump, the trace
add_executable(test_cycle_debug test_cycle_debug.cpp)
target_link_libraries(test_cycle_debug PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_debug PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_debug)
set_target_properties(test_cycle_debug PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_debug COMMAND test_cycle_debug)
set_tests_properties(test_cycle_debug PROPERTIES LABELS "cycle;debug;v0.10")

# Step 0d (#536): clock-domain crossings, and each domain's clock track in the trace
add_executable(test_cycle_crossing test_cycle_crossing.cpp)
target_link_libraries(test_cycle_crossing PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_crossing PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_crossing)
set_target_properties(test_cycle_crossing PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_crossing COMMAND test_cycle_crossing)
set_tests_properties(test_cycle_crossing PROPERTIES LABELS "cycle;crossing;v0.10")

# Step 1a (#537): the LPDDR5 controller as a cycle-core component, against the bare controller
add_executable(test_cycle_lpddr5 test_cycle_lpddr5.cpp)
target_link_libraries(test_cycle_lpddr5 PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_trace)
target_include_directories(test_cycle_lpddr5 PRIVATE ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/patterns/memory/lpddr5/common)
kpu_set_target_options(test_cycle_lpddr5)
set_target_properties(test_cycle_lpddr5 PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_lpddr5 COMMAND test_cycle_lpddr5)
set_tests_properties(test_cycle_lpddr5 PROPERTIES LABELS "cycle;lpddr5;memory;v0.10")

# Step 1b (#538): the L3 tile and the DMA engine on a direct link, with DRAM behind them.
add_executable(test_cycle_l3_dma test_cycle_l3_dma.cpp)
target_link_libraries(test_cycle_l3_dma PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_trace)
target_include_directories(test_cycle_l3_dma PRIVATE ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/patterns/memory/lpddr5/common)
kpu_set_target_options(test_cycle_l3_dma)
set_target_properties(test_cycle_l3_dma PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_l3_dma COMMAND test_cycle_l3_dma)
set_tests_properties(test_cycle_l3_dma PROPERTIES LABELS "cycle;l3;dma;memory;v0.10")

# Step 2a (#542): the L2 and the BlockMover, L3 -> L2 -> L3 by rows (L3 a stand-in until the join).
add_executable(test_cycle_l2_bm test_cycle_l2_bm.cpp)
target_link_libraries(test_cycle_l2_bm PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_l2_bm PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_l2_bm)
set_target_properties(test_cycle_l2_bm PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_l2_bm COMMAND test_cycle_l2_bm)
set_tests_properties(test_cycle_l2_bm PROPERTIES LABELS "cycle;l2;blockmover;compute;v0.10")

# #618 step 2b: the L2's BlockMover ports and their concurrency manager.
add_executable(test_cycle_l2_ports test_cycle_l2_ports.cpp)
target_link_libraries(test_cycle_l2_ports PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_l2_ports PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_l2_ports)
set_target_properties(test_cycle_l2_ports PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_l2_ports COMMAND test_cycle_l2_ports)
set_tests_properties(test_cycle_l2_ports PROPERTIES LABELS "cycle;l2;blockmover;compute;v0.10")

# #618 step 2c: one DMM node, its L3, receive ports, send movers, feed and drain BlockMovers, and L2.
add_executable(test_cycle_l3_node test_cycle_l3_node.cpp)
target_link_libraries(test_cycle_l3_node PRIVATE Catch2::Catch2WithMain kpu_program)
target_include_directories(test_cycle_l3_node PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_l3_node PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_l3_node)
set_target_properties(test_cycle_l3_node PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_l3_node COMMAND test_cycle_l3_node)
set_tests_properties(test_cycle_l3_node PROPERTIES LABELS "cycle;mesh;node;v0.10")

# The space-time map's derivation (#914; docs/plans/space-time-schedule.md, step 2)
add_executable(test_schedule_derivation test_schedule_derivation.cpp)
target_link_libraries(test_schedule_derivation PRIVATE Catch2::Catch2WithMain kpu_program)
target_include_directories(test_schedule_derivation PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_schedule_derivation)
set_target_properties(test_schedule_derivation PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_schedule_derivation COMMAND test_schedule_derivation)
set_tests_properties(test_schedule_derivation PROPERTIES LABELS "cycle;schedule;v0.11")

# #618 step 4: the DMM machine, built from a dmm_mesh deck: DRAM, DMA, periphery, nodes, mesh.
add_executable(test_cycle_dmm_machine test_cycle_dmm_machine.cpp)
target_link_libraries(test_cycle_dmm_machine PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program)
target_include_directories(test_cycle_dmm_machine PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_dmm_machine PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_dmm_machine)
set_target_properties(test_cycle_dmm_machine PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_dmm_machine COMMAND test_cycle_dmm_machine)
set_tests_properties(test_cycle_dmm_machine PROPERTIES LABELS "cycle;dmm;mesh;periphery;v0.10")

# #618 step 5a: programs bound to a mesh at L-CA, every tile checked against L-B.
add_executable(test_cycle_run_distributed test_cycle_run_distributed.cpp)
target_link_libraries(test_cycle_run_distributed PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program)
target_include_directories(test_cycle_run_distributed PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_run_distributed PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_run_distributed)
set_target_properties(test_cycle_run_distributed PROPERTIES FOLDER "Tests/Cycle")
# One binary, three ctest shards run in parallel, each well inside Windows CI's 300 s timeout, which the whole
# binary reached (Windows ~2.5x local): the [wide] cases (#941: lanes over N L2 rows, on the 64 x 64 decks), the
# [heavy] matmul sweeps (every init, order and staging; P1 from each init on three meshes), and the rest.
add_test(NAME test_cycle_run_distributed COMMAND test_cycle_run_distributed "~[wide]~[heavy]")
set_tests_properties(test_cycle_run_distributed PROPERTIES LABELS "cycle;dmm;run;v0.10")
add_test(NAME test_cycle_run_distributed_heavy COMMAND test_cycle_run_distributed "[heavy]")
set_tests_properties(test_cycle_run_distributed_heavy PROPERTIES LABELS "cycle;dmm;run;v0.10")
add_test(NAME test_cycle_run_distributed_wide COMMAND test_cycle_run_distributed "[wide]")
set_tests_properties(test_cycle_run_distributed_wide PROPERTIES LABELS "cycle;dmm;run;v0.10")

# The movement ladder (#937): one data movement a program, its observations stated in a sidecar, checked at every level.
add_executable(test_movement_ladder test_movement_ladder.cpp)
target_link_libraries(test_movement_ladder PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program
                      $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>)
target_include_directories(test_movement_ladder PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_movement_ladder)
set_target_properties(test_movement_ladder PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_movement_ladder COMMAND test_movement_ladder)
set_tests_properties(test_movement_ladder PROPERTIES LABELS "cycle;program;ladder;v0.11" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# Each sidecar's lt2_timed section is the rules' (tests/program/ladder/lt2_by_hand.py): an edited time fails here.
find_program(KPU_PYTHON3 NAMES python3 python)
if(KPU_PYTHON3)
    add_test(NAME ladder_lt2_by_hand COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/program/ladder/lt2_by_hand.py)
    set_tests_properties(ladder_lt2_by_hand PROPERTIES LABELS "program;ladder;v0.11")
endif()

# The mesh machine's L2 banks and hardware timing (one format, M5-2e): banks time, never change values; a violation fails.
add_executable(test_cycle_mesh_l2 test_cycle_mesh_l2.cpp)
target_link_libraries(test_cycle_mesh_l2 PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program)
target_include_directories(test_cycle_mesh_l2 PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_mesh_l2)
set_target_properties(test_cycle_mesh_l2 PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_mesh_l2 COMMAND test_cycle_mesh_l2)
set_tests_properties(test_cycle_mesh_l2 PROPERTIES LABELS "cycle;dmm;l2;v0.10" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# The debug views' blocks (docs/plans/debug-server-hierarchy-views.md, step 1): every component and
# link names a block, and the run's record checks clean.
add_executable(test_cycle_machine_structure test_cycle_machine_structure.cpp)
target_link_libraries(test_cycle_machine_structure PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program
                      $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>)
target_include_directories(test_cycle_machine_structure PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_machine_structure PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                           KPU_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}")
kpu_set_target_options(test_cycle_machine_structure)
set_target_properties(test_cycle_machine_structure PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_machine_structure COMMAND test_cycle_machine_structure)
set_tests_properties(test_cycle_machine_structure PROPERTIES LABELS "cycle;dmm;structure;v0.10"
                     FIXTURES_SETUP machine_structure)
find_program(KPU_PYTHON3 NAMES python3 python)
if(KPU_PYTHON3)
    add_test(NAME structure_check_machine_dmm2x2
        COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/structure_check.py
                ${CMAKE_CURRENT_BINARY_DIR}/dmm2x2_machine.structure.json)
    set_tests_properties(structure_check_machine_dmm2x2 PROPERTIES LABELS "cycle;dmm;structure;v0.10"
                         FIXTURES_REQUIRED machine_structure)
endif()

# A DMM run as a .dflow version 7 record (docs/plans/dflow-v7-level2.md, step 2), and its check.
# What opened each gate (#1023 step 3a; cause.hpp): every Streamer command's and BlockMover item's causes, checked
# against the item each names.
add_executable(test_cycle_causes test_cycle_causes.cpp)
target_link_libraries(test_cycle_causes PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program
                      $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>)
target_include_directories(test_cycle_causes PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_causes PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_causes)
set_target_properties(test_cycle_causes PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_causes COMMAND test_cycle_causes)
set_tests_properties(test_cycle_causes PROPERTIES LABELS "cycle;dmm;causes;v0.11")

add_executable(test_cycle_machine_dflow test_cycle_machine_dflow.cpp)
target_link_libraries(test_cycle_machine_dflow PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program
                      $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>)
target_include_directories(test_cycle_machine_dflow PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_machine_dflow PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                           KPU_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}")
kpu_set_target_options(test_cycle_machine_dflow)
set_target_properties(test_cycle_machine_dflow PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_machine_dflow COMMAND test_cycle_machine_dflow)
set_tests_properties(test_cycle_machine_dflow PROPERTIES LABELS "cycle;dmm;dflow7;v0.10" FIXTURES_SETUP machine_dflow)
find_program(KPU_PYTHON3 NAMES python3 python)
if(KPU_PYTHON3)
    add_test(NAME machine_dflow_check
        COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/machine_run_p4/dflow
                --structure ${CMAKE_CURRENT_BINARY_DIR}/machine_run_p4/structure.json)
    set_tests_properties(machine_dflow_check PROPERTIES LABELS "cycle;dmm;dflow7;v0.10" FIXTURES_REQUIRED machine_dflow)
    foreach(rec add gemm p4_l2fast)
        add_test(NAME machine_dflow_check_${rec}
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/machine_run_${rec}/dflow
                    --structure ${CMAKE_CURRENT_BINARY_DIR}/machine_run_${rec}/structure.json)
        set_tests_properties(machine_dflow_check_${rec} PROPERTIES LABELS "cycle;dmm;dflow7;v0.10" FIXTURES_REQUIRED machine_dflow)
    endforeach()
endif()

# The debug views' transactions at L-CA (docs/plans/debug-server-hierarchy-views.md, step 3b).
add_executable(test_cycle_machine_transactions test_cycle_machine_transactions.cpp)
target_link_libraries(test_cycle_machine_transactions PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program)
target_include_directories(test_cycle_machine_transactions PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_machine_transactions PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_machine_transactions)
set_target_properties(test_cycle_machine_transactions PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_machine_transactions COMMAND test_cycle_machine_transactions)
set_tests_properties(test_cycle_machine_transactions PROPERTIES LABELS "cycle;dmm;transactions;v0.10")

# The debug views' XUE series (docs/plans/debug-server-hierarchy-views.md, step 2).
add_executable(test_cycle_xue_series test_cycle_xue_series.cpp)
target_link_libraries(test_cycle_xue_series PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program
                      $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>)
target_include_directories(test_cycle_xue_series PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_xue_series PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_xue_series)
set_target_properties(test_cycle_xue_series PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_xue_series COMMAND test_cycle_xue_series)
set_tests_properties(test_cycle_xue_series PROPERTIES LABELS "cycle;dmm;xue;v0.10")

add_executable(test_cycle_streamer test_cycle_streamer.cpp)
target_link_libraries(test_cycle_streamer PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_streamer PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_streamer)
set_target_properties(test_cycle_streamer PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_streamer COMMAND test_cycle_streamer)
set_tests_properties(test_cycle_streamer PROPERTIES LABELS "cycle;streamer;l1;compute;v0.10")

# Step 1c (#539): the NoC hubs and ports on the core, built from a deployment's layout.
add_executable(test_cycle_noc test_cycle_noc.cpp)
target_link_libraries(test_cycle_noc PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_trace kpu_program)
target_include_directories(test_cycle_noc PRIVATE ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/patterns/memory/lpddr5/common)
target_compile_definitions(test_cycle_noc PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_noc)
set_target_properties(test_cycle_noc PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_noc COMMAND test_cycle_noc)
set_tests_properties(test_cycle_noc PROPERTIES LABELS "cycle;noc;dma;memory;v0.10")

# #618 step 1: the DMM mesh's one-hop link, its credit link, and the receive port into a named slot.
add_executable(test_cycle_mesh_link test_cycle_mesh_link.cpp)
target_link_libraries(test_cycle_mesh_link PRIVATE Catch2::Catch2WithMain)
target_include_directories(test_cycle_mesh_link PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_mesh_link)
set_target_properties(test_cycle_mesh_link PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_mesh_link COMMAND test_cycle_mesh_link)
set_tests_properties(test_cycle_mesh_link PROPERTIES LABELS "cycle;mesh;noc;v0.10")

# #618 step 3b: the periphery ring, its credit ring, and the clock crossing at the edge port.
add_executable(test_cycle_periphery test_cycle_periphery.cpp)
target_link_libraries(test_cycle_periphery PRIVATE Catch2::Catch2WithMain kpu_program)
target_include_directories(test_cycle_periphery PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_periphery PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_periphery)
set_target_properties(test_cycle_periphery PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_periphery COMMAND test_cycle_periphery)
set_tests_properties(test_cycle_periphery PROPERTIES LABELS "cycle;periphery;noc;v0.10")

# The PE-array dataflow record, aflow (#836; docs/plans/pe-array-dataflow-view.md §5, 1 to 3): the record is the
# array's and the Streamer's own state, the RTL's clocks measured from it, its window and cap, a machine run's.
add_executable(test_cycle_aflow_recorder test_cycle_aflow_recorder.cpp)
target_link_libraries(test_cycle_aflow_recorder PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program
                      $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>)
target_include_directories(test_cycle_aflow_recorder PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_aflow_recorder PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                           KPU_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}")
kpu_set_target_options(test_cycle_aflow_recorder)
set_target_properties(test_cycle_aflow_recorder PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_aflow_recorder COMMAND test_cycle_aflow_recorder)
set_tests_properties(test_cycle_aflow_recorder PROPERTIES LABELS "cycle;array;aflow;v0.11")

# The memory-flow recorder (docs/plans/cycle-mflow-and-debug-server.md step 1): a cycle-core run as
# a .mflow record. The test writes kpu_s1's and the T4's bundles; mflow_check.py checks them.
add_executable(test_cycle_mflow_recorder test_cycle_mflow_recorder.cpp)
target_link_libraries(test_cycle_mflow_recorder PRIVATE Catch2::Catch2WithMain kpu_simulator kpu_memory_components
                      kpu_trace kpu_program $<TARGET_NAME_IF_EXISTS:nlohmann_json::nlohmann_json>)
target_include_directories(test_cycle_mflow_recorder PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_mflow_recorder PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                           KPU_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}")
kpu_set_target_options(test_cycle_mflow_recorder)
set_target_properties(test_cycle_mflow_recorder PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_mflow_recorder COMMAND test_cycle_mflow_recorder)
set_tests_properties(test_cycle_mflow_recorder PROPERTIES LABELS "cycle;memory;mflow;v0.10" FIXTURES_SETUP cycle_mflow)
if(KPU_PYTHON3)
    foreach(run s1 2x2)
        add_test(NAME cycle_mflow_check_${run}
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/cycle_mflow_${run}.mflow)
        set_tests_properties(cycle_mflow_check_${run} PROPERTIES LABELS "cycle;memory;mflow;v0.10"
                             FIXTURES_REQUIRED cycle_mflow)
    endforeach()
    # The memory-side debugger reads a cycle-core bundle (its reader runs under Node when on PATH).
    add_test(NAME cycle_mflow_viewer_s1
        COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/memflow/test_viewer.py
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_mflow_s1.mflow --expect-waits)
    set_tests_properties(cycle_mflow_viewer_s1 PROPERTIES LABELS "cycle;memory;mflow;viewer;v0.10"
                         FIXTURES_REQUIRED cycle_mflow)
    # The DRAM views (plan step 9) draw the same bundle: their data layer runs under Node.
    add_test(NAME cycle_mflow_dram_views_s1
        COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/dram/test_views.py
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_mflow_s1.mflow)
    set_tests_properties(cycle_mflow_dram_views_s1 PROPERTIES LABELS "cycle;memory;mflow;viewer;v0.10"
                         FIXTURES_REQUIRED cycle_mflow)
endif()

# Step 0c (#535): the test structure's trace and counters files, validated against each other.
# Open build/tests/cycle/cycle_trace_demo.json in https://ui.perfetto.dev
add_executable(cycle_trace_demo cycle_trace_demo.cpp)
target_include_directories(cycle_trace_demo PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(cycle_trace_demo)
set_target_properties(cycle_trace_demo PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME cycle_trace_demo
    COMMAND cycle_trace_demo ${CMAKE_CURRENT_BINARY_DIR}/cycle_trace_demo.json
                             ${CMAKE_CURRENT_BINARY_DIR}/cycle_trace_demo.counters.json)
set_tests_properties(cycle_trace_demo PROPERTIES LABELS "cycle;trace;v0.10" FIXTURES_SETUP cycle_trace)
find_program(KPU_PYTHON3 NAMES python3 python)
if(KPU_PYTHON3)
    add_test(NAME cycle_trace_check
        COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_trace.py
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_trace_demo.json
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_trace_demo.counters.json)
    set_tests_properties(cycle_trace_check PROPERTIES LABELS "cycle;trace;v0.10" FIXTURES_REQUIRED cycle_trace)
    # The checker rejects what it should: corrupted copies of the demo's files.
    add_test(NAME cycle_trace_check_selftest
        COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_trace.py
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_trace_demo.json
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_trace_demo.counters.json)
    set_tests_properties(cycle_trace_check_selftest PROPERTIES LABELS "cycle;trace;v0.10" FIXTURES_REQUIRED cycle_trace)
endif()

# Step 1a (#537): one LPDDR5 channel on the core. The channel checks its controller's timing as it
# runs; the core trace and counters answer to check_trace.py.
add_executable(cycle_dram_demo cycle_dram_demo.cpp)
target_link_libraries(cycle_dram_demo PRIVATE kpu_memory_components kpu_trace)
target_include_directories(cycle_dram_demo PRIVATE ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/patterns/memory/lpddr5/common)
kpu_set_target_options(cycle_dram_demo)
set_target_properties(cycle_dram_demo PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME cycle_dram_demo
    COMMAND cycle_dram_demo ${CMAKE_CURRENT_BINARY_DIR}/cycle_dram_demo.json
                            ${CMAKE_CURRENT_BINARY_DIR}/cycle_dram_demo.counters.json)
set_tests_properties(cycle_dram_demo PROPERTIES LABELS "cycle;lpddr5;trace;v0.10" FIXTURES_SETUP cycle_dram)
if(KPU_PYTHON3)
    add_test(NAME cycle_dram_trace_check
        COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_trace.py
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_dram_demo.json
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_dram_demo.counters.json)
    set_tests_properties(cycle_dram_trace_check PROPERTIES LABELS "cycle;lpddr5;trace;v0.10" FIXTURES_REQUIRED cycle_dram)
endif()

# Step 1b (#538): rung 2 through the L3 tile and the DMA engine. The channel checks its controller's
# timing as it runs; the core trace and counters answer to check_trace.py.
add_executable(cycle_l3_dma_demo cycle_l3_dma_demo.cpp)
target_link_libraries(cycle_l3_dma_demo PRIVATE kpu_memory_components kpu_trace)
target_include_directories(cycle_l3_dma_demo PRIVATE ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/patterns/memory/lpddr5/common)
kpu_set_target_options(cycle_l3_dma_demo)
set_target_properties(cycle_l3_dma_demo PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME cycle_l3_dma_demo
    COMMAND cycle_l3_dma_demo ${CMAKE_CURRENT_BINARY_DIR}/cycle_l3_dma_demo.json
                              ${CMAKE_CURRENT_BINARY_DIR}/cycle_l3_dma_demo.counters.json)
set_tests_properties(cycle_l3_dma_demo PROPERTIES LABELS "cycle;l3;dma;trace;v0.10" FIXTURES_SETUP cycle_l3_dma)
if(KPU_PYTHON3)
    add_test(NAME cycle_l3_dma_trace_check
        COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_trace.py
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_l3_dma_demo.json
                ${CMAKE_CURRENT_BINARY_DIR}/cycle_l3_dma_demo.counters.json)
    set_tests_properties(cycle_l3_dma_trace_check PROPERTIES LABELS "cycle;l3;dma;trace;v0.10"
                         FIXTURES_REQUIRED cycle_l3_dma)
endif()

# Step 2c (#544): the PE array, the wavefront measured.
add_executable(test_cycle_pe_array test_cycle_pe_array.cpp)
target_link_libraries(test_cycle_pe_array PRIVATE Catch2::Catch2WithMain kpu_program)
target_include_directories(test_cycle_pe_array PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_pe_array PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_pe_array)
set_target_properties(test_cycle_pe_array PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_pe_array COMMAND test_cycle_pe_array)
set_tests_properties(test_cycle_pe_array PROPERTIES LABELS "cycle;array;compute;v0.10")

# Step 2d (#545): the north result FIFOs and the Combiner, L3 to L3.
add_executable(test_cycle_combiner test_cycle_combiner.cpp)
target_link_libraries(test_cycle_combiner PRIVATE Catch2::Catch2WithMain kpu_program)
target_include_directories(test_cycle_combiner PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_combiner)
set_target_properties(test_cycle_combiner PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_combiner COMMAND test_cycle_combiner)
set_tests_properties(test_cycle_combiner PROPERTIES LABELS "cycle;combiner;compute;v0.10")

# LU at L-CA, step 5b: the panel unit (getrf, trtri_l, trtri_u) on the L2's ports, against L-B's kernels.
add_executable(test_cycle_panel_unit test_cycle_panel_unit.cpp)
target_link_libraries(test_cycle_panel_unit PRIVATE Catch2::Catch2WithMain kpu_program)
target_include_directories(test_cycle_panel_unit PRIVATE ${CMAKE_SOURCE_DIR}/include)
kpu_set_target_options(test_cycle_panel_unit)
set_target_properties(test_cycle_panel_unit PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_panel_unit COMMAND test_cycle_panel_unit)
set_tests_properties(test_cycle_panel_unit PROPERTIES LABELS "cycle;panel;compute;lu;v0.10")

# Step 3a/3b of the join (#548): the L3 tile with the BlockMover on its other side, DRAM -> L3 -> L2
# -> L3 -> DRAM, the L3 slots' credits three ways.
add_executable(test_cycle_l3_blockmover test_cycle_l3_blockmover.cpp)
target_link_libraries(test_cycle_l3_blockmover PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_trace)
target_include_directories(test_cycle_l3_blockmover PRIVATE ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/patterns/memory/lpddr5/common)
kpu_set_target_options(test_cycle_l3_blockmover)
set_target_properties(test_cycle_l3_blockmover PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_l3_blockmover COMMAND test_cycle_l3_blockmover)
set_tests_properties(test_cycle_l3_blockmover PROPERTIES LABELS "cycle;l3;blockmover;memory;compute;v0.10")


# The L2's bank placement measured (#891 step 4; docs/plans/result-path.md §3.4).
add_executable(test_cycle_l2_bank_placement test_cycle_l2_bank_placement.cpp)
target_link_libraries(test_cycle_l2_bank_placement PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program)
target_include_directories(test_cycle_l2_bank_placement PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_l2_bank_placement PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_l2_bank_placement)
set_target_properties(test_cycle_l2_bank_placement PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_l2_bank_placement COMMAND test_cycle_l2_bank_placement)
set_tests_properties(test_cycle_l2_bank_placement PROPERTIES LABELS "cycle;dmm;l2;v0.10")

# The L2's bank groups: Design B's deck, map, refusal and rungs (docs/plans/l2-bank-architecture.md).
add_executable(test_cycle_l2_bank_groups test_cycle_l2_bank_groups.cpp)
target_link_libraries(test_cycle_l2_bank_groups PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program)
target_include_directories(test_cycle_l2_bank_groups PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_l2_bank_groups PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_l2_bank_groups)
set_target_properties(test_cycle_l2_bank_groups PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_l2_bank_groups COMMAND test_cycle_l2_bank_groups)
set_tests_properties(test_cycle_l2_bank_groups PROPERTIES LABELS "cycle;dmm;l2;v0.10")

# The result drain on kpu_dmm_1x1, measured past the pre-run refusal (#1025).
add_executable(test_cycle_result_drain test_cycle_result_drain.cpp)
target_link_libraries(test_cycle_result_drain PRIVATE Catch2::Catch2WithMain kpu_memory_components kpu_program)
target_include_directories(test_cycle_result_drain PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_cycle_result_drain PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(test_cycle_result_drain)
set_target_properties(test_cycle_result_drain PROPERTIES FOLDER "Tests/Cycle")
add_test(NAME test_cycle_result_drain COMMAND test_cycle_result_drain)
set_tests_properties(test_cycle_result_drain PROPERTIES LABELS "cycle;dmm;run;v0.11")
