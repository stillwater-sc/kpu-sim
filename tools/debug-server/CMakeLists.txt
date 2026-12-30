# ============================================================================
# tools/debug-server/CMakeLists.txt
# The read-only debug server (docs/plans/cycle-mflow-and-debug-server.md step 7): Python, standard
# library only; nothing to build. Its tests start it on a free loopback port.
# ============================================================================
find_program(KPU_PYTHON3 NAMES python3 python)
if(KPU_PYTHON3)
    add_test(NAME kpu_debug_server
        COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_kpu_debug_server.py)
    set_tests_properties(kpu_debug_server PROPERTIES LABELS "tools;debug-server")
    # The workbench (#927): its model and live.js's embedded check, under Node (skipped without Node on PATH).
    add_test(NAME kpu_debug_workbench
        COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_workbench.py)
    set_tests_properties(kpu_debug_workbench PROPERTIES LABELS "tools;debug-server;viewer")
    # The windowed API (docs/plans/debug-server-hierarchy-views.md step 4): on a hand-built machine run,
    # and on the recorded P4 run that tests/cycle/test_cycle_machine_dflow.cpp writes.
    add_test(NAME kpu_debug_server_machine
        COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_machine_windows.py)
    set_tests_properties(kpu_debug_server_machine PROPERTIES LABELS "tools;debug-server")
    if(TARGET test_cycle_machine_dflow)
        add_test(NAME kpu_debug_server_machine_p4
            COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_machine_windows.py
                    ${CMAKE_BINARY_DIR}/tests/cycle/machine_run_p4)
        set_tests_properties(kpu_debug_server_machine_p4 PROPERTIES LABELS "tools;debug-server;dmm"
                             FIXTURES_REQUIRED machine_dflow)
    endif()
    # The Machine view (step 5): its logic under Node (skipped without Node on PATH), and over the
    # server's windows of the recorded P4 run.
    # The floorplan renderer the floorplan viewer and the Machine view's map share, under Node.
    add_test(NAME kpu_floorplan_js
        COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/common/test_floorplan_js.py)
    set_tests_properties(kpu_floorplan_js PROPERTIES LABELS "tools;debug-server;viewer")
    # The domain-flow debugger on mesh programs (docs/plans/domain-flow-level2-and-machine-runs.md step 2):
    # mesh.js under Node, and on the recorded P4 machine run (its page, served, with Playwright).
    set(KPU_DFLOW_L2 ${CMAKE_SOURCE_DIR}/tools/visualization/domainflow/test_mesh.py)
    add_test(NAME kpu_domainflow_mesh COMMAND ${KPU_PYTHON3} ${KPU_DFLOW_L2})
    set_tests_properties(kpu_domainflow_mesh PROPERTIES LABELS "tools;debug-server;viewer")
    if(TARGET test_cycle_machine_dflow)
        # With a version-6 record too (the checked-in reference run, tests/fixtures/v6): a flat-machine program's
        # record after a mesh one.
        # The v6 records unpacked here, for this directory's own ctest runs (CodeRabbit on #814).
        add_test(NAME v6_fixtures_extract_debug_server
            COMMAND ${CMAKE_COMMAND} -DARCHIVE=${CMAKE_SOURCE_DIR}/tests/fixtures/v6/records.tar.gz
                    -DDEST=${CMAKE_CURRENT_BINARY_DIR}/v6_fixtures -P ${CMAKE_SOURCE_DIR}/tests/fixtures/v6/extract_v6.cmake)
        set_tests_properties(v6_fixtures_extract_debug_server PROPERTIES FIXTURES_SETUP v6_records_debug_server
                             LABELS "tools;debug-server")
        add_test(NAME kpu_domainflow_mesh_p4
            COMMAND ${KPU_PYTHON3} ${KPU_DFLOW_L2} ${CMAKE_BINARY_DIR}/tests/cycle/machine_run_p4
                    ${CMAKE_CURRENT_BINARY_DIR}/v6_fixtures/csp_reference.dflow)
        set_tests_properties(kpu_domainflow_mesh_p4 PROPERTIES LABELS "tools;debug-server;viewer;dmm"
                             FIXTURES_REQUIRED "machine_dflow;v6_records_debug_server")
        # And on the GEMM run, whose chains accumulate (`acc`): a merge into a live result, not a read.
        add_test(NAME kpu_domainflow_mesh_gemm
            COMMAND ${KPU_PYTHON3} ${KPU_DFLOW_L2} ${CMAKE_BINARY_DIR}/tests/cycle/machine_run_gemm)
        set_tests_properties(kpu_domainflow_mesh_gemm PROPERTIES LABELS "tools;debug-server;viewer;dmm"
                             FIXTURES_REQUIRED machine_dflow)
    endif()
    # The Station view (docs/plans/station-view-and-dependency-flows.md step 6): stations.js under Node; on recorded
    # runs in tools/kpu-run's CMakeLists, beside the runs it reads.
    add_test(NAME kpu_station_view COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/stations/test_viewer.py)
    set_tests_properties(kpu_station_view PROPERTIES LABELS "tools;debug-server;viewer;v0.11")
    set(KPU_MACHINE_VIEW ${CMAKE_SOURCE_DIR}/tools/visualization/machine/test_viewer.py)
    add_test(NAME kpu_machine_view COMMAND ${KPU_PYTHON3} ${KPU_MACHINE_VIEW})
    set_tests_properties(kpu_machine_view PROPERTIES LABELS "tools;debug-server;viewer")
    if(TARGET test_cycle_machine_dflow)
        add_test(NAME kpu_machine_view_p4
            COMMAND ${KPU_PYTHON3} ${KPU_MACHINE_VIEW} ${CMAKE_BINARY_DIR}/tests/cycle/machine_run_p4
                    ${CMAKE_BINARY_DIR}/tests/cycle/machine_run_p4_l2fast)
        set_tests_properties(kpu_machine_view_p4 PROPERTIES LABELS "tools;debug-server;viewer;dmm"
                             FIXTURES_REQUIRED machine_dflow)
    endif()
endif()
