# ============================================================================
# tools/kpu-run/CMakeLists.txt
# kpu-run — execute a Domain Flow Program and compare the simulation models.
# ============================================================================

kpu_add_tool(run
    FOLDER "Driver"
    DESCRIPTION "Execute a Domain Flow Program at one or more levels and compare them"
    SOURCES
        kpu_run.cpp
    LIBS
        kpu_memory_components
        kpu_trace
)

# NOTE: the guard is KPU_BUILD_TESTS, not BUILD_TESTING. BUILD_TESTING is empty in this
# project (it never includes CTest), so a `if(BUILD_TESTING)` block silently registers
# nothing — which is how examples/characterize's smoke test went unregistered.
# The checked-in version-6 records, unpacked (v6_fixtures_extract, at the end of this file).
set(KPU_V6 ${CMAKE_BINARY_DIR}/v6_fixtures)

if(KPU_BUILD_TESTS)
    # kpu-run is the simulator: it runs a program and does not write one
    # (kpu-run-csp-programs step 5). The derivation flags are refused by name, with where their
    # job went, and a run needs a program. The comparison between levels is the CSP tests'
    # below, on programs kpu-csp-gen writes.
    foreach(_flag algo size tile act)
        add_test(NAME kpu_run_refuses_${_flag}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--${_flag}$<SEMICOLON>x
                -DEXPECT_CODE=2
                -DMUST_MATCH=--${_flag}.left.kpu-run.*kpu-csp-gen.*kpu-run.--program
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
        )
        set_tests_properties(kpu_run_refuses_${_flag} PROPERTIES LABELS "program;driver")
    endforeach()
    add_test(NAME kpu_run_needs_a_program
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--level$<SEMICOLON>behavioral
            -DEXPECT_CODE=2
            -DMUST_MATCH=--program.is.required
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_needs_a_program PROPERTIES LABELS "program;driver")

    # --memory-subsystem (#541): a program's L3 traffic on the cycle core's memory subsystem.
    # kpu_s1 on a direct link: the core trace and counters answer to check_trace.py, the
    # .mflow record to mflow_check.py; the T4 over its NoC.
    add_test(NAME csp_gen_memory_s1
        COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 64 --tile 16 --dtype int8
                --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json
                -o ${CMAKE_CURRENT_BINARY_DIR}/memory_s1.csp)
    set_tests_properties(csp_gen_memory_s1 PROPERTIES LABELS "program;driver;cycle;memory"
                         FIXTURES_SETUP memory_s1_program)
    # Exit 0 AND the summary's line: a run that prints the laws holding but fails its data exits 1.
    add_test(NAME kpu_run_memory_subsystem_s1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--memory-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.json$<SEMICOLON>--memory-counters$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.counters.json$<SEMICOLON>--memory-mflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.mflow
            -DEXPECT_CODE=0
            -DMUST_MATCH=on.a.direct.link.*bit.for.bit.*laws:.hold.on.every.row
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_memory_subsystem_s1 PROPERTIES LABELS "program;driver;cycle;memory"
                         FIXTURES_REQUIRED memory_s1_program FIXTURES_SETUP memory_s1_run)
    add_test(NAME csp_gen_memory_t4
        COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 128 --tile 32 --dtype int8
                --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_t4.json
                -o ${CMAKE_CURRENT_BINARY_DIR}/memory_t4.csp)
    set_tests_properties(csp_gen_memory_t4 PROPERTIES LABELS "program;driver;cycle;memory"
                         FIXTURES_SETUP memory_t4_program)
    add_test(NAME kpu_run_memory_subsystem_t4
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_t4.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--memory-mflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_t4.mflow
            -DEXPECT_CODE=0
            -DMUST_MATCH=over.the.NoC.*bit.for.bit.*laws:.hold.on.every.row
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_memory_subsystem_t4 PROPERTIES LABELS "program;driver;cycle;memory;noc"
                         FIXTURES_REQUIRED memory_t4_program FIXTURES_SETUP memory_t4_run)
    # --run-dir (docs/plans/cycle-mflow-and-debug-server.md step 3): kpu_s1's run, every artifact
    # under its fixed name and run.json; checked below by check_run_dir.py, mflow_check.py and
    # check_trace.py.
    add_test(NAME kpu_run_memory_run_dir_s1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/memory_s1
            -DEXPECT_CODE=0
            -DMUST_MATCH=on.a.direct.link.*bit.for.bit.*laws:.hold.on.every.row
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_memory_run_dir_s1 PROPERTIES LABELS "program;driver;cycle;memory;mflow"
                         FIXTURES_REQUIRED memory_s1_program FIXTURES_SETUP memory_s1_run_dir)
    add_test(NAME kpu_run_run_dir_takes_no_other_path
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/refused$<SEMICOLON>--memory-mflow$<SEMICOLON>x.mflow
            -DEXPECT_CODE=2
            -DMUST_MATCH=--run-dir.names.every.artifact.itself..drop.--memory-mflow
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_run_dir_takes_no_other_path PROPERTIES LABELS "program;driver;cycle;memory")
    # A bundle is rewritten whole: a destination holding anything else is refused before the run,
    # and left as it was (#575: `--memory-mflow .` would have emptied the working directory).
    set(_guard ${CMAKE_CURRENT_BINARY_DIR}/runs/not_a_bundle)
    add_test(NAME kpu_run_mflow_guard_setup
        COMMAND ${CMAKE_COMMAND} -E make_directory ${_guard})
    add_test(NAME kpu_run_mflow_guard_setup_file
        COMMAND ${CMAKE_COMMAND} -E touch ${_guard}/keep.txt)
    set_tests_properties(kpu_run_mflow_guard_setup_file PROPERTIES DEPENDS kpu_run_mflow_guard_setup)
    set_tests_properties(kpu_run_mflow_guard_setup kpu_run_mflow_guard_setup_file PROPERTIES
                         LABELS "program;driver;cycle;memory" FIXTURES_SETUP mflow_guard)
    add_test(NAME kpu_run_mflow_refuses_a_directory_that_is_not_a_bundle
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--memory-mflow$<SEMICOLON>${_guard}
            -DEXPECT_CODE=2
            -DMUST_MATCH=holds.files.that.are.not.an..mflow.bundle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_mflow_refuses_a_directory_that_is_not_a_bundle PROPERTIES
                         LABELS "program;driver;cycle;memory" FIXTURES_REQUIRED mflow_guard FIXTURES_SETUP mflow_guarded)
    add_test(NAME kpu_run_mflow_guard_left_the_directory
        COMMAND ${CMAKE_COMMAND} -DFILE=${_guard}/keep.txt -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_file.cmake)
    set_tests_properties(kpu_run_mflow_guard_left_the_directory PROPERTIES LABELS "program;driver;cycle;memory"
                         FIXTURES_REQUIRED mflow_guarded)
    # An artifact inside the bundle would be deleted when the bundle is rewritten: refused, however
    # the path is spelled (#575).
    add_test(NAME kpu_run_mflow_refuses_an_artifact_inside_the_bundle
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--memory-mflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/inner.mflow$<SEMICOLON>--memory-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/./inner.mflow/sub/../trace.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--memory-trace.*is.inside.the.--memory-mflow.bundle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_mflow_refuses_an_artifact_inside_the_bundle PROPERTIES LABELS "program;driver;cycle;memory")
    # The same, with the bundle named with a trailing separator and the artifact naming the bundle
    # itself: refused, not walked past the end of a path.
    add_test(NAME kpu_run_mflow_refuses_the_bundle_itself_with_a_trailing_separator
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--memory-mflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/trailing.mflow/$<SEMICOLON>--memory-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/trailing.mflow
            -DEXPECT_CODE=2
            -DMUST_MATCH=--memory-trace.*is.inside.the.--memory-mflow.bundle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_mflow_refuses_the_bundle_itself_with_a_trailing_separator PROPERTIES
                         LABELS "program;driver;cycle;memory")
    # A sibling whose name only begins like the bundle's is outside it: the run goes ahead.
    add_test(NAME kpu_run_mflow_accepts_a_sibling_of_the_bundle
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--memory-mflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/sib.mflow$<SEMICOLON>--memory-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/sib.mflowX.json
            -DEXPECT_CODE=0
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_mflow_accepts_a_sibling_of_the_bundle PROPERTIES LABELS "program;driver;cycle;memory"
                         FIXTURES_REQUIRED memory_s1_program)
    # A run directory whose summary cannot be written does not claim success: exit 2, status error.
    set(_blocked ${CMAKE_CURRENT_BINARY_DIR}/runs/summary_blocked)
    add_test(NAME kpu_run_summary_blocked_setup
        COMMAND ${CMAKE_COMMAND} -E make_directory ${_blocked}/summary.txt)
    set_tests_properties(kpu_run_summary_blocked_setup PROPERTIES LABELS "program;driver;cycle;memory"
                         FIXTURES_SETUP summary_blocked)
    add_test(NAME kpu_run_run_dir_fails_when_its_summary_cannot_be_written
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--run-dir$<SEMICOLON>${_blocked}
            -DEXPECT_CODE=2
            -DMUST_MATCH=cannot.write.*summary.txt
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_run_dir_fails_when_its_summary_cannot_be_written PROPERTIES
                         LABELS "program;driver;cycle;memory" FIXTURES_REQUIRED "memory_s1_program;summary_blocked"
                         FIXTURES_SETUP summary_blocked_run)
    if(UNIX AND EXISTS /dev/full)
        # A manifest write that fails only when the stream flushes (the device is full) publishes
        # nothing: the run is refused, and no run.json appears.
        set(_full ${CMAKE_CURRENT_BINARY_DIR}/runs/manifest_full)
        add_test(NAME kpu_run_manifest_full_setup
            COMMAND ${CMAKE_COMMAND} -E make_directory ${_full})
        add_test(NAME kpu_run_manifest_full_setup_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink /dev/full ${_full}/run.json.tmp)
        set_tests_properties(kpu_run_manifest_full_setup_link PROPERTIES DEPENDS kpu_run_manifest_full_setup)
        set_tests_properties(kpu_run_manifest_full_setup kpu_run_manifest_full_setup_link PROPERTIES
                             LABELS "program;driver;cycle;memory" FIXTURES_SETUP manifest_full)
        add_test(NAME kpu_run_run_dir_refuses_when_its_manifest_cannot_be_written
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/memory_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--memory-subsystem$<SEMICOLON>--run-dir$<SEMICOLON>${_full}
                -DEXPECT_CODE=2
                -DMUST_MATCH=cannot.write.*run.json.tmp
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_run_dir_refuses_when_its_manifest_cannot_be_written PROPERTIES
                             LABELS "program;driver;cycle;memory" FIXTURES_REQUIRED "memory_s1_program;manifest_full"
                             FIXTURES_SETUP manifest_full_run)
        add_test(NAME kpu_run_manifest_full_published_nothing
            COMMAND ${CMAKE_COMMAND} -DFILE=${_full}/run.json -DABSENT=1 -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_file.cmake)
        set_tests_properties(kpu_run_manifest_full_published_nothing PROPERTIES LABELS "program;driver;cycle;memory"
                             FIXTURES_REQUIRED manifest_full_run)
    endif()
    foreach(_flag memory-mflow)
        add_test(NAME kpu_run_${_flag}_needs_the_run
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--${_flag}$<SEMICOLON>x
                -DEXPECT_CODE=2
                -DMUST_MATCH=--${_flag}.records.a.--memory-subsystem.run
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_${_flag}_needs_the_run PROPERTIES LABELS "program;driver;cycle;memory")
    endforeach()
    add_test(NAME kpu_run_memory_subsystem_needs_a_deployment
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--memory-subsystem
            -DEXPECT_CODE=2
            -DMUST_MATCH=--memory-subsystem.needs.--deploy
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_memory_subsystem_needs_a_deployment PROPERTIES LABELS "program;driver;cycle;memory")
    add_test(NAME kpu_run_memory_trace_needs_the_run
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--memory-trace$<SEMICOLON>x.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--memory-trace.records.a.--memory-subsystem.run
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_memory_trace_needs_the_run PROPERTIES LABELS "program;driver;cycle;memory")
    find_program(KPU_RUN_PYTHON3 NAMES python3 python)
    if(KPU_RUN_PYTHON3)
        add_test(NAME kpu_run_memory_trace_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/cycle/check_trace.py
                    ${CMAKE_CURRENT_BINARY_DIR}/memory_s1.json ${CMAKE_CURRENT_BINARY_DIR}/memory_s1.counters.json)
        set_tests_properties(kpu_run_memory_trace_check PROPERTIES LABELS "program;driver;cycle;memory"
                             FIXTURES_REQUIRED memory_s1_run)
        # The DRAM side's record of the same run (it replaced the LPDDR5 Chrome trace).
        add_test(NAME kpu_run_memory_mflow_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/memory_s1.mflow)
        set_tests_properties(kpu_run_memory_mflow_check PROPERTIES LABELS "program;driver;cycle;memory"
                             FIXTURES_REQUIRED memory_s1_run)
        # The run directory, and the two bundles: what run.json says is there, and each record
        # passes mflow_check.py (direct link and NoC).
        set(_run_dir ${CMAKE_CURRENT_BINARY_DIR}/runs/memory_s1)
        add_test(NAME kpu_run_run_dir_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${_run_dir} --status ok)
        add_test(NAME kpu_run_run_dir_mflow_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py ${_run_dir}/mem.mflow)
        add_test(NAME kpu_run_run_dir_trace_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/cycle/check_trace.py
                    ${_run_dir}/trace.json ${_run_dir}/counters.json)
        add_test(NAME kpu_run_summary_blocked_says_error
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${_blocked} --status error)
        set_tests_properties(kpu_run_summary_blocked_says_error PROPERTIES LABELS "program;driver;cycle;memory"
                             FIXTURES_REQUIRED summary_blocked_run)
        # mflow_check.py's M7 (waits) and M8 (the record against the run's own counts), on the run
        # directory's cycle-core bundle.
        add_test(NAME kpu_run_mflow_check_run_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_mflow_check_run.py ${_run_dir})
        set_tests_properties(kpu_run_mflow_check_run_selftest PROPERTIES LABELS "program;driver;cycle;memory;mflow"
                             FIXTURES_REQUIRED memory_s1_run_dir)
        add_test(NAME kpu_run_run_dir_check_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_run_dir.py ${_run_dir}
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/compute_s1)
        set_tests_properties(kpu_run_run_dir_check kpu_run_run_dir_mflow_check kpu_run_run_dir_trace_check
                             kpu_run_run_dir_check_selftest
                             PROPERTIES LABELS "program;driver;cycle;memory;mflow" FIXTURES_REQUIRED memory_s1_run_dir)
        # The self-test checks a compute run's directory too (#547).
        set_tests_properties(kpu_run_run_dir_check_selftest PROPERTIES
                             FIXTURES_REQUIRED "memory_s1_run_dir;compute_s1_run_dir")
        # Without the compute directory, and with a unittest option, its compute tests skip (#597's
        # review: `-v` once counted as the directory).
        add_test(NAME kpu_run_run_dir_check_selftest_memory_only
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_run_dir.py ${_run_dir} -v)
        set_tests_properties(kpu_run_run_dir_check_selftest_memory_only PROPERTIES
                             LABELS "program;driver;cycle;memory;mflow" FIXTURES_REQUIRED memory_s1_run_dir)
        add_test(NAME kpu_run_memory_mflow_check_t4
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/memory_t4.mflow)
        set_tests_properties(kpu_run_memory_mflow_check_t4 PROPERTIES LABELS "program;driver;cycle;memory;mflow;noc"
                             FIXTURES_REQUIRED memory_t4_run)
    endif()

    # --compute-subsystem (#547): a program's compute traffic on the cycle core's compute subsystem.
    # An int8 64^3 on kpu_s1's 128 x 64 array, its L3 large enough that each slot holds one
    # residency (the L3 starts with A and B in place). The trace and counters answer to
    # check_trace.py; the run directory to check_run_dir.py.
    add_test(NAME csp_gen_compute_s1
        COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 64 --tile 16 --dtype int8 --l3 96
                --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json
                -o ${CMAKE_CURRENT_BINARY_DIR}/compute_s1.csp)
    set_tests_properties(csp_gen_compute_s1 PROPERTIES LABELS "program;driver;cycle;compute"
                         FIXTURES_SETUP compute_s1_program)
    add_test(NAME kpu_run_compute_subsystem_s1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/compute_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--compute-subsystem$<SEMICOLON>--compute-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/compute_s1.json$<SEMICOLON>--compute-counters$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/compute_s1.counters.json$<SEMICOLON>--compute-heatmap$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/compute_s1.heatmap.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=a.128.x.64.array.*16.of.16.result.tiles.exact.*laws:.hold.on.every.row.*array.*utilization
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_compute_subsystem_s1 PROPERTIES LABELS "program;driver;cycle;compute"
                         FIXTURES_REQUIRED compute_s1_program FIXTURES_SETUP compute_s1_run)
    add_test(NAME kpu_run_compute_run_dir_s1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/compute_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--compute-subsystem$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/compute_s1
            -DEXPECT_CODE=0
            -DMUST_MATCH=16.of.16.result.tiles.exact.*laws:.hold.on.every.row
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_compute_run_dir_s1 PROPERTIES LABELS "program;driver;cycle;compute"
                         FIXTURES_REQUIRED compute_s1_program FIXTURES_SETUP compute_s1_run_dir)
    add_test(NAME kpu_run_compute_subsystem_needs_a_deployment
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--compute-subsystem
            -DEXPECT_CODE=2
            -DMUST_MATCH=--compute-subsystem.needs.--deploy
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_compute_trace_needs_the_run
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--compute-trace$<SEMICOLON>x.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--compute-trace.records.a.--compute-subsystem.run
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_compute_and_memory_are_separate
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--compute-subsystem$<SEMICOLON>--memory-subsystem
            -DEXPECT_CODE=2
            -DMUST_MATCH=are.separate.runs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # #547's review: the trace and the heatmap's .svg naming one file would leave only the last written.
    add_test(NAME kpu_run_compute_artifacts_are_distinct
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--compute-subsystem$<SEMICOLON>--compute-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/clash/../clash.svg$<SEMICOLON>--compute-heatmap$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/clash.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--compute-trace.and.--compute-heatmap.s..svg.name.the.same.file
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_compute_subsystem_needs_a_deployment kpu_run_compute_trace_needs_the_run
                         kpu_run_compute_and_memory_are_separate kpu_run_compute_artifacts_are_distinct
                         PROPERTIES LABELS "program;driver;cycle;compute")
    if(KPU_RUN_PYTHON3)
        add_test(NAME kpu_run_compute_trace_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/cycle/check_trace.py
                    ${CMAKE_CURRENT_BINARY_DIR}/compute_s1.json ${CMAKE_CURRENT_BINARY_DIR}/compute_s1.counters.json)
        set_tests_properties(kpu_run_compute_trace_check PROPERTIES LABELS "program;driver;cycle;compute"
                             FIXTURES_REQUIRED compute_s1_run)
        add_test(NAME kpu_run_compute_run_dir_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/compute_s1 --status ok)
        add_test(NAME kpu_run_compute_run_dir_trace_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/cycle/check_trace.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/compute_s1/trace.json
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/compute_s1/counters.json)
        set_tests_properties(kpu_run_compute_run_dir_check kpu_run_compute_run_dir_trace_check
                             PROPERTIES LABELS "program;driver;cycle;compute" FIXTURES_REQUIRED compute_s1_run_dir)
    endif()

    # --system (#548, the join): the int8 64^3 on kpu_s1 from DRAM to DRAM, with Phase 1's L3 of 9
    # tiles (its slots reused). Its trace and counters answer to check_trace.py, its directory to
    # check_run_dir.py.
    add_test(NAME csp_gen_system_s1
        COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 64 --tile 16 --dtype int8 --l3 9
                --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json
                -o ${CMAKE_CURRENT_BINARY_DIR}/system_s1.csp)
    set_tests_properties(csp_gen_system_s1 PROPERTIES LABELS "program;driver;cycle;system" FIXTURES_SETUP system_s1_program)
    add_test(NAME kpu_run_system_s1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/system_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--system$<SEMICOLON>--system-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/system_s1.json$<SEMICOLON>--system-counters$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/system_s1.counters.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=16.of.16.stored.tiles.in.DRAM.bit.for.bit,.L-B.s..laws:.hold.on.every.row.*DMA.*array.*utilization
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_system_s1 PROPERTIES LABELS "program;driver;cycle;system"
                         FIXTURES_REQUIRED system_s1_program FIXTURES_SETUP system_s1_run)
    add_test(NAME kpu_run_system_run_dir_s1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/system_s1.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--system$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/system_s1
            -DEXPECT_CODE=0
            -DMUST_MATCH=16.of.16.stored.tiles.in.DRAM.bit.for.bit
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_system_run_dir_s1 PROPERTIES LABELS "program;driver;cycle;system"
                         FIXTURES_REQUIRED system_s1_program FIXTURES_SETUP system_s1_run_dir)
    add_test(NAME kpu_run_system_needs_a_deployment
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--system
            -DEXPECT_CODE=2
            -DMUST_MATCH=--system.needs.--deploy
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_system_trace_needs_the_run
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--system-trace$<SEMICOLON>x.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--system-trace.records.a.--system.run
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_system_needs_a_deployment kpu_run_system_trace_needs_the_run
                         PROPERTIES LABELS "program;driver;cycle;system")
    if(KPU_RUN_PYTHON3)
        add_test(NAME kpu_run_system_trace_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/cycle/check_trace.py
                    ${CMAKE_CURRENT_BINARY_DIR}/system_s1.json ${CMAKE_CURRENT_BINARY_DIR}/system_s1.counters.json)
        set_tests_properties(kpu_run_system_trace_check PROPERTIES LABELS "program;driver;cycle;system"
                             FIXTURES_REQUIRED system_s1_run)
        add_test(NAME kpu_run_system_run_dir_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/system_s1 --status ok)
        set_tests_properties(kpu_run_system_run_dir_check PROPERTIES LABELS "program;driver;cycle;system"
                             FIXTURES_REQUIRED system_s1_run_dir)
    endif()

    # A mesh program's machine run (docs/plans/domain-flow-level2-and-machine-runs.md step 1): P4,
    # written by kpu-csp-gen --distributed, run on the 2x2 DMM with --run-dir; its run directory checked
    # (check_run_dir.py, dflow_check.py with the structure record) and served (the debug server's
    # windows, test_machine_windows.py, and the Machine view's logic, test_viewer.py).
    set(_dmm_deck ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json)
    add_test(NAME csp_gen_dcsp_p4
        COMMAND $<TARGET_FILE:csp-gen> --algo gather --distributed --size 32 --tile 16 --target ${_dmm_deck}
                -o ${CMAKE_CURRENT_BINARY_DIR}/p4.dcsp)
    set_tests_properties(csp_gen_dcsp_p4 PROPERTIES LABELS "program;driver;cycle;dmm" FIXTURES_SETUP dcsp_p4_program)
    add_test(NAME kpu_run_dcsp_p4_run_dir
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/p4.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4
            -DEXPECT_CODE=0
            -DMUST_MATCH=csp.2.gather.on.dmm2x2.*L-CA.*transactions.*every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s
            -DMUST_NOT_MATCH=FAILED   # #714's review: a run that passed printed "FAILED:" as well
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_p4_run_dir PROPERTIES LABELS "program;driver;cycle;dmm"
                         FIXTURES_REQUIRED dcsp_p4_program FIXTURES_SETUP dcsp_p4_run_dir)
    # csp 2 (#758): a file named .csp runs as a program bound to a mesh by its header, after a leading comment.
    add_test(NAME kpu_run_csp2_by_header
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/ksplit4_loops.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=csp.2.ksplit4.on.dmm1x1.*every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_csp2_by_header PROPERTIES LABELS "program;driver;cycle;dmm")
    add_test(NAME kpu_run_dcsp_needs_a_deployment
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp
            -DEXPECT_CODE=2
            -DMUST_MATCH=a.csp.2.program.needs.--deploy
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_dcsp_takes_only_its_options
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--system
            -DEXPECT_CODE=2
            -DMUST_MATCH=--system.does.not.apply.to.a.program.bound.to.a.mesh..csp.2.
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # #704: one deployment, of one device; the first --deploy of two, or device 0 of two, was run and
    # the rest ignored.
    add_test(NAME kpu_run_dcsp_takes_one_deployment
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}
            -DEXPECT_CODE=2
            -DMUST_MATCH=a.csp.2.program.runs.on.one.deployment..--deploy.is.given.2.times
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_dcsp_takes_one_device
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/two_devices.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=the.deployment.has.2.devices
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # #715: --bin-ps sets a dcsp run's XUE bin. P4 in 4 ns bins, its record checked against run.json's
    # bin_ps below (check_run_dir.py); a bin of 0 and a bin with a unit are refused.
    add_test(NAME kpu_run_dcsp_p4_bin_ps
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/p4.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4_bin4000$<SEMICOLON>--bin-ps$<SEMICOLON>4000
            -DEXPECT_CODE=0
            -DMUST_MATCH=XUE.bins.of.4000.ps
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_p4_bin_ps PROPERTIES LABELS "program;driver;cycle;dmm"
                         FIXTURES_REQUIRED dcsp_p4_program FIXTURES_SETUP dcsp_p4_bin_ps)
    add_test(NAME kpu_run_dcsp_bin_ps_zero
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--bin-ps$<SEMICOLON>0
            -DEXPECT_CODE=2
            -DMUST_MATCH=--bin-ps..an.XUE.bin.is.at.least.1.ps
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_dcsp_bin_ps_takes_picoseconds
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--bin-ps$<SEMICOLON>4ns
            -DEXPECT_CODE=2
            -DMUST_MATCH=--bin-ps...4ns..has.trailing.characters
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_needs_a_deployment kpu_run_dcsp_takes_only_its_options
                         kpu_run_dcsp_takes_one_deployment kpu_run_dcsp_takes_one_device
                         kpu_run_dcsp_bin_ps_zero kpu_run_dcsp_bin_ps_takes_picoseconds
                         PROPERTIES LABELS "program;driver;cycle;dmm")
    if(KPU_RUN_PYTHON3)
        add_test(NAME kpu_run_dcsp_p4_run_dir_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4 --status ok)
        add_test(NAME kpu_run_dcsp_p4_dflow_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4/dflow --structure ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4/structure.json)
        add_test(NAME kpu_run_dcsp_p4_lb_dflow_check   # L-B's record with its values (E7)
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4/lb.dflow)
        add_test(NAME kpu_run_dcsp_p4_served
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/debug-server/test_machine_windows.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4)
        add_test(NAME kpu_run_dcsp_p4_machine_view
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/machine/test_viewer.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4)
        # The domain-flow debugger on its record: a parsed program, whose steps' lines must number
        # the record's own text, not the source file's (domain-flow-level2-and-machine-runs.md step 2).
        add_test(NAME kpu_run_dcsp_p4_domainflow
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/domainflow/test_mesh.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4)
        add_test(NAME kpu_run_dcsp_p4_bin_ps_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4_bin4000 --status ok)
        set_tests_properties(kpu_run_dcsp_p4_bin_ps_check PROPERTIES LABELS "program;driver;cycle;dmm"
                             FIXTURES_REQUIRED dcsp_p4_bin_ps)
        # check_run_dir.py's self-test on a machine run: its XUE bin against run.json's (#715).
        add_test(NAME kpu_run_dcsp_run_dir_check_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/memory_s1 ${CMAKE_CURRENT_BINARY_DIR}/runs/compute_s1
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4)
        set_tests_properties(kpu_run_dcsp_run_dir_check_selftest PROPERTIES LABELS "program;driver;cycle;dmm"
                             FIXTURES_REQUIRED "memory_s1_run_dir;compute_s1_run_dir;dcsp_p4_run_dir")
        set_tests_properties(kpu_run_dcsp_p4_run_dir_check kpu_run_dcsp_p4_dflow_check kpu_run_dcsp_p4_lb_dflow_check kpu_run_dcsp_p4_served
                             kpu_run_dcsp_p4_machine_view kpu_run_dcsp_p4_domainflow PROPERTIES LABELS "program;driver;cycle;dmm"
                             FIXTURES_REQUIRED dcsp_p4_run_dir)
    endif()

    # The getting-started guide's programs (docs/getting-started/README.md), on the 4 x 4 DMM: each one
    # runs to a run directory with both records, which check_run_dir.py checks and whose answers
    # check_answers.py recomputes from L-B's record; and the generated ones are what the script writes.
    set(_gs ${CMAKE_SOURCE_DIR}/docs/getting-started/programs)
    foreach(_p 00_memory 01_one_tile 02_noc_move 03_noc_copy 04_distribute 05_transpose 06_matvec 07_matmul)
        add_test(NAME kpu_run_getting_started_${_p}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${_gs}/${_p}.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_4x4.json$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/getting_started/${_p}
                -DEXPECT_CODE=0
                -DMUST_MATCH=on.dmm4x4.*every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s
                -DMUST_NOT_MATCH=FAILED|is.not.written
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_getting_started_${_p} PROPERTIES LABELS "program;driver;cycle;dmm"
                             FIXTURES_SETUP getting_started_${_p})
        if(KPU_RUN_PYTHON3)
            add_test(NAME kpu_run_getting_started_${_p}_check
                COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py
                        ${CMAKE_CURRENT_BINARY_DIR}/runs/getting_started/${_p} --status ok)
            add_test(NAME kpu_run_getting_started_${_p}_answers
                COMMAND ${KPU_RUN_PYTHON3} ${_gs}/check_answers.py ${CMAKE_CURRENT_BINARY_DIR}/runs/getting_started/${_p})
            set_tests_properties(kpu_run_getting_started_${_p}_check kpu_run_getting_started_${_p}_answers PROPERTIES
                                 LABELS "program;driver;cycle;dmm" FIXTURES_REQUIRED getting_started_${_p})
        endif()
    endforeach()
    if(KPU_RUN_PYTHON3)
        add_test(NAME kpu_run_getting_started_programs_current
            COMMAND ${KPU_RUN_PYTHON3} ${_gs}/make_programs.py --check)
        set_tests_properties(kpu_run_getting_started_programs_current PROPERTIES LABELS "program;driver;dmm")
    endif()

    # #601's review: two artifact paths that name one file through a symbolic link are refused, before
    # anything is written (a link `latest` -> `logs`). Not on Windows, where links need privileges.
    if(NOT WIN32)
        set(_alias ${CMAKE_CURRENT_BINARY_DIR}/runs/alias)
        add_test(NAME kpu_run_alias_clean
            COMMAND ${CMAKE_COMMAND} -E rm -rf ${_alias})   # a rerun starts without the last run's links
        set_tests_properties(kpu_run_alias_clean PROPERTIES FIXTURES_SETUP alias_dirs)
        add_test(NAME kpu_run_alias_setup
            COMMAND ${CMAKE_COMMAND} -E make_directory ${_alias}/logs)
        add_test(NAME kpu_run_alias_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink ${_alias}/logs ${_alias}/latest)
        set_tests_properties(kpu_run_alias_setup PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_alias_clean)
        set_tests_properties(kpu_run_alias_link PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_alias_setup)
        # #704: a dcsp run directory whose structure.json is a link to its summary.txt is refused before
        # anything is written (the summary overwrote the structure record).
        add_test(NAME kpu_run_dcsp_alias_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink ${_alias}/dcsp/summary.txt ${_alias}/dcsp/structure.json)
        add_test(NAME kpu_run_dcsp_alias_setup COMMAND ${CMAKE_COMMAND} -E make_directory ${_alias}/dcsp)
        set_tests_properties(kpu_run_dcsp_alias_setup PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_alias_clean)
        set_tests_properties(kpu_run_dcsp_alias_link PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_dcsp_alias_setup)
        # #707: and one whose structure.json is a link into its dflow bundle (to a manifest the run writes).
        add_test(NAME kpu_run_dcsp_bundle_link_setup COMMAND ${CMAKE_COMMAND} -E make_directory ${_alias}/dcsp_in/dflow)
        add_test(NAME kpu_run_dcsp_bundle_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink ${_alias}/dcsp_in/dflow/manifest.json ${_alias}/dcsp_in/structure.json)
        set_tests_properties(kpu_run_dcsp_bundle_link_setup PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_alias_clean)
        set_tests_properties(kpu_run_dcsp_bundle_link PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_dcsp_bundle_link_setup)
        # #709: and one whose dflow is a link to a directory not made yet, with structure.json linked into
        # it: the bundle and the file must resolve through the same dangling link.
        add_test(NAME kpu_run_dcsp_dangling_bundle_setup COMMAND ${CMAKE_COMMAND} -E make_directory ${_alias}/dcsp_dangling)
        add_test(NAME kpu_run_dcsp_dangling_bundle_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink ${_alias}/not_made_yet ${_alias}/dcsp_dangling/dflow)
        add_test(NAME kpu_run_dcsp_dangling_bundle_file_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink ${_alias}/dcsp_dangling/dflow/manifest.json ${_alias}/dcsp_dangling/structure.json)
        set_tests_properties(kpu_run_dcsp_dangling_bundle_setup PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_alias_clean)
        set_tests_properties(kpu_run_dcsp_dangling_bundle_link PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_dcsp_dangling_bundle_setup)
        set_tests_properties(kpu_run_dcsp_dangling_bundle_file_link PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_dcsp_dangling_bundle_link)
        # CodeRabbit on #789: and one whose counters.json is a link into engine 1's memory-flow record, a bundle the
        # run writes after the counters (engine 0's alone was guarded).
        add_test(NAME kpu_run_dcsp_engine_bundle_link_setup COMMAND ${CMAKE_COMMAND} -E make_directory ${_alias}/dcsp_eng/mem.dma1.mflow)
        add_test(NAME kpu_run_dcsp_engine_bundle_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink ${_alias}/dcsp_eng/mem.dma1.mflow/manifest.json ${_alias}/dcsp_eng/counters.json)
        set_tests_properties(kpu_run_dcsp_engine_bundle_link_setup PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_alias_clean)
        set_tests_properties(kpu_run_dcsp_engine_bundle_link PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_dcsp_engine_bundle_link_setup)
        add_test(NAME kpu_run_dcsp_counters_inside_an_engine_bundle
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json$<SEMICOLON>--run-dir$<SEMICOLON>${_alias}/dcsp_eng
                -DEXPECT_CODE=2
                -DMUST_MATCH=counters.json.names.a.file.inside.the.run.directory.s.mem.dma1.mflow.bundle
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_counters_inside_an_engine_bundle PROPERTIES FIXTURES_REQUIRED alias_dirs
                             LABELS "program;driver;cycle;dmm")
        # The local review of #789: and one whose mem.mflow is a link into engine 1's bundle, which the run removes when
        # engine 1 has no record.
        add_test(NAME kpu_run_dcsp_nested_bundle_setup COMMAND ${CMAKE_COMMAND} -E make_directory ${_alias}/dcsp_nest/mem.dma1.mflow/engine0)
        add_test(NAME kpu_run_dcsp_nested_bundle_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink ${_alias}/dcsp_nest/mem.dma1.mflow/engine0 ${_alias}/dcsp_nest/mem.mflow)
        set_tests_properties(kpu_run_dcsp_nested_bundle_setup PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_alias_clean)
        set_tests_properties(kpu_run_dcsp_nested_bundle_link PROPERTIES FIXTURES_SETUP alias_dirs DEPENDS kpu_run_dcsp_nested_bundle_setup)
        add_test(NAME kpu_run_dcsp_bundle_inside_an_engine_bundle
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json$<SEMICOLON>--run-dir$<SEMICOLON>${_alias}/dcsp_nest
                -DEXPECT_CODE=2
                -DMUST_MATCH=mem.mflow.lies.inside.its.mem.dma1.mflow.bundle
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_bundle_inside_an_engine_bundle PROPERTIES FIXTURES_REQUIRED alias_dirs
                             LABELS "program;driver;cycle;dmm")
        add_test(NAME kpu_run_dcsp_artifact_inside_a_dangling_bundle
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json$<SEMICOLON>--run-dir$<SEMICOLON>${_alias}/dcsp_dangling
                -DEXPECT_CODE=2
                -DMUST_MATCH=structure.json.names.a.file.inside.the.run.directory.s.dflow.bundle
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_artifact_inside_a_dangling_bundle PROPERTIES FIXTURES_REQUIRED alias_dirs
                             LABELS "program;driver;cycle;dmm")
        add_test(NAME kpu_run_dcsp_artifact_inside_a_bundle
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json$<SEMICOLON>--run-dir$<SEMICOLON>${_alias}/dcsp_in
                -DEXPECT_CODE=2
                -DMUST_MATCH=structure.json.names.a.file.inside.the.run.directory.s.dflow.bundle
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_artifact_inside_a_bundle PROPERTIES FIXTURES_REQUIRED alias_dirs
                             LABELS "program;driver;cycle;dmm")
        add_test(NAME kpu_run_dcsp_artifacts_through_a_link
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json$<SEMICOLON>--run-dir$<SEMICOLON>${_alias}/dcsp
                -DEXPECT_CODE=2
                -DMUST_MATCH=name.the.same.file
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_artifacts_through_a_link PROPERTIES FIXTURES_REQUIRED alias_dirs
                             LABELS "program;driver;cycle;dmm")
        add_test(NAME kpu_run_system_artifacts_through_a_link
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--system$<SEMICOLON>--system-trace$<SEMICOLON>${_alias}/logs/t.json$<SEMICOLON>--system-counters$<SEMICOLON>${_alias}/latest/t.json
                -DEXPECT_CODE=2
                -DMUST_MATCH=name.the.same.file
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        add_test(NAME kpu_run_compute_artifacts_through_a_link
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--compute-subsystem$<SEMICOLON>--compute-trace$<SEMICOLON>${_alias}/logs/c.json$<SEMICOLON>--compute-counters$<SEMICOLON>${_alias}/latest/c.json
                -DEXPECT_CODE=2
                -DMUST_MATCH=name.the.same.file
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        # A run directory whose trace.json is already a link to another of its own files (#601's
        # reviews): its counters.json, its summary.txt or its run.json. Each is refused on the
        # directory's own paths, before its run.json is written. And its run.json.tmp.
        foreach(_target counters summary run runtmp)
            set(_file ${_target}.json)
            if(_target STREQUAL "summary")
                set(_file summary.txt)
            elseif(_target STREQUAL "runtmp")
                set(_file run.json.tmp)   # the manifest's temporary, renamed to run.json as it is written
            endif()
            add_test(NAME kpu_run_alias_run_dir_${_target}
                COMMAND ${CMAKE_COMMAND} -E create_symlink ${_file} ${_alias}/to_${_target}/trace.json)
            add_test(NAME kpu_run_alias_run_dir_${_target}_dir
                COMMAND ${CMAKE_COMMAND} -E make_directory ${_alias}/to_${_target})
            set_tests_properties(kpu_run_alias_run_dir_${_target}_dir PROPERTIES FIXTURES_SETUP alias_dirs
                                 DEPENDS kpu_run_alias_clean)
            set_tests_properties(kpu_run_alias_run_dir_${_target} PROPERTIES FIXTURES_SETUP alias_dirs
                                 DEPENDS kpu_run_alias_run_dir_${_target}_dir)
            foreach(_mode system compute-subsystem)
                add_test(NAME kpu_run_${_mode}_run_dir_trace_to_${_target}
                    COMMAND ${CMAKE_COMMAND}
                        -DCMD=$<TARGET_FILE:run>
                        -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--${_mode}$<SEMICOLON>--run-dir$<SEMICOLON>${_alias}/to_${_target}
                        -DEXPECT_CODE=2
                        -DMUST_MATCH=name.the.same.file
                        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
                set_tests_properties(kpu_run_${_mode}_run_dir_trace_to_${_target} PROPERTIES FIXTURES_REQUIRED alias_dirs
                                     LABELS "program;driver;cycle;system")
            endforeach()
        endforeach()
        set_tests_properties(kpu_run_system_artifacts_through_a_link kpu_run_compute_artifacts_through_a_link
                             PROPERTIES LABELS "program;driver;cycle;system" FIXTURES_REQUIRED alias_dirs)
    else()
        # On Windows, a directory junction (no privilege needed) as the alias: symlink_status
        # does not call it a symlink, so resolved_path must resolve it otherwise (#709's local review).
        add_test(NAME kpu_run_junction_clean COMMAND ${CMAKE_COMMAND} -E rm -rf ${CMAKE_CURRENT_BINARY_DIR}/runs/junction)
        add_test(NAME kpu_run_junction_setup COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/runs/junction/logs)
        # PowerShell's New-Item makes the junction: cmd's mklink, through CTest's quoting, refused its
        # arguments ("The syntax of the command is incorrect").
        add_test(NAME kpu_run_junction_link
            COMMAND powershell -NoProfile -Command New-Item -ItemType Junction -Path '${CMAKE_CURRENT_BINARY_DIR}/runs/junction/latest' -Target '${CMAKE_CURRENT_BINARY_DIR}/runs/junction/logs')
        set_tests_properties(kpu_run_junction_clean PROPERTIES FIXTURES_SETUP junction_dirs)
        set_tests_properties(kpu_run_junction_setup PROPERTIES FIXTURES_SETUP junction_dirs DEPENDS kpu_run_junction_clean)
        set_tests_properties(kpu_run_junction_link PROPERTIES FIXTURES_SETUP junction_dirs DEPENDS kpu_run_junction_setup)
        add_test(NAME kpu_run_system_artifacts_through_a_junction
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--system$<SEMICOLON>--system-trace$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/junction/logs/t.json$<SEMICOLON>--system-counters$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/junction/latest/t.json
                -DEXPECT_CODE=2
                -DMUST_MATCH=name.the.same.file
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_system_artifacts_through_a_junction
                             PROPERTIES LABELS "program;driver;cycle;system" FIXTURES_REQUIRED junction_dirs)
        # And a relative directory symlink below a junction to a deeper directory (#711's review): latest ->
        # data\deep, and data\deep\up -> ..\out, so latest\up\t.json is data\out\t.json on disk; applied to
        # the unexpanded junction, the target would give junction2\out\t.json. A symbolic link needs the
        # privilege GitHub's Windows runners have.
        set(_j2 ${CMAKE_CURRENT_BINARY_DIR}/runs/junction2)
        add_test(NAME kpu_run_junction2_clean COMMAND ${CMAKE_COMMAND} -E rm -rf ${_j2})
        add_test(NAME kpu_run_junction2_dirs COMMAND ${CMAKE_COMMAND} -E make_directory ${_j2}/data/deep ${_j2}/data/out)
        add_test(NAME kpu_run_junction2_link
            COMMAND powershell -NoProfile -Command New-Item -ItemType Junction -Path '${_j2}/latest' -Target '${_j2}/data/deep')
        add_test(NAME kpu_run_junction2_relative_link COMMAND ${CMAKE_COMMAND} -E create_symlink ../out ${_j2}/data/deep/up)
        set_tests_properties(kpu_run_junction2_clean PROPERTIES FIXTURES_SETUP junction2_dirs)
        set_tests_properties(kpu_run_junction2_dirs PROPERTIES FIXTURES_SETUP junction2_dirs DEPENDS kpu_run_junction2_clean)
        set_tests_properties(kpu_run_junction2_link PROPERTIES FIXTURES_SETUP junction2_dirs DEPENDS kpu_run_junction2_dirs)
        # From the link's own directory: create_symlink checks a relative target from where it runs, and
        # from the build directory ../out names no directory, so it would make a file link (#711's review).
        set_tests_properties(kpu_run_junction2_relative_link PROPERTIES FIXTURES_SETUP junction2_dirs DEPENDS kpu_run_junction2_link
                             WORKING_DIRECTORY ${_j2}/data/deep)
        add_test(NAME kpu_run_system_artifacts_through_a_junction_and_a_relative_link
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json$<SEMICOLON>--system$<SEMICOLON>--system-trace$<SEMICOLON>${_j2}/data/out/t.json$<SEMICOLON>--system-counters$<SEMICOLON>${_j2}/latest/up/t.json
                -DEXPECT_CODE=2
                -DMUST_MATCH=name.the.same.file
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_system_artifacts_through_a_junction_and_a_relative_link
                             PROPERTIES LABELS "program;driver;cycle;system" FIXTURES_REQUIRED junction2_dirs)
    endif()

    # A level with no interpreter must be refused, NOT silently substituted -- and the
    # assertion has to be able to tell those apart. PASS_REGULAR_EXPRESSION cannot: it
    # makes CTest ignore the exit code, and the string "not implemented (#283)" appears in
    # the tool's NORMAL header on every run, so a regression that fell back to behavioral
    # would still match. The wrapper asserts exit code 2 and forbids the run header.
    add_test(NAME kpu_run_refuses_unimplemented_level
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.csp$<SEMICOLON>--level$<SEMICOLON>resource-transactional
            -DEXPECT_CODE=2
            -DMUST_MATCH=kpu-run:.resource-transactional:.*not.implemented..#283.
            -DMUST_NOT_MATCH=values.vs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_refuses_unimplemented_level PROPERTIES
        LABELS "program;driver")

    # The tile-flow checker (#286 step 3) over real bundles, and its self-test: every
    # invariant must fail on a bundle that breaks it. Skipped without a Python interpreter.
    find_program(KPU_PYTHON3 NAMES python3 python)
    if(KPU_PYTHON3)
        set(_tflow_check ${CMAKE_SOURCE_DIR}/tools/trace/tflow_check.py)
        # Version 3, an L0 run's record, is still read: the checker, its self-test and the
        # viewer run on a v3 bundle kept as a fixture (tests/program/tflow/README.md), since
        # the L0 L-T1 executor that wrote it retired (kpu-run-csp-programs step 4e). It is the
        # #279 program: two readers of one tile, the higher-indexed one finishing first, clean
        # at L3 = 5, and the checker's TF9 is what fails it under the old release rule.
        set(_v3_bundle ${CMAKE_SOURCE_DIR}/tests/program/tflow/shared_reader_v3.tflow)
        add_test(NAME tflow_check_shared_reader
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${_v3_bundle})
        add_test(NAME tflow_check_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py ${_v3_bundle})
        # The viewer (#286 step 4): pack a real bundle, refuse a non-bundle, parse the script.
        add_test(NAME tileflow_viewer_smoke
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_viewer.py
                    ${_v3_bundle})

        # The derived binding (bind.py) at scale: a T64 run of a program kpu-csp-gen writes,
        # and its floorplan (written by kpu_floorplan_t64 in tools/floorplan).
        add_test(NAME csp_gen_t64_matmul
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 128 --tile 32
                    --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_t64.json
                    -o ${CMAKE_CURRENT_BINARY_DIR}/t64_matmul.csp)
        add_test(NAME kpu_run_csp_tflow_t64
            COMMAND run --program ${CMAKE_CURRENT_BINARY_DIR}/t64_matmul.csp
                    --deploy ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_t64.json
                    --level block-sequential --tflow ${CMAKE_CURRENT_BINARY_DIR}/csp_t64.tflow)
        set_tests_properties(kpu_run_csp_tflow_t64 PROPERTIES DEPENDS csp_gen_t64_matmul)
        add_test(NAME tileflow_bind_t64
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_bind.py
                    ${KPU_V6}/csp_t64.tflow
                    ${CMAKE_BINARY_DIR}/tools/floorplan/t64_floorplan.json)
        set_tests_properties(tileflow_bind_t64 PROPERTIES DEPENDS "kpu_run_csp_tflow_t64;kpu_floorplan_t64")
        # ---- version 4/5: a CSP program's record (kpu-run-csp-programs step 4b); version 5 carries ----
        # ---- each residency's L3 address (l3-placement-at-lb step 5b) ----
        # The T4 reference run, from a program kpu-csp-gen writes: 512^3 in 64x64 tiles.
        add_test(NAME csp_gen_t4_matmul
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 512 --tile 64
                    --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_t4.json
                    -o ${CMAKE_CURRENT_BINARY_DIR}/t4_matmul.csp)
        add_test(NAME kpu_run_csp_tflow_t4
            COMMAND run --program ${CMAKE_CURRENT_BINARY_DIR}/t4_matmul.csp
                    --deploy ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_t4.json
                    --level block-sequential --tflow ${CMAKE_CURRENT_BINARY_DIR}/csp_t4.tflow)
        set_tests_properties(kpu_run_csp_tflow_t4 PROPERTIES DEPENDS csp_gen_t4_matmul)
        add_test(NAME kpu_run_csp_tflow_linear
            COMMAND run --program ${CMAKE_SOURCE_DIR}/tests/program/corpus/linear_64_t16_relu.csp
                    --inputs ${CMAKE_SOURCE_DIR}/tests/program/corpus/linear_64_t16_relu.l0
                    --deploy ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json
                    --tflow ${CMAKE_CURRENT_BINARY_DIR}/csp_linear.tflow)
        add_test(NAME tflow_check_csp_t4
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${KPU_V6}/csp_t4.tflow)
        set_tests_properties(tflow_check_csp_t4 PROPERTIES DEPENDS kpu_run_csp_tflow_t4)
        add_test(NAME tflow_check_csp_linear
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${KPU_V6}/csp_linear.tflow)
        set_tests_properties(tflow_check_csp_linear PROPERTIES DEPENDS kpu_run_csp_tflow_linear)
        add_test(NAME tflow_check_v4_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check_v4.py
                    ${KPU_V6}/csp_linear.tflow)
        set_tests_properties(tflow_check_v4_selftest PROPERTIES DEPENDS kpu_run_csp_tflow_linear)
        # The staged matmul's record: L2 stagings, the walker's operand copies and results (#387),
        # and small enough to embed (pack.py's 12 MiB). The linear run's record grew past it once
        # its copies were drawn in L2.
        add_test(NAME tileflow_viewer_csp_smoke
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_viewer.py
                    ${KPU_V6}/csp_staged.tflow)
        set_tests_properties(tileflow_viewer_csp_smoke PROPERTIES FIXTURES_REQUIRED dflow_staged)
        add_test(NAME tileflow_bind_csp_t4
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_bind.py
                    ${KPU_V6}/csp_t4.tflow
                    ${CMAKE_BINARY_DIR}/tools/floorplan/t4_floorplan.json)
        set_tests_properties(tileflow_bind_csp_t4 PROPERTIES DEPENDS "kpu_run_csp_tflow_t4;kpu_floorplan_t4")
        # Residency across operators (step 4d): an inherited slot is Seeded, a retained one Held,
        # and both records keep all nine invariants.
        foreach(_chain matmul_relu_retain_32_t16 bias_inherit_32_t16)
            add_test(NAME kpu_run_csp_tflow_${_chain}
                COMMAND run --program ${CMAKE_SOURCE_DIR}/tests/program/csp/${_chain}.csp
                        --deploy ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_s1.json
                        --level block-sequential --tflow ${CMAKE_CURRENT_BINARY_DIR}/csp_${_chain}.tflow)
            add_test(NAME tflow_check_csp_${_chain}
                COMMAND ${KPU_PYTHON3} ${_tflow_check} ${KPU_V6}/csp_${_chain}.tflow)
            set_tests_properties(tflow_check_csp_${_chain} PROPERTIES DEPENDS kpu_run_csp_tflow_${_chain})
            set_tests_properties(kpu_run_csp_tflow_${_chain} tflow_check_csp_${_chain}
                PROPERTIES LABELS "program;tileflow;csp")
        endforeach()
        set_tests_properties(csp_gen_t4_matmul kpu_run_csp_tflow_t4 kpu_run_csp_tflow_linear
            tflow_check_csp_t4 tflow_check_csp_linear tflow_check_v4_selftest
            tileflow_viewer_csp_smoke tileflow_bind_csp_t4
            PROPERTIES LABELS "program;tileflow;csp")

        set_tests_properties(tflow_check_shared_reader tflow_check_selftest tileflow_viewer_smoke
            csp_gen_t64_matmul kpu_run_csp_tflow_t64 tileflow_bind_t64
            PROPERTIES LABELS "program;tileflow")

        # L-T1 on csp 2 (the one-format migration's M3b-2): a mesh program's run directory holds its tile-flow
        # record, tflow/ (version 7, its stations per node), which tflow_check holds to the invariants, and the
        # checker's own version-7 rules fail on a bundle that breaks them.
        set(_dmm2 ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json)
        add_test(NAME csp_gen_dcsp_p1_2x2
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --distributed --size 64 --tile 16 --target ${_dmm2}
                    -o ${CMAKE_CURRENT_BINARY_DIR}/p1_2x2.dcsp)
        set_tests_properties(csp_gen_dcsp_p1_2x2 PROPERTIES FIXTURES_SETUP dcsp_p1_program)
        add_test(NAME kpu_run_dcsp_p1_tflow
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/p1_2x2.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm2}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1
                -DEXPECT_CODE=0
                -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s.*L-T1..makespan.[0-9]+.cycles
                -DMUST_NOT_MATCH=FAILED|not.timed
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_p1_tflow PROPERTIES FIXTURES_REQUIRED dcsp_p1_program FIXTURES_SETUP dcsp_p1_tflow)
        add_test(NAME tflow_check_dcsp_p1
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/tflow)
        add_test(NAME tflow_check_v7_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/tflow TflowCheckV7SelfTest)
        set_tests_properties(tflow_check_dcsp_p1 tflow_check_v7_selftest PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow)
        # Each DMA engine's memory-flow record (M3c), one an engine as its LPDDR5 channel is: the 2x2 machine has four,
        # mem.mflow and mem.dma<e>.mflow, and each answers to the memory-side invariants (mflow_check.py).
        foreach(_e mem.mflow mem.dma1.mflow mem.dma2.mflow mem.dma3.mflow)
            add_test(NAME mflow_check_dcsp_p1_${_e}
                COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/${_e})
            set_tests_properties(mflow_check_dcsp_p1_${_e} PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow LABELS "memory;dmm")
        endforeach()
        # check_run_dir.py's self-test on a run directory that holds tflow/: the optional bundle, named and whole.
        add_test(NAME kpu_run_dcsp_p1_run_dir_check_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/memory_s1 ${CMAKE_CURRENT_BINARY_DIR}/runs/compute_s1
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1 CheckDmmRunDirSelfTest)
        set_tests_properties(kpu_run_dcsp_p1_run_dir_check_selftest PROPERTIES
                             FIXTURES_REQUIRED "memory_s1_run_dir;compute_s1_run_dir;dcsp_p1_tflow")
        # A tflow/ that cannot be written (here a file in its way) is noted; the run keeps its machine artifacts and
        # its result (local review of M3b-2).
        add_test(NAME kpu_run_dcsp_p1_tflow_unwritable
            COMMAND ${KPU_PYTHON3} -c "import json, os, shutil, subprocess, sys; d = sys.argv[1]; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); open(os.path.join(d, 'tflow'), 'w').write('in the way'); p = subprocess.run(sys.argv[2:], capture_output=True, text=True); m = json.load(open(os.path.join(d, 'run.json'))); a = m.get('artifacts', {}); ok = p.returncode == 0 and m.get('status') == 'ok' and 'dflow' in a and 'tflow' not in a and 'tflow/) is not written' in p.stdout; print(p.stdout[-400:], m.get('status'), sorted(a)); sys.exit(0 if ok else 1)"
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_unwritable $<TARGET_FILE:run> --program ${CMAKE_CURRENT_BINARY_DIR}/p1_2x2.dcsp
                    --deploy ${_dmm2} --run-dir ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_unwritable)
        set_tests_properties(kpu_run_dcsp_p1_tflow_unwritable PROPERTIES FIXTURES_REQUIRED dcsp_p1_program)
        # The bound LU: L-CA refuses its trsm (until LU's steps 6-7), and L-T1, which runs first, still writes its
        # tile-flow record: its permuted feeds carry their renamed tiles, which TF6 checks against what they read.
        add_test(NAME kpu_run_dcsp_lu_tflow
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm2}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_lu
                -DEXPECT_CODE=0
                -DMUST_MATCH=L-CA..not.run:.*trsm.*L-B.s.L0.trace.is.not.made:.*renaming.call.*L-T1..makespan.[0-9]+.cycles
                -DMUST_NOT_MATCH=FAILED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_lu_tflow PROPERTIES FIXTURES_SETUP dcsp_lu_tflow)
        add_test(NAME tflow_check_dcsp_lu
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_lu/tflow)
        set_tests_properties(tflow_check_dcsp_lu PROPERTIES FIXTURES_REQUIRED dcsp_lu_tflow)
        add_test(NAME tflow_check_v7_selftest_lu
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_lu/tflow TflowCheckV7SelfTest)
        set_tests_properties(tflow_check_v7_selftest_lu PROPERTIES FIXTURES_REQUIRED dcsp_lu_tflow)
        # The tile-flow viewer on version-7 records (the lock-step rule): it reads what kpu-run writes.
        add_test(NAME tileflow_viewer_v7
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_viewer.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/tflow)
        set_tests_properties(tileflow_viewer_v7 PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow)
        add_test(NAME tileflow_viewer_v7_lu
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_viewer.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_lu/tflow)
        set_tests_properties(tileflow_viewer_v7_lu PROPERTIES FIXTURES_REQUIRED dcsp_lu_tflow)
        set_tests_properties(csp_gen_dcsp_p1_2x2 kpu_run_dcsp_p1_tflow tflow_check_dcsp_p1 tflow_check_v7_selftest
            kpu_run_dcsp_p1_run_dir_check_selftest kpu_run_dcsp_p1_tflow_unwritable kpu_run_dcsp_lu_tflow
            tflow_check_dcsp_lu tflow_check_v7_selftest_lu tileflow_viewer_v7 tileflow_viewer_v7_lu
            PROPERTIES LABELS "program;tileflow;csp;dmm;migration")
    endif()

    # The options that fed the L0 L-T1 executor are refused by name for an L0 program, with
    # where their job went (kpu-run-csp-programs step 4e), never ignored.
    foreach(_retired tflow timeline streams)
        add_test(NAME kpu_run_l0_refuses_${_retired}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--${_retired}$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/should_not_exist_${_retired}
                -DEXPECT_CODE=2
                -DMUST_MATCH=--${_retired}.times.an.L0.program.s.L-T1.run,.which.retired.*kpu-csp-gen
                -DMUST_NOT_MATCH=values.vs
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
        )
        set_tests_properties(kpu_run_l0_refuses_${_retired} PROPERTIES LABELS "program;driver")
    endforeach()

    # An option present without its value must be an ERROR, not a silent absence: a
    # terminal --timeline once read as "no timeline requested".
    add_test(NAME kpu_run_rejects_valueless_option
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--emit-l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-l0:.missing.value
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_rejects_valueless_option PROPERTIES LABELS "program;driver")

    # --step on an L0 program re-executes it at L-B, one op per step. (A CSP program's L-T1
    # replay is kpu_run_csp_step_lt1, below.)
    add_test(NAME kpu_run_step_behavioral
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>4
            -DEXPECT_CODE=0
            -DMUST_MATCH=re-executed.one.op.at.a.time
            -DMUST_NOT_MATCH=hop-start
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_step_behavioral PROPERTIES LABELS "program;driver")

    # --step-limit says "stop after n steps", and at L-B a step APPLIES an op, so stopping
    # late would execute more than it showed. The reported position makes that checkable.
    add_test(NAME kpu_run_step_limit_is_exact
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>4
            -DEXPECT_CODE=0
            -DMUST_MATCH=stopped.after.4.of
            -DMUST_NOT_MATCH=stopped.after.5.of
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_step_limit_is_exact PROPERTIES LABELS "program;driver")

    # --emit-l0-result must be written only AFTER the comparison agrees, so a run whose
    # levels disagreed cannot leave a file that looks like a golden expected output. An L0
    # program runs at L-B alone, so there is no verdict to wait for and it is written; the
    # ordering contract (OK before wrote) is kpu_run_csp_emit_result's.
    add_test(NAME kpu_run_emit_after_agreement
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/emit.l0$<SEMICOLON>--emit-l0-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/emit.result.l0
            -DEXPECT_CODE=0
            -DMUST_MATCH=wrote.*emit.l0.*L-B.ran.the.oracle.*wrote.*emit.result.l0
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_emit_after_agreement PROPERTIES LABELS "program;driver")

    # ---- a program from a FILE (#265 increment 5) --------------------------------
    # The point of the whole serialization effort: until this worked, every program the
    # simulator ran was one the simulator wrote. The corpus files are absolute paths
    # because these wrappers run with no WORKING_DIRECTORY of their own.
    set(_corpus ${CMAKE_SOURCE_DIR}/tests/program/corpus)
    set(_deploy ${CMAKE_SOURCE_DIR}/tests/program/deploy)

    add_test(NAME kpu_run_program_from_file
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.l0
            -DEXPECT_CODE=0
            -DMUST_MATCH=values:.from.file.*behavioral.*L-B.ran.the.oracle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_from_file PROPERTIES LABELS "program;driver")

    # A kernel carries no values, and running it anyway would have every level agree on
    # ZEROS -- a green result that proves nothing. Refused, and the refusal names the way out.
    add_test(NAME kpu_run_program_refuses_valueless
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_32x32x32_t16_kernel.l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=carries.no.values.*--fill-inputs
            -DMUST_NOT_MATCH=values.vs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_refuses_valueless PROPERTIES
        LABELS "program;driver")

    add_test(NAME kpu_run_program_fill_inputs
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_32x32x32_t16_kernel.l0$<SEMICOLON>--fill-inputs
            -DEXPECT_CODE=0
            -DMUST_MATCH=values:.synthesized.*behavioral.*L-B.ran.the.oracle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_fill_inputs PROPERTIES LABELS "program;driver")

    # ...and the other direction: a file that HAS values must not have them replaced, or
    # the run is no longer the one the file describes.
    add_test(NAME kpu_run_program_refuses_replacing_values
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.l0$<SEMICOLON>--fill-inputs
            -DEXPECT_CODE=2
            -DMUST_MATCH=carries.its.own.values
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_refuses_replacing_values PROPERTIES
        LABELS "program;driver")

    # A file AND a derivation spec describe two different programs. Picking one silently
    # would make the tool report the flags it was given and execute something else.
    add_test(NAME kpu_run_program_rejects_derivation_spec
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.l0$<SEMICOLON>--algo$<SEMICOLON>lu
            -DEXPECT_CODE=2
            -DMUST_MATCH=--algo.left.kpu-run
            -DMUST_NOT_MATCH=values.vs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_rejects_derivation_spec PROPERTIES
        LABELS "program;driver")

    # A refusal from the READER has to surface as a diagnostic and exit 2, not as an
    # uncaught FormatError -- which would abort, and CI cannot tell an abort from a crash
    # in the model.
    add_test(NAME kpu_run_program_refuses_newer_reader
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/needs_a_newer_reader.l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=requires.a.reader
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_refuses_newer_reader PROPERTIES
        LABELS "program;driver")

    # ---- a CSP program (docs/plans/kpu-run-csp-programs.md step 2) -----------------
    # The program is the input; L0 is its oracle. Fixtures are written by kpu-csp-gen.
    set(_csp ${CMAKE_SOURCE_DIR}/tests/program/csp)

    add_test(NAME kpu_run_csp_matmul
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=translated.onto.csp.2,.on.dmm1x1_s1.*L-CA..not.run:.*fp32.*L0.trace..[0-9]+.ops..replays.to.L-B.s.values.*L-T1..makespan
            -DMUST_NOT_MATCH=FAILED
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # Unfused linear: C is written first (from the accumulator), so it starts at zero.
    add_test(NAME kpu_run_csp_linear_unfused
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_csp}/linear_64_t16_unfused_gelu.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--window$<SEMICOLON>16
            -DEXPECT_CODE=0
            -DMUST_MATCH=cycle-accurate.+within.bound.*OK:.every.level
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # Through the platform (step 4a): every level's run id, and the agreed values written only
    # after the comparison passed.
    add_test(NAME kpu_run_csp_emit_result
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/linear_64_t16_relu.csp$<SEMICOLON>--inputs$<SEMICOLON>${_corpus}/linear_64_t16_relu.l0$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--emit-l0-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/linear_csp.result.l0
            -DEXPECT_CODE=0
            -DMUST_MATCH=inputs.from.*linear_64_t16_relu.l0.*replays.to.L-B.s.values.*wrote.*every.operand
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # L-T1 from the program (step 3): the program's credits, timed per process.
    add_test(NAME kpu_run_csp_block_sequential
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/lu_64_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--level$<SEMICOLON>block-sequential
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-T1..makespan.*L3....peak.*of.128.*block-sequential.+within.bound.*OK
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # Values from an L0 file: the corpus's matmul inputs.
    add_test(NAME kpu_run_csp_inputs_from_l0
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--inputs$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.l0$<SEMICOLON>--level$<SEMICOLON>behavioral
            -DEXPECT_CODE=0
            -DMUST_MATCH=values:.from.*matmul_48x48x48_t16.l0.*OK
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # `all` runs what can run and says why the rest did not.
    # A sweep (#285): the same program over two deployments. L-CA runs on S1 and is skipped on T4
    # (its mesh placement distributes), each run is named by its deployment's digest, and L-B
    # agrees bit for bit across them.
    add_test(NAME kpu_run_csp_sweep
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_t4.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=sweep....2.deployments.*deployment.1.of.2:.*kpu_s1.json.*digest.*run.id.L-CA.prog:.*deploy:.*cycle-accurate.+within.bound.*deployment.2.of.2:.*kpu_t4.json.*L-CA..skipped:.*sweep.*agree.*kpu_s1.json.*skipped.*agree.*kpu_t4.json.*bit.for.bit,.on.every.deployment.*OK:.every.level.that.ran,.on.every.deployment
            -DMUST_NOT_MATCH=FAILED
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # What records one run is refused in a sweep, by name...
    add_test(NAME kpu_run_csp_sweep_refuses_one_run_records
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_t4.json$<SEMICOLON>--tflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/sweep.tflow
            -DEXPECT_CODE=2
            -DMUST_MATCH=--tflow.records.one.run,.and.2.deployments.make.a.sweep
            -DMUST_NOT_MATCH=values.vs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # The reuse and bubble report at L-T1 and at L-CA (#425): L-CA's read from its protocol events,
    # with the same reuse as L-T1's, and a cause for every bubble.
    add_test(NAME kpu_run_csp_bubbles_lca
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--bubbles
            -DEXPECT_CODE=0
            -DMUST_MATCH=bubbles..27.calls.*L-T1,.uncalibrated.*B..loads.9,.moves.27,.feeds.27.*bubbles..27.calls.*L-CA,.uncalibrated.*BlockMover.lanes.busy.*B..loads.9,.moves.27,.feeds.27.*OK:.every.level
            -DMUST_NOT_MATCH=matched.no.action
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # ...as is --bubbles in a sweep that makes no L-T1 or L-CA run...
    add_test(NAME kpu_run_csp_sweep_bubbles_needs_lt1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_t4.json$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--bubbles
            -DEXPECT_CODE=2
            -DMUST_MATCH=--bubbles.reads.the.L-T1.or.L-CA.run,.which.a.sweep.at.--level.behavioral.does.not.make
            -DMUST_NOT_MATCH=values.vs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # ...and an L0 trace, which runs at L-B on one deployment, refuses a repeated --deploy rather
    # than reading the first.
    add_test(NAME kpu_run_l0_refuses_sweep
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.l0$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_t4.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=a.repeated.--deploy.is.a.sweep
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # The Combiner's integer epilogue (#427), from a deployment file: a requantized linear, add(b[j]),
    # scale and relu on the Combiner, b in int32, at every level, under weight-stationary.
    add_test(NAME csp_gen_linear_requant
        COMMAND $<TARGET_FILE:csp-gen> --algo linear --size 64 --tile 16 --l3 12 --dtype int8 --requant 3,9
                --place combiner --dataflow ws -o ${CMAKE_CURRENT_BINARY_DIR}/linear_requant.csp)
    add_test(NAME kpu_run_csp_linear_requant
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/linear_requant.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=weight-.or.input-stationary.*deferred.to.v0.11.0.*#395
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # A fixture, not DEPENDS: `ctest -R kpu_run_csp_linear_requant` alone must still generate it.
    set_tests_properties(csp_gen_linear_requant PROPERTIES FIXTURES_SETUP linear_requant_csp)
    set_tests_properties(kpu_run_csp_linear_requant PROPERTIES FIXTURES_REQUIRED linear_requant_csp)
    # Calibration (#458): timing answers to L-CA, so kpu-run reports L-T1's makespan against L-CA's
    # on every run that has both. Report only: recorded here on reference programs, not held to a
    # tolerance until the cycle-accurate tile (#401) settles L-CA's fabric timing.
    foreach(_cal matmul_48x48x48_t16 linear_64_t16_relu)
        add_test(NAME kpu_run_calibration_${_cal}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${_corpus}/${_cal}.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--level$<SEMICOLON>all
                -DEXPECT_CODE=0
                -DMUST_MATCH=calibration..L-T1./.L-CA.makespan.[0-9]+[.][0-9]+.*reported,.not.held.to.a.tolerance
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_calibration_${_cal} PROPERTIES LABELS "program;driver;csp;calibration")
    endforeach()
    # A per-channel scale (#427): synthesized multipliers and shifts keep the scale's domains
    # (#457; driver::operand_roles), so the program runs at every level with no --inputs. A shift
    # outside 0..62, given explicitly, is still refused (test_csp_requant: "refuses bad values").
    add_test(NAME csp_gen_linear_requant_channels
        COMMAND $<TARGET_FILE:csp-gen> --algo linear --size 64 --tile 16 --l3 14 --dtype int8 --requant 3,9
                --requant-channels --place combiner -o ${CMAKE_CURRENT_BINARY_DIR}/linear_requant_channels.csp)
    add_test(NAME kpu_run_csp_requant_channels_synthesized
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/linear_requant_channels.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run:.*L0.trace..[0-9]+.ops..replays.to.L-B.s.values
            -DMUST_NOT_MATCH=outside.0..62
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(csp_gen_linear_requant_channels PROPERTIES FIXTURES_SETUP linear_requant_channels_csp)
    set_tests_properties(kpu_run_csp_requant_channels_synthesized PROPERTIES FIXTURES_REQUIRED linear_requant_channels_csp)
    add_test(NAME kpu_run_csp_lu_skips_lca
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/lu_64_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run:.*laswp.*L0.trace..[0-9]+.ops..replays.to.L-B.s.values
            -DMUST_NOT_MATCH=FAILED
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # A CSP program runs translated onto csp 2 (the one-format migration's M3d-2a), on a mesh deck: an int8 matmul at
    # every level, its run directory whole and its records held to the invariants; a plain deck, or none, refused
    # with the mesh deck to use; the L0 trace it writes runs as an L0 program; a program L-CA does not model yet (the
    # LU's laswp) runs at L-B and L-T1, and its run directory says why L-CA did not run.
    set(_s1m ${_deploy}/kpu_dmm_1x1_s1.json)
    add_test(NAME kpu_run_csp_int8_every_level
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/tilecmd/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8
            -DEXPECT_CODE=0
            -DMUST_MATCH=translated.onto.csp.2.*L-CA..[0-9.]+.ns.*every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s.*replays.to.L-B.s.values.*operational.laws.hold
            -DMUST_NOT_MATCH=FAILED|not.run
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_csp_int8_every_level PROPERTIES FIXTURES_SETUP csp_int8_run LABELS "program;driver;csp;dmm")
    if(KPU_PYTHON3)
        add_test(NAME kpu_run_csp_int8_run_dir_check
            COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8 --status ok)
        add_test(NAME mflow_check_csp_int8
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8/mem.mflow)
        add_test(NAME dflow_mesh_check_csp_int8
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_mesh_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8/dflow
                    --structure ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8/structure.json)
        add_test(NAME tflow_check_csp_int8
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/tflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8/tflow)
        # Its record has calls that stream A and B at once (two streamers, kpu_s1's machine): TF7's version-7 rule.
        add_test(NAME tflow_check_v7_selftest_csp_int8
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8/tflow TflowCheckV7SelfTest)
        set_tests_properties(kpu_run_csp_int8_run_dir_check mflow_check_csp_int8 dflow_mesh_check_csp_int8
                             tflow_check_csp_int8 tflow_check_v7_selftest_csp_int8 PROPERTIES
                             FIXTURES_REQUIRED csp_int8_run LABELS "program;driver;csp;dmm;memory")
        add_test(NAME kpu_run_csp_lu_run_dir
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${_corpus}/lu_64_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_lu
                -DEXPECT_CODE=0
                -DMUST_MATCH=L-CA..not.run
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        add_test(NAME kpu_run_csp_lu_run_dir_check
            COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_lu --status ok)
        add_test(NAME tflow_check_csp_lu
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/tflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_lu/tflow)
        set_tests_properties(tflow_check_csp_lu PROPERTIES FIXTURES_REQUIRED csp_lu_run LABELS "program;driver;csp;dmm")
        set_tests_properties(kpu_run_csp_lu_run_dir PROPERTIES FIXTURES_SETUP csp_lu_run LABELS "program;driver;csp;dmm")
        set_tests_properties(kpu_run_csp_lu_run_dir_check PROPERTIES FIXTURES_REQUIRED csp_lu_run LABELS "program;driver;csp;dmm")
    endif()
    add_test(NAME kpu_run_dcsp_unknown_number_system
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/unknown_type.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=.typo..is.not.a.registered.number.system
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_needs_a_mesh_deck
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=kpu_s1.json.is.a..single..deployment.*1x1.mesh.*kpu_dmm_1x1_s1.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_needs_a_deployment
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_nodeck
            -DEXPECT_CODE=2
            -DMUST_MATCH=a.CSP.program.needs.--deploy.*kpu_dmm_1x1_s1.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emit_trace
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_matmul.l0$<SEMICOLON>--emit-l0-kernel$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_matmul_kernel.l0
            -DEXPECT_CODE=0
            -DMUST_MATCH=wrote.*csp2_matmul.l0.*inputs.inline.*wrote.*csp2_matmul_kernel.l0.*structure.only
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emitted_trace_runs
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_matmul.l0
            -DEXPECT_CODE=0
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # Each L0 output its own file, and none inside the run directory's bundles, checked before anything is written
    # (local review of M3d-2a).
    add_test(NAME kpu_run_csp_emit_outputs_are_distinct
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_same.l0$<SEMICOLON>--emit-l0-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_same.l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-l0.and.--emit-l0-result.name.the.same.file
            -DMUST_NOT_MATCH=wrote
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emit_outside_the_run_dir_bundles
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_in$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_in/tflow/x.l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-l0.*names.a.file.inside.the.run.directory.s.tflow.bundle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emit_is_not_the_summary
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_sum$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_sum/summary.txt
            -DEXPECT_CODE=2
            -DMUST_MATCH=summary.txt.and.--emit-l0.name.the.same.file|--emit-l0.and.the.run.directory.s.summary.txt.name.the.same.file
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # A write whose last bytes fail to flush is the write's failure (/dev/full: every write fails, "no space").
    if(EXISTS /dev/full)
        add_test(NAME kpu_run_csp_emit_reports_a_failed_flush
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/tilecmd/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--emit-l0-result$<SEMICOLON>/dev/full
                -DEXPECT_CODE=2
                -DMUST_MATCH=cannot.write.*/dev/full
                -DMUST_NOT_MATCH=wrote
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    endif()
    set_tests_properties(kpu_run_csp_emit_trace PROPERTIES FIXTURES_SETUP csp2_emitted_trace)
    set_tests_properties(kpu_run_csp_emitted_trace_runs PROPERTIES FIXTURES_REQUIRED csp2_emitted_trace)
    # ...and a level named explicitly that cannot run is a usage error, with the reason.
    add_test(NAME kpu_run_csp_refuses_lca_on_t4
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_t4.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate
            -DEXPECT_CODE=2
            -DMUST_MATCH=cycle-accurate:.*a.program.bound.to.a.mesh.distributes
            -DMUST_NOT_MATCH=values.vs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # Stepping and the timeline from the program (step 4c): L-T1 replays its records with
    # lane and L3-slot occupancy; L-B applies one action per step and stops at the limit, naming
    # the process, the move, the residency and the source position (domain-flow step 1); the
    # timeline is one event per leg. Each refuses a run that lacks the level it reads.
    add_test(NAME kpu_run_csp_step_lt1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/linear_64_t16_relu.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--level$<SEMICOLON>block-sequential$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>20
            -DEXPECT_CODE=0
            -DMUST_MATCH=stepping.L-T1:.*records.*@0.+action.0.LOAD.*dma.lane.0.*L3.[0-9]+/128.*RELEASE.*stopped.after.20.of.*OK
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    add_test(NAME kpu_run_csp_step_lb
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/linear_64_t16_relu.csp$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>12
            -DEXPECT_CODE=0
            -DMUST_MATCH=stepping.L-B:.*actions.*each.applied.*LOAD.B.0,0.*dma.dram->l3..r0.opens....line.9..j=0/4.*LOAD.A.0,0.*line.11..j=0/4.i=0/4.*FEED.A.0,0...str.l2->cf.*line.13..j=0/4.i=0/4.k=0/4.*fabric.1.*stopped.after.12.of
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # L-CA (#285): one cycle per step, its protocol events named by the program's tiles, and the
    # transfers in flight per process.
    add_test(NAME kpu_run_csp_step_lca
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>8
            -DEXPECT_CODE=0
            -DMUST_MATCH=stepping.L-CA:.*cycles.at.which.something.happened.*@[0-9]+.+event.*DMA_LOAD_START.+DMA.*[AB].[0-9],[0-9].*.dma.[0-9].*stopped.after.8.of.*OK
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    add_test(NAME kpu_run_csp_timeline
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--level$<SEMICOLON>block-sequential$<SEMICOLON>--timeline$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp_matmul_timeline.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=wrote.*csp_matmul_timeline.json.*events,.one.per.leg,.from.L-T1
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    add_test(NAME kpu_run_csp_timeline_needs_lt1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--timeline$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/should_not_exist_csp.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--timeline.records.the.L-T1.run
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # The domain-flow record (domain-flow-debugger step 2, #363): the oracle's own L-B run, one
    # step per action. A bundle for every CSP corpus program and the retain/inherit chains, each
    # checked against the plan's invariants; a cut bundle; the reference run (matmul 512^3 in
    # 64-tiles at L3 17, plan Q6); and the checker's self-test, which must fail every invariant.
    # Each bundle's writer is a CTest fixture of its checkers, so a checker run alone writes a fresh
    # bundle first, and is skipped if writing failed (DEPENDS only orders tests).
    if(KPU_PYTHON3)
        set(_dflow_check ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py)
        set(_dflow_tests "")
        foreach(_p matmul_48x48x48_t16 linear_64_t16_relu lu_64_t16)
            # linear records every tile's values (step 4) and the L-T1 overlay (step 5), so the
            # self-test's bundle carries both; the others are L-B only (no overlay).
            set(_vals --level behavioral)
            if(_p STREQUAL "linear_64_t16_relu")
                set(_vals --level block-sequential --deploy ${_deploy}/kpu_s1.json --dflow-values all)
            endif()
            add_test(NAME kpu_run_csp_dflow_${_p}
                COMMAND run --program ${_corpus}/${_p}.csp
                        --dflow ${CMAKE_CURRENT_BINARY_DIR}/csp_${_p}.dflow ${_vals})
            add_test(NAME dflow_check_${_p}
                COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_${_p}.dflow)
            set_tests_properties(kpu_run_csp_dflow_${_p} PROPERTIES FIXTURES_SETUP dflow_${_p})
            set_tests_properties(dflow_check_${_p} PROPERTIES FIXTURES_REQUIRED dflow_${_p})
            list(APPEND _dflow_tests kpu_run_csp_dflow_${_p} dflow_check_${_p})
        endforeach()
        # A typed program (#394 step 3): int8 A and B, an int32 bias row and C, every tile's
        # values and the L-T1 overlay; the payload holds each operand at its own width.
        add_test(NAME kpu_run_csp_dflow_matmul_int8
            COMMAND run --program ${_csp}/matmul_int8_16_t4_bias_row.csp --deploy ${_deploy}/kpu_s1.json
                    --level block-sequential --dflow-values all
                    --dflow ${CMAKE_CURRENT_BINARY_DIR}/csp_matmul_int8.dflow)
        add_test(NAME dflow_check_matmul_int8
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_matmul_int8.dflow)
        set_tests_properties(kpu_run_csp_dflow_matmul_int8 PROPERTIES FIXTURES_SETUP dflow_matmul_int8)
        set_tests_properties(dflow_check_matmul_int8 PROPERTIES FIXTURES_REQUIRED dflow_matmul_int8)
        list(APPEND _dflow_tests kpu_run_csp_dflow_matmul_int8 dflow_check_matmul_int8)
        foreach(_p matmul_relu_retain_32_t16 bias_inherit_32_t16)
            add_test(NAME kpu_run_csp_dflow_${_p}
                COMMAND run --program ${_csp}/${_p}.csp --deploy ${_deploy}/kpu_s1.json --level behavioral
                        --dflow ${CMAKE_CURRENT_BINARY_DIR}/csp_${_p}.dflow)
            add_test(NAME dflow_check_${_p}
                COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_${_p}.dflow)
            set_tests_properties(kpu_run_csp_dflow_${_p} PROPERTIES FIXTURES_SETUP dflow_${_p})
            set_tests_properties(dflow_check_${_p} PROPERTIES FIXTURES_REQUIRED dflow_${_p})
            list(APPEND _dflow_tests kpu_run_csp_dflow_${_p} dflow_check_${_p})
        endforeach()
        add_test(NAME kpu_run_csp_dflow_cut
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--dflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp_cut.dflow$<SEMICOLON>--dflow-limit$<SEMICOLON>50
                -DEXPECT_CODE=0
                -DMUST_MATCH=wrote.*csp_cut.dflow.*50.of.306.steps.*steps.cut.at.--dflow-limit
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
        )
        add_test(NAME dflow_check_cut
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_cut.dflow)
        set_tests_properties(kpu_run_csp_dflow_cut PROPERTIES FIXTURES_SETUP dflow_cut)
        set_tests_properties(dflow_check_cut PROPERTIES FIXTURES_REQUIRED dflow_cut)
        add_test(NAME csp_gen_dflow_reference
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 512 --tile 64 --l3 17
                    -o ${CMAKE_CURRENT_BINARY_DIR}/dflow_reference.csp)
        add_test(NAME kpu_run_csp_dflow_reference
            COMMAND run --program ${CMAKE_CURRENT_BINARY_DIR}/dflow_reference.csp
                    --deploy ${_deploy}/kpu_s1.json --level block-sequential
                    --dflow ${CMAKE_CURRENT_BINARY_DIR}/csp_reference.dflow
                    --dflow-values C[2,3],A[2,0],B[0,3])
        set_tests_properties(csp_gen_dflow_reference PROPERTIES FIXTURES_SETUP dflow_reference_csp)
        set_tests_properties(kpu_run_csp_dflow_reference PROPERTIES
            FIXTURES_REQUIRED dflow_reference_csp FIXTURES_SETUP dflow_reference)
        add_test(NAME dflow_check_reference
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_reference.dflow)
        set_tests_properties(dflow_check_reference PROPERTIES FIXTURES_REQUIRED dflow_reference)
        # L2 staging (l2-reuse-and-fabric-pipeline-view.md step 3): kpu-csp-gen --stage-a, recorded
        # with its L-T1 overlay and checked (S1-S4), and read by the viewer.
        add_test(NAME csp_gen_dflow_staged
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 256 --tile 64 --l3 17 --stage-a
                    -o ${CMAKE_CURRENT_BINARY_DIR}/dflow_staged.csp)
        add_test(NAME kpu_run_csp_dflow_staged
            COMMAND run --program ${CMAKE_CURRENT_BINARY_DIR}/dflow_staged.csp
                    --deploy ${_deploy}/kpu_s1.json --level block-sequential
                    --dflow ${CMAKE_CURRENT_BINARY_DIR}/csp_staged.dflow
                    --dflow-values A[1,0],A[1,2],C[1,1]
                    --tflow ${CMAKE_CURRENT_BINARY_DIR}/csp_staged.tflow)
        add_test(NAME dflow_check_staged
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_staged.dflow)
        # Its tile-flow record (version 6, step 4): the staged L2 copies and the fabric's chains,
        # checked (TF13, TF14), self-tested, and read by the tile-flow viewer.
        add_test(NAME tflow_check_staged
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${KPU_V6}/csp_staged.tflow)
        add_test(NAME tflow_check_v6_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check_v6.py
                    ${KPU_V6}/csp_staged.tflow)
        add_test(NAME tileflow_viewer_staged
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_viewer.py
                    ${KPU_V6}/csp_staged.tflow)
        set_tests_properties(tflow_check_staged tflow_check_v6_selftest tileflow_viewer_staged
            PROPERTIES FIXTURES_REQUIRED dflow_staged)
        set_tests_properties(csp_gen_dflow_staged PROPERTIES FIXTURES_SETUP dflow_staged_csp)
        set_tests_properties(kpu_run_csp_dflow_staged PROPERTIES
            FIXTURES_REQUIRED dflow_staged_csp FIXTURES_SETUP dflow_staged)
        set_tests_properties(dflow_check_staged PROPERTIES FIXTURES_REQUIRED dflow_staged)
        # Synthesized inputs keep a per-channel scale's domains (#457): kpu-csp-gen writes an int8
        # matmul with scale(qm[j], qs[j]), and kpu-run runs it at every level with no --inputs.
        add_test(NAME csp_gen_requant_channels
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 64 --tile 16 --dtype int8 --requant 3,8
                    --requant-channels --target ${_deploy}/kpu_s1_combiner.json
                    -o ${CMAKE_CURRENT_BINARY_DIR}/requant_channels.csp)
        set_tests_properties(csp_gen_requant_channels PROPERTIES FIXTURES_SETUP requant_channels_csp)
        add_test(NAME kpu_run_requant_channels_synthesized
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/requant_channels.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1_combiner.json$<SEMICOLON>--level$<SEMICOLON>all
                -DEXPECT_CODE=0
                -DMUST_MATCH=cycle-accurate.*within.bound
                -DMUST_NOT_MATCH=outside.0..62
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_requant_channels_synthesized PROPERTIES FIXTURES_REQUIRED requant_channels_csp)
        # An L2 accumulator (#455): kpu-csp-gen --dataflow ws --init bias writes `acc C[:, j] in l2
        # init D[:, j]`, recorded at L-T1 (its .dflow and .tflow), checked (S5, TF13 for a partial),
        # and each rule broken on purpose in a copy.
        add_test(NAME csp_gen_dflow_l2acc
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 64 --tile 16 --l3 16 --dataflow ws --init bias
                    --target ${_deploy}/kpu_s1_combiner.json -o ${CMAKE_CURRENT_BINARY_DIR}/dflow_l2acc.csp)
        add_test(NAME kpu_run_csp_dflow_l2acc
            COMMAND run --program ${CMAKE_CURRENT_BINARY_DIR}/dflow_l2acc.csp
                    --deploy ${_deploy}/kpu_s1_combiner.json --level block-sequential
                    --dflow ${CMAKE_CURRENT_BINARY_DIR}/csp_l2acc.dflow
                    --tflow ${CMAKE_CURRENT_BINARY_DIR}/csp_l2acc.tflow)
        add_test(NAME dflow_check_l2acc
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_l2acc.dflow)
        add_test(NAME tflow_check_l2acc
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${KPU_V6}/csp_l2acc.tflow)
        add_test(NAME l2acc_checks_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_l2acc_checks.py
                    ${KPU_V6}/csp_l2acc.dflow ${KPU_V6}/csp_l2acc.tflow)
        set_tests_properties(csp_gen_dflow_l2acc PROPERTIES FIXTURES_SETUP dflow_l2acc_csp)
        # The timed levels' own records (#402, version 6.2): L-T1's and L-CA's events with their
        # cycles, L2 and the accumulator by slot. The L2 accumulator's program at both levels, the
        # fused linear at both, and LU at L-T1 (L-CA does not run getrf), each checked.
        add_test(NAME kpu_run_csp_dflow_timed_l2acc
            COMMAND run --program ${CMAKE_CURRENT_BINARY_DIR}/dflow_l2acc.csp
                    --deploy ${_deploy}/kpu_s1_combiner.json --level all
                    --dflow-lt1 ${CMAKE_CURRENT_BINARY_DIR}/timed_l2acc_lt1.dflow
                    --dflow-lca ${CMAKE_CURRENT_BINARY_DIR}/timed_l2acc_lca.dflow)
        set_tests_properties(kpu_run_csp_dflow_timed_l2acc PROPERTIES
            FIXTURES_REQUIRED dflow_l2acc_csp FIXTURES_SETUP dflow_timed_l2acc)
        add_test(NAME kpu_run_csp_dflow_timed_linear
            COMMAND run --program ${_corpus}/linear_64_t16_relu.csp --deploy ${_deploy}/kpu_s1.json --level all
                    --dflow-lt1 ${CMAKE_CURRENT_BINARY_DIR}/timed_linear_lt1.dflow
                    --dflow-lca ${CMAKE_CURRENT_BINARY_DIR}/timed_linear_lca.dflow)
        set_tests_properties(kpu_run_csp_dflow_timed_linear PROPERTIES FIXTURES_SETUP dflow_timed_linear)
        add_test(NAME kpu_run_csp_dflow_timed_lu
            COMMAND run --program ${_corpus}/lu_64_t16.csp --deploy ${_deploy}/kpu_s1.json --level block-sequential
                    --dflow-lt1 ${CMAKE_CURRENT_BINARY_DIR}/timed_lu_lt1.dflow)
        set_tests_properties(kpu_run_csp_dflow_timed_lu PROPERTIES FIXTURES_SETUP dflow_timed_lu)
        foreach(_t l2acc_lt1 l2acc_lca linear_lt1 linear_lca lu_lt1)
            add_test(NAME dflow_check_timed_${_t}
                COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/timed_${_t}.dflow)
        endforeach()
        set_tests_properties(dflow_check_timed_l2acc_lt1 dflow_check_timed_l2acc_lca PROPERTIES
            FIXTURES_REQUIRED dflow_timed_l2acc)
        set_tests_properties(dflow_check_timed_linear_lt1 dflow_check_timed_linear_lca PROPERTIES
            FIXTURES_REQUIRED dflow_timed_linear)
        set_tests_properties(dflow_check_timed_lu_lt1 PROPERTIES FIXTURES_REQUIRED dflow_timed_lu)
        # dflow_diff.py (#402): two records joined event by event. The RTL sample under the names
        # A, B and C, whose program L-CA runs, against L-CA's record of that program (the done-when:
        # they join, and the diff names the first divergence); and L-T1's against L-CA's.
        add_test(NAME dflow_rtl_sample_abc
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_rtl_sample.py --names A,B,C
                    --program-out ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_abc.csp
                    -o ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_abc.dflow)
        set_tests_properties(dflow_rtl_sample_abc PROPERTIES FIXTURES_SETUP dflow_rtl_sample_abc)
        add_test(NAME kpu_run_csp_dflow_timed_sample
            COMMAND run --program ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_abc.csp --deploy ${_deploy}/kpu_s1.json
                    --level all --dflow-lca ${CMAKE_CURRENT_BINARY_DIR}/timed_sample_lca.dflow)
        set_tests_properties(kpu_run_csp_dflow_timed_sample PROPERTIES
            FIXTURES_REQUIRED dflow_rtl_sample_abc FIXTURES_SETUP dflow_timed_sample)
        add_test(NAME dflow_diff_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_diff.py
                    ${KPU_V6}/timed_linear_lt1.dflow
                    ${KPU_V6}/timed_linear_lca.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_abc.dflow
                    ${KPU_V6}/timed_sample_lca.dflow
                    ${KPU_V6}/csp_matmul_48x48x48_t16.dflow)
        set_tests_properties(dflow_diff_selftest PROPERTIES FIXTURES_REQUIRED
            "dflow_timed_linear;dflow_rtl_sample_abc;dflow_timed_sample;dflow_matmul_48x48x48_t16"
            LABELS "program;csp;domainflow")
        # The resource-occupancy viewer (#390): L-CA's and L-T1's records of the L2 accumulator's
        # program, overlaid, and the RTL sample; an L-B record (no time) is refused.
        add_test(NAME occupancy_viewer
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/occupancy/test_viewer.py
                    ${KPU_V6}/timed_l2acc_lca.dflow
                    ${KPU_V6}/timed_l2acc_lt1.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_addressed.dflow
                    --lb ${KPU_V6}/csp_matmul_48x48x48_t16.dflow
                    --ambiguous ${KPU_V6}/timed_sample_lca.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_abc.dflow)
        set_tests_properties(occupancy_viewer PROPERTIES FIXTURES_REQUIRED
            "dflow_timed_l2acc;dflow_rtl_sample;dflow_rtl_sample_addressed;dflow_matmul_48x48x48_t16;dflow_timed_sample;dflow_rtl_sample_abc"
            LABELS "program;csp;domainflow;viewer")
        # And on a mesh program's record (.dflow version 7, the 2x2 matmul's dflow/; the one-format migration's
        # M3d-1): lanes on the run's blocks, each node's slots, holdings from the events' slots.
        add_test(NAME occupancy_viewer_v7
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/occupancy/test_viewer_v7.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/dflow ${KPU_V6}/timed_l2acc_lca.dflow)
        set_tests_properties(occupancy_viewer_v7 PROPERTIES FIXTURES_REQUIRED "dcsp_p1_tflow;dflow_timed_l2acc"
            LABELS "program;csp;domainflow;viewer;dmm")
        # A standalone tile (#473): operands the host placed in L3 (inherit), a result kept there
        # (retain), nothing through DRAM. Its L-B and L-T1 records pass with DRAM not modelled, and a
        # LOAD written for the host's placement is refused by E5, pointing to INHERIT.
        add_test(NAME kpu_run_csp_dflow_standalone
            COMMAND run --program ${_csp}/standalone_tile_8_t4.csp --deploy ${_deploy}/kpu_s1.json
                    --level block-sequential --dflow ${CMAKE_CURRENT_BINARY_DIR}/standalone_lb.dflow
                    --dflow-lt1 ${CMAKE_CURRENT_BINARY_DIR}/standalone_lt1.dflow)
        set_tests_properties(kpu_run_csp_dflow_standalone PROPERTIES FIXTURES_SETUP dflow_standalone)
        add_test(NAME dflow_standalone_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_standalone.py
                    ${KPU_V6}/standalone_lb.dflow
                    ${KPU_V6}/standalone_lt1.dflow
                    ${KPU_V6}/timed_linear_lt1.dflow)
        set_tests_properties(dflow_standalone_selftest PROPERTIES
            FIXTURES_REQUIRED "dflow_standalone;dflow_timed_linear" LABELS "program;csp;domainflow")
        # A timed record needs its level: --dflow-lca without L-CA is refused by name.
        add_test(NAME kpu_run_csp_dflow_timed_needs_its_level
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/linear_64_t16_relu.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--dflow-lca$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/timed_refused.dflow
            -DEXPECT_CODE=2
            -DMUST_MATCH=--dflow-lca:.L-CA.did.not.run
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_csp_dflow_l2acc PROPERTIES
            FIXTURES_REQUIRED dflow_l2acc_csp FIXTURES_SETUP dflow_l2acc)
        # The viewers on it (#456): the domain-flow and tile-flow pages in a headless browser (skipped
        # without Playwright), showing the partials and their merges for what they are.
        add_test(NAME l2acc_views
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/test_l2acc_views.py
                    ${KPU_V6}/csp_l2acc.dflow ${KPU_V6}/csp_l2acc.tflow)
        set_tests_properties(dflow_check_l2acc tflow_check_l2acc l2acc_checks_selftest l2acc_views
            PROPERTIES FIXTURES_REQUIRED dflow_l2acc)
        add_test(NAME dflow_check_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_check.py
                    ${KPU_V6}/csp_linear_64_t16_relu.dflow
                    ${KPU_V6}/csp_staged.dflow)
        set_tests_properties(dflow_check_selftest PROPERTIES FIXTURES_REQUIRED "dflow_linear_64_t16_relu;dflow_staged")
        # The L-T1 overlay's slot waits (step 5): a stream that reuses its slots early.
        add_test(NAME kpu_run_csp_dflow_streamed
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/dflow/streamed_lowest.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--level$<SEMICOLON>block-sequential$<SEMICOLON>--dflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp_streamed.dflow$<SEMICOLON>--dflow-values$<SEMICOLON>C[0,0]
                -DEXPECT_CODE=0
                -DMUST_MATCH=wrote.*csp_streamed.dflow.*L-T1.overlay.*slot-bound.14..704.cycles
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
        )
        set_tests_properties(kpu_run_csp_dflow_streamed PROPERTIES FIXTURES_SETUP dflow_streamed)
        add_test(NAME dflow_check_streamed
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_streamed.dflow)
        set_tests_properties(dflow_check_streamed PROPERTIES FIXTURES_REQUIRED dflow_streamed)
        # A value selection that names no operand is refused, and writes nothing.
        add_test(NAME kpu_run_csp_dflow_values_refuses
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--dflow$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/should_not_exist.dflow$<SEMICOLON>--dflow-values$<SEMICOLON>Q[0,0]
                -DEXPECT_CODE=2
                -DMUST_MATCH=--dflow-values:.Q.0,0..names.no.declared.operand
                -DMUST_NOT_MATCH=wrote
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
        )
        # The shared record, version 6 (docs/plans/shared-tile-flow-record.md, #386): the hand-written
        # RTL-level sample (L2, accumulator and L1 geometry, a cycle column, progress events, credits
        # and tokens, int8 and int32 values with expected values, a lower-triangular operand), checked
        # (G1, T1, E1-E5, X1-X3), its result printed as CI compares it, and the version-6 self-test on
        # the sample and on an L-B record kpu-run wrote.
        add_test(NAME dflow_rtl_sample
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_rtl_sample.py
                    -o ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample.dflow)
        set_tests_properties(dflow_rtl_sample PROPERTIES FIXTURES_SETUP dflow_rtl_sample)
        # Version 6.1 (#398): the RTL's acc -> l3 store and its word-addressed L3.
        add_test(NAME dflow_rtl_sample_addressed
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_rtl_sample.py --addressed
                    -o ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_addressed.dflow)
        set_tests_properties(dflow_rtl_sample_addressed PROPERTIES FIXTURES_SETUP dflow_rtl_sample_addressed)
        add_test(NAME dflow_check_rtl_sample_addressed
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_addressed.dflow)
        set_tests_properties(dflow_check_rtl_sample_addressed PROPERTIES FIXTURES_REQUIRED dflow_rtl_sample_addressed)
        add_test(NAME dflow_check_rtl_sample
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample.dflow)
        add_test(NAME dflow_result_rtl_sample
            COMMAND ${KPU_PYTHON3} ${_dflow_check} --result ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample.dflow)
        set_tests_properties(dflow_result_rtl_sample PROPERTIES PASS_REGULAR_EXPRESSION "\"cycles\": [0-9]+")
        add_test(NAME dflow_check_v6_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_check_v6.py
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample.dflow
                    ${KPU_V6}/csp_matmul_48x48x48_t16.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_addressed.dflow
                    ${KPU_V6}/timed_l2acc_lca.dflow)
        set_tests_properties(dflow_check_rtl_sample dflow_result_rtl_sample PROPERTIES FIXTURES_REQUIRED dflow_rtl_sample)
        set_tests_properties(dflow_check_v6_selftest PROPERTIES FIXTURES_REQUIRED
            "dflow_rtl_sample;dflow_matmul_48x48x48_t16;dflow_rtl_sample_addressed;dflow_timed_l2acc")
        # The viewer (step 3): pack each bundle, refuse a non-bundle, and run the page's data layer
        # in Node on the reference run, a retain chain, LU, a cut bundle and the RTL sample.
        # The playback speeds, slowest one step per second, in a headless browser (skipped without
        # Playwright).
        add_test(NAME domainflow_playback
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/domainflow/test_playback.py
                    ${KPU_V6}/csp_reference.dflow)
        set_tests_properties(domainflow_playback PROPERTIES FIXTURES_REQUIRED dflow_reference
            LABELS "program;csp;domainflow")
        add_test(NAME domainflow_viewer
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/domainflow/test_viewer.py
                    ${KPU_V6}/csp_reference.dflow
                    ${KPU_V6}/csp_matmul_relu_retain_32_t16.dflow
                    ${KPU_V6}/csp_lu_64_t16.dflow
                    ${KPU_V6}/csp_cut.dflow
                    ${KPU_V6}/csp_linear_64_t16_relu.dflow
                    ${KPU_V6}/csp_streamed.dflow
                    ${KPU_V6}/csp_staged.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_addressed.dflow
                    ${KPU_V6}/csp_l2acc.dflow
                    ${KPU_V6}/timed_l2acc_lca.dflow)
        set_tests_properties(domainflow_viewer PROPERTIES FIXTURES_REQUIRED
            "dflow_reference;dflow_matmul_relu_retain_32_t16;dflow_lu_64_t16;dflow_cut;dflow_linear_64_t16_relu;dflow_streamed;dflow_staged;dflow_rtl_sample;dflow_rtl_sample_addressed;dflow_l2acc;dflow_timed_l2acc")
        set_tests_properties(${_dflow_tests} kpu_run_csp_dflow_cut dflow_check_cut csp_gen_dflow_reference
            csp_gen_requant_channels kpu_run_requant_channels_synthesized
            csp_gen_dflow_l2acc kpu_run_csp_dflow_l2acc dflow_check_l2acc tflow_check_l2acc l2acc_checks_selftest l2acc_views
            kpu_run_csp_dflow_reference dflow_check_reference dflow_check_selftest domainflow_viewer
            kpu_run_csp_dflow_values_refuses kpu_run_csp_dflow_streamed dflow_check_streamed
            csp_gen_dflow_staged kpu_run_csp_dflow_staged dflow_check_staged
            tflow_check_staged tflow_check_v6_selftest tileflow_viewer_staged
            dflow_rtl_sample dflow_check_rtl_sample dflow_result_rtl_sample dflow_check_v6_selftest
            dflow_rtl_sample_addressed dflow_check_rtl_sample_addressed
            PROPERTIES LABELS "program;domainflow;csp")
    endif()
    # One program on both sides (#397): kpu-run lowers a CSP program to the RTL's tile command
    # stream, with the inputs and L-B's results, and the reference executor runs it: the slot
    # protocol holds and the results are L-B's.
    if(KPU_PYTHON3)
        add_test(NAME kpu_run_tile_commands
            COMMAND run --program ${CMAKE_SOURCE_DIR}/tests/program/tilecmd/matmul_int8_8_t4.csp
                    --level behavioral --tile-commands ${CMAKE_CURRENT_BINARY_DIR}/mm8_tile_cmds.json)
        set_tests_properties(kpu_run_tile_commands PROPERTIES FIXTURES_SETUP tile_cmds_mm8)
        add_test(NAME tile_cmds_run_mm8
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/tile_cmds_run.py
                    ${CMAKE_CURRENT_BINARY_DIR}/mm8_tile_cmds.json)
        add_test(NAME tile_cmds_run_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tile_cmds_run.py
                    ${CMAKE_CURRENT_BINARY_DIR}/mm8_tile_cmds.json)
        set_tests_properties(tile_cmds_run_mm8 tile_cmds_run_selftest PROPERTIES FIXTURES_REQUIRED tile_cmds_mm8)
        # Two accumulators held at once: each its own slot, held until its STORE.
        add_test(NAME kpu_run_tile_commands_nested
            COMMAND run --program ${CMAKE_SOURCE_DIR}/tests/program/tilecmd/matmul_int8_nested_acc.csp
                    --level behavioral --tile-commands ${CMAKE_CURRENT_BINARY_DIR}/nested_tile_cmds.json)
        set_tests_properties(kpu_run_tile_commands_nested PROPERTIES FIXTURES_SETUP tile_cmds_nested)
        add_test(NAME tile_cmds_run_nested
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/tile_cmds_run.py
                    ${CMAKE_CURRENT_BINARY_DIR}/nested_tile_cmds.json)
        set_tests_properties(tile_cmds_run_nested PROPERTIES FIXTURES_REQUIRED tile_cmds_nested)
        set_tests_properties(kpu_run_tile_commands tile_cmds_run_mm8 tile_cmds_run_selftest
            kpu_run_tile_commands_nested tile_cmds_run_nested PROPERTIES
            LABELS "program;csp;tilecmd")
    endif()
    # Residency across operators (step 4d): retain and inherit, a contract between programs, are v0.13.0's host
    # orchestration (D2, #773); the translator refuses them by name (M3d-2a).
    add_test(NAME kpu_run_csp_retain_deferred
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_csp}/matmul_relu_retain_32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=retain.and.inherit.are.deferred.to.v0.13.0.*#773
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    add_test(NAME kpu_run_csp_inherit_deferred
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_csp}/bias_inherit_32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=retain.and.inherit.are.deferred.to.v0.13.0.*#773
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    add_test(NAME kpu_run_csp_rejects_algo
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--algo$<SEMICOLON>matmul
            -DEXPECT_CODE=2
            -DMUST_MATCH=--algo.left.kpu-run.*kpu-csp-gen
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    add_test(NAME kpu_run_csp_refuses_invalid_program
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_csp}/leaves_resident.csp
            -DEXPECT_CODE=2
            -DMUST_MATCH=still.resident.at.the.end.of.the.program
            -DMUST_NOT_MATCH=values.vs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # A file is written only after the levels agree, so asking for one without comparing is
    # refused, not answered with exit 0 and no file.
    add_test(NAME kpu_run_csp_emit_needs_compare
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--no-compare$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/should_not_exist_trace.l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=cannot.be.combined.with.--no-compare
            -DMUST_NOT_MATCH=run.id
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # L-B is the oracle at any size; only the trace is limited, so asking for one past the limit
    # is refused.
    add_test(NAME kpu_run_csp_emit_l0_needs_a_trace
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.csp$<SEMICOLON>--level$<SEMICOLON>block-sequential$<SEMICOLON>--trace-limit$<SEMICOLON>1$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/should_not_exist.l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=emit-l0:.the.program.has.no.L0.trace
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_csp_emit_needs_compare kpu_run_csp_emit_l0_needs_a_trace
        PROPERTIES LABELS "program;driver;csp")
    # An L0 file is a trace: L-CA runs CSP programs.
    add_test(NAME kpu_run_l0_refuses_lca
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.l0$<SEMICOLON>--level$<SEMICOLON>cycle-accurate
            -DEXPECT_CODE=2
            -DMUST_MATCH=an.L0.program.is.a.trace.*kpu-csp-gen
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_csp_matmul kpu_run_csp_linear_unfused kpu_run_csp_inputs_from_l0
        kpu_run_csp_block_sequential kpu_run_csp_emit_result
        kpu_run_csp_lu_skips_lca kpu_run_csp_refuses_lca_on_t4 kpu_run_csp_rejects_algo
        kpu_run_csp_refuses_invalid_program kpu_run_l0_refuses_lca
        kpu_run_csp_step_lt1 kpu_run_csp_step_lb kpu_run_csp_step_lca
        kpu_run_csp_timeline kpu_run_csp_timeline_needs_lt1 kpu_run_csp_retain_deferred kpu_run_csp_inherit_deferred
        kpu_run_csp_sweep kpu_run_csp_sweep_refuses_one_run_records kpu_run_csp_sweep_bubbles_needs_lt1
        csp_gen_linear_requant kpu_run_csp_linear_requant kpu_run_csp_bubbles_lca
        csp_gen_linear_requant_channels kpu_run_csp_requant_channels_synthesized
        kpu_run_l0_refuses_sweep
        PROPERTIES LABELS "program;driver;csp")

    # ---- the machine as a spec (#282 increment 4) ---------------------------------
    add_test(NAME kpu_run_deploy_from_spec
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/adr_checkerboard16.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=checkerboard.cf16.*run.id.*L-B.ran.the.oracle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_deploy_from_spec PROPERTIES LABELS "program;driver")

    # The device flags left with --algo (step 5): the machine is a deployment spec, and an L0
    # program runs at L-B, which models none of it. Refused by name, never ignored.
    add_test(NAME kpu_run_refuses_device_flags
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/canonical_single.json$<SEMICOLON>--topology$<SEMICOLON>news
            -DEXPECT_CODE=2
            -DMUST_MATCH=--topology.left.kpu-run.*deployment.spec
            -DMUST_NOT_MATCH=run.id
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_refuses_device_flags PROPERTIES LABELS "program;driver")

    # A declared field the level does not model is REPORTED, compactly -- one line per level
    # rather than one per field, which is what made an 11-line report nobody would read.
    add_test(NAME kpu_run_reports_unmodelled_fields
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/adr_checkerboard16.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-B.ignores:.*l3.banks.*l1.vectors
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_reports_unmodelled_fields PROPERTIES LABELS "program;driver")

    # Multi-device execution is not implemented, and running device 0 while ignoring the rest
    # would be a deployment described and a machine run that are not the same machine.
    add_test(NAME kpu_run_refuses_multi_device
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/two_devices.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=multi-device.execution.is.not.implemented
            -DMUST_NOT_MATCH=OK:.every.level
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_refuses_multi_device PROPERTIES LABELS "program;driver")

    add_test(NAME kpu_run_deploy_missing_file
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/no_such_deploy.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=cannot.read
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_deploy_missing_file PROPERTIES LABELS "program;driver")

    add_test(NAME kpu_run_program_missing_file
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/no_such_program.l0
            -DEXPECT_CODE=2
            -DMUST_MATCH=cannot.read
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_missing_file PROPERTIES LABELS "program;driver")

    # Bad numeric input must also exit 2 rather than abort: an uncaught std::stoul throw
    # is SIGABRT, which CI cannot distinguish from a crash in the model.
    add_test(NAME kpu_run_rejects_bad_number
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.l0$<SEMICOLON>--step-limit$<SEMICOLON>abc
            -DEXPECT_CODE=2
            -DMUST_MATCH=--step-limit
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_rejects_bad_number PROPERTIES
        LABELS "program;driver")
endif()

# The version-6 records (tests/fixtures/v6, decided 2026-12-06): kpu-run's flat path, their only producer in
# kpu-sim, retires in the one-format migration's M3d-2b, and the version-6 readers' tests read these checked-in
# records instead, unpacked into ${KPU_V6} by v6_fixtures_extract. Its consumers are tests: with tests off, a
# cached KPU_PYTHON3 must not reach them (local review of M3d-2b-1).
if(KPU_BUILD_TESTS AND KPU_PYTHON3)
    # The producers that wrote these records until they retire (M3d-2b-2): a consumer reads the checked-in record, so
    # it no longer waits on its producer's fixture (local review of M3d-2b-1: a failed producer skipped a checker
    # whose input was there). Collected from the producers themselves.
    set(_v6_producer_fixtures "")
    foreach(_p kpu_run_csp_tflow_t64 kpu_run_csp_tflow_t4 kpu_run_csp_tflow_linear
               kpu_run_csp_tflow_matmul_relu_retain_32_t16 kpu_run_csp_tflow_bias_inherit_32_t16
               kpu_run_csp_dflow_matmul_48x48x48_t16 kpu_run_csp_dflow_linear_64_t16_relu kpu_run_csp_dflow_lu_64_t16
               kpu_run_csp_dflow_matmul_relu_retain_32_t16 kpu_run_csp_dflow_bias_inherit_32_t16
               kpu_run_csp_dflow_matmul_int8 kpu_run_csp_dflow_reference kpu_run_csp_dflow_staged
               kpu_run_csp_dflow_l2acc kpu_run_csp_dflow_timed_l2acc kpu_run_csp_dflow_timed_linear
               kpu_run_csp_dflow_timed_lu kpu_run_csp_dflow_timed_sample kpu_run_csp_dflow_standalone
               kpu_run_csp_dflow_cut kpu_run_csp_dflow_streamed)
        if(NOT TEST ${_p})
            message(FATAL_ERROR "the v6 records' producer ${_p} is not a test")
        endif()
        get_property(_fx TEST ${_p} PROPERTY FIXTURES_SETUP)
        list(APPEND _v6_producer_fixtures ${_fx})
    endforeach()
    add_test(NAME v6_fixtures_extract
        COMMAND ${CMAKE_COMMAND} -DARCHIVE=${CMAKE_SOURCE_DIR}/tests/fixtures/v6/records.tar.gz -DDEST=${KPU_V6}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/extract_v6.cmake)
    set_tests_properties(v6_fixtures_extract PROPERTIES FIXTURES_SETUP v6_records LABELS "program;domainflow;tileflow")
    foreach(_t tileflow_bind_t64 tflow_check_csp_t4 tflow_check_csp_linear tflow_check_v4_selftest tileflow_viewer_csp_smoke tileflow_bind_csp_t4 dflow_check_matmul_int8 dflow_check_reference dflow_check_staged tflow_check_staged tflow_check_v6_selftest tileflow_viewer_staged dflow_check_l2acc tflow_check_l2acc l2acc_checks_selftest dflow_diff_selftest occupancy_viewer occupancy_viewer_v7 dflow_standalone_selftest l2acc_views dflow_check_selftest dflow_check_v6_selftest domainflow_playback domainflow_viewer
               dflow_check_matmul_48x48x48_t16 dflow_check_linear_64_t16_relu dflow_check_lu_64_t16
               dflow_check_matmul_relu_retain_32_t16 dflow_check_bias_inherit_32_t16
               tflow_check_csp_matmul_relu_retain_32_t16 tflow_check_csp_bias_inherit_32_t16
               dflow_check_cut dflow_check_streamed dflow_check_timed_l2acc_lt1 dflow_check_timed_l2acc_lca
               dflow_check_timed_linear_lt1 dflow_check_timed_linear_lca dflow_check_timed_lu_lt1)
        if(TEST ${_t})
            get_property(_req TEST ${_t} PROPERTY FIXTURES_REQUIRED)
            if(_req AND _v6_producer_fixtures)
                list(REMOVE_ITEM _req ${_v6_producer_fixtures})
            endif()
            list(APPEND _req v6_records)
            set_property(TEST ${_t} PROPERTY FIXTURES_REQUIRED ${_req})
        else()
            message(FATAL_ERROR "the v6 records' consumer ${_t} is not a test")
        endif()
    endforeach()
endif()

