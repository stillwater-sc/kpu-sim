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
# The checked-in version-6 records, unpacked here for this directory's tests (v6_fixtures_extract_kpu_run, at the
# end of this file).
set(KPU_V6 ${CMAKE_CURRENT_BINARY_DIR}/v6_fixtures)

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

    # The Python checks' interpreter (a run directory's checks, the record checkers).
    find_program(KPU_RUN_PYTHON3 NAMES python3 python)

    # A run directory that cannot be written does not claim success (on the csp 2 path; the flat machine's run modes,
    # which these were written on, retired in M3d-2b-2): a summary.txt that is a directory, exit 2 and status error;
    # a manifest whose write fails only when the stream flushes (the device is full), refused, and no run.json.
    set(_blocked ${CMAKE_CURRENT_BINARY_DIR}/runs/summary_blocked)
    add_test(NAME kpu_run_summary_blocked_setup
        COMMAND ${CMAKE_COMMAND} -E make_directory ${_blocked}/summary.txt)
    set_tests_properties(kpu_run_summary_blocked_setup PROPERTIES LABELS "program;driver;dmm" FIXTURES_SETUP summary_blocked)
    add_test(NAME kpu_run_run_dir_fails_when_its_summary_cannot_be_written
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_blocked}
            -DEXPECT_CODE=2
            -DMUST_MATCH=cannot.write.*summary.txt
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_run_dir_fails_when_its_summary_cannot_be_written PROPERTIES
                         LABELS "program;driver;dmm" FIXTURES_REQUIRED summary_blocked FIXTURES_SETUP summary_blocked_run)
    if(UNIX AND EXISTS /dev/full)
        set(_full ${CMAKE_CURRENT_BINARY_DIR}/runs/manifest_full)
        add_test(NAME kpu_run_manifest_full_setup
            COMMAND ${CMAKE_COMMAND} -E make_directory ${_full})
        add_test(NAME kpu_run_manifest_full_setup_link
            COMMAND ${CMAKE_COMMAND} -E create_symlink /dev/full ${_full}/run.json.tmp)
        set_tests_properties(kpu_run_manifest_full_setup_link PROPERTIES DEPENDS kpu_run_manifest_full_setup)
        set_tests_properties(kpu_run_manifest_full_setup kpu_run_manifest_full_setup_link PROPERTIES
                             LABELS "program;driver;dmm" FIXTURES_SETUP manifest_full)
        add_test(NAME kpu_run_run_dir_refuses_when_its_manifest_cannot_be_written
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_full}
                -DEXPECT_CODE=2
                -DMUST_MATCH=cannot.write.*run.json.tmp
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_run_dir_refuses_when_its_manifest_cannot_be_written PROPERTIES
                             LABELS "program;driver;dmm" FIXTURES_REQUIRED manifest_full FIXTURES_SETUP manifest_full_run)
        add_test(NAME kpu_run_manifest_full_published_nothing
            COMMAND ${CMAKE_COMMAND} -DFILE=${_full}/run.json -DABSENT=1 -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_file.cmake)
        set_tests_properties(kpu_run_manifest_full_published_nothing PROPERTIES LABELS "program;driver;dmm"
                             FIXTURES_REQUIRED manifest_full_run)
    endif()
    if(KPU_RUN_PYTHON3)
        add_test(NAME kpu_run_summary_blocked_says_error
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${_blocked} --status error)
        set_tests_properties(kpu_run_summary_blocked_says_error PROPERTIES LABELS "program;driver;dmm"
                             FIXTURES_REQUIRED summary_blocked_run)
        # A run that fails after L-B's trace is written keeps it, and run.json names it (local review): the trace
        # is L-B's, written before L-CA runs, whatever happens after.
        add_test(NAME kpu_run_summary_blocked_keeps_its_trace
            COMMAND ${KPU_RUN_PYTHON3} -c "import json, sys; d = sys.argv[1]; m = json.load(open(d + '/run.json')); t = open(d + '/trace.tileops', 'rb').read(); ok = m.get('status') == 'error' and m.get('artifacts', {}).get('tileops') == 'trace.tileops' and t.startswith(b'KPUTILEOPS '); print(m.get('status'), m.get('artifacts')); sys.exit(0 if ok else 1)" ${_blocked})
        set_tests_properties(kpu_run_summary_blocked_keeps_its_trace PROPERTIES LABELS "program;driver;dmm"
                             FIXTURES_REQUIRED summary_blocked_run)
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
    # The tile-pipelining rungs, 16 x 16 int8 tiles, at L-CA (#891 step 3): the receiver steers results by their phase
    # bit, which changes what steers and not when, so each keeps its values (L-B's) and its clocks
    # (tests/program/csp2/README.md). They ran on a 16 x 16 int8 array until #941 made the L2 row the array's side of
    # its operands; they run on the 64 x 64 int8 deck, where the k64 rung's lanes of 64 elements are one L2 row each,
    # not four padded rows of 16: 931 -> 644 clocks. The other two keep theirs. The BlockMover's second tile buffer
    # reads the next Move's tile while one writes L2: rung 1 499 -> 496, l2acc 1936 -> 1891; k64 keeps 644. Each mover's
    # crossing into the L2 as deep as its round trip (mover_crossing_entries), a row a clock where 4 entries gave half:
    # rung 1 496 -> 491, k64 644 -> 624, l2acc 1891 -> 1896 (its fills meet the Combiner's rows at the banks more often).
    foreach(_rung "matmul_int8_32x16x32_t16_pe16@491" "matmul_int8_32x64x32_k64_pe16@624"
                  "matmul_int8_32x64x32_t16_pe16_l2acc@1896")
        string(REPLACE "@" ";" _r "${_rung}")
        list(GET _r 0 _file)
        list(GET _r 1 _clocks)
        add_test(NAME kpu_run_rung_${_file}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/${_file}.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate
                -DEXPECT_CODE=0
                -DMUST_MATCH=L-CA.*[^0-9]${_clocks}.kpu.cycles.*every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s
                -DMUST_NOT_MATCH=FAILED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_rung_${_file} PROPERTIES LABELS "program;driver;cycle;dmm")
    endforeach()
    # The schedule's rates beside the deck's L2 (#918, docs/plans/space-time-schedule.md §3.4): the k64 rung is named
    # fill-bound before it runs. Each operand needs a row a clock while its tile streams, and a mover alone gives it: its
    # crossing into the L2 is as deep as its round trip (mover_crossing_entries; 4 entries gave 0.5, #909's 756 -> 931 on
    # the 16 x 16 array). The two fills together need 2 rows a clock of the L2's write ports, which take 1. The reads, two
    # rows a clock, are within the L2's.
    add_test(NAME kpu_run_rung_k64_fill_bound
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_32x64x32_k64_pe16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate
            -DEXPECT_CODE=0
            -DMUST_MATCH=reads.A.1,.B.1.a.clock..the.L2.serves.2.*the.L2.fills.1.an.operand:.the.mover.s.one.L2.write.a.clock.*fill-bound:.the.two.fills.need.2.rows.a.clock,.the.L2.s.write.ports.take.1
            -DMUST_NOT_MATCH=read-bound|fill-bound:.[AB].needs
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_rung_k64_fill_bound PROPERTIES LABELS "program;driver;cycle;dmm;schedule")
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
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--fill-inputs
            -DEXPECT_CODE=2
            -DMUST_MATCH=--fill-inputs.does.not.apply.to.a.csp.2.program
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # #704: one device a deployment; device 0 of two was run and the rest ignored. #782: a repeated --deploy is a
    # sweep, each deployment run once, in a run directory named after its file: one named twice is refused.
    add_test(NAME kpu_run_dcsp_sweep_runs_each_deployment_once
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/vector_to_node3.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}$<SEMICOLON>--deploy$<SEMICOLON>${_dmm_deck}
            -DEXPECT_CODE=2
            -DMUST_MATCH=--deploy.names.two.deployments.called
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # #782: a sweep, one program on the two int8 1x1 decks (the pe16 deck is fp32 since #941), each run in full
    # (every level against L-B) in its own run directory, then the table. Each run directory is checked as any run's is (check_run_dir.py, below).
    set(_sweep ${CMAKE_CURRENT_BINARY_DIR}/runs/sweep_matmul8)
    add_test(NAME kpu_run_dcsp_sweep
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sweep}
            -DEXPECT_CODE=0
            "-DMUST_MATCH=on 2 deployments.*kpu_dmm_1x1_s1 +dmm1x1_s1 +[0-9]+ +[0-9]+ +[0-9]+ +0.*kpu_dmm_1x1 +dmm1x1 +[0-9]+ +[0-9]+ +[0-9]+ +0"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_sweep PROPERTIES LABELS "program;driver;dmm" FIXTURES_SETUP dcsp_sweep_run)
    if(KPU_RUN_PYTHON3)
        foreach(_deck kpu_dmm_1x1_s1 kpu_dmm_1x1)
            add_test(NAME kpu_run_dcsp_sweep_check_${_deck}
                COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${_sweep}/${_deck} --status ok)
            set_tests_properties(kpu_run_dcsp_sweep_check_${_deck} PROPERTIES LABELS "program;driver;dmm"
                                 FIXTURES_REQUIRED dcsp_sweep_run)
        endforeach()
    endif()
    # A deployment the program does not fit fails its own run (exit 1), and the sweep runs the rest and says so.
    add_test(NAME kpu_run_dcsp_sweep_keeps_going
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/sweep_keeps_going
            -DEXPECT_CODE=1
            "-DMUST_MATCH=kpu_dmm_2x2 +dmm2x2 +[0-9]+ +[0-9]+ +FAILED +1.*kpu_dmm_1x1 +dmm1x1 +[0-9]+ +[0-9]+ +[0-9]+ +0"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # The run directories the sweep would use, checked before any run (local review): a deployment named after the
    # table, and a table that is not a regular file. (Two run directories aliased through a link: below, on UNIX.)
    configure_file(${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json ${CMAKE_CURRENT_BINARY_DIR}/sweep_decks/sweep.txt.json COPYONLY)
    add_test(NAME kpu_run_dcsp_sweep_refuses_the_table_name
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/sweep_decks/sweep.txt.json$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/sweep_table_name
            -DEXPECT_CODE=2
            -DMUST_MATCH=its.run.directory.would.be.the.sweep.s.table
            "-DMUST_NOT_MATCH=== "
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_sweep_refuses_the_table_name PROPERTIES LABELS "program;driver;cycle;dmm")
    if(UNIX)
        set(_sw ${CMAKE_CURRENT_BINARY_DIR}/runs/sweep_links)
        add_test(NAME kpu_run_dcsp_sweep_links_setup
            COMMAND sh -c "rm -rf '${_sw}' && mkdir -p '${_sw}/kpu_dmm_1x1' && ln -s kpu_dmm_1x1 '${_sw}/kpu_dmm_1x1_s1' && mkdir -p '${_sw}/t' && ln -s /dev/null '${_sw}/t/sweep.txt' && mkdir -p '${_sw}/f/kpu_dmm_1x1' '${_sw}/f/kpu_dmm_1x1_s1' && ln -s ../kpu_dmm_1x1_s1/summary.txt '${_sw}/f/kpu_dmm_1x1/summary.txt' && mkdir -p '${_sw}/h/kpu_dmm_1x1' '${_sw}/h/kpu_dmm_1x1_s1' && echo x > '${_sw}/h/kpu_dmm_1x1_s1/summary.txt' && ln '${_sw}/h/kpu_dmm_1x1_s1/summary.txt' '${_sw}/h/kpu_dmm_1x1/summary.txt' && mkdir -p '${_sw}/ht' && echo x > '${_sw}/ht/other' && ln '${_sw}/ht/other' '${_sw}/ht/sweep.txt' && mkdir -p '${_sw}/r' '${_sw}/elsewhere' && ln -s ../r/sweep.txt '${_sw}/elsewhere/summary.txt' && ln -s ../elsewhere '${_sw}/r/kpu_dmm_1x1'")
        set_tests_properties(kpu_run_dcsp_sweep_links_setup PROPERTIES FIXTURES_SETUP sweep_links)
        add_test(NAME kpu_run_dcsp_sweep_refuses_one_directory_twice
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw}
                -DEXPECT_CODE=2
                -DMUST_MATCH=are.one.directory
                "-DMUST_NOT_MATCH=== "
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        add_test(NAME kpu_run_dcsp_sweep_refuses_a_linked_table
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw}/t
                -DEXPECT_CODE=2
                -DMUST_MATCH=sweep.txt.is.not.a.regular.file
                "-DMUST_NOT_MATCH=== "
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        add_test(NAME kpu_run_dcsp_sweep_refuses_a_linked_file
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw}/f
                -DEXPECT_CODE=2
                -DMUST_MATCH=run.directory.kpu_dmm_1x1.holds.a.link
                "-DMUST_NOT_MATCH=== "
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        # A hard link, in a run directory or as the table, is refused as a symbolic one is (CodeRabbit on #933).
        add_test(NAME kpu_run_dcsp_sweep_refuses_a_hard_linked_file
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw}/h
                -DEXPECT_CODE=2
                -DMUST_MATCH=run.directory.kpu_dmm_1x1.*holds.a.link
                "-DMUST_NOT_MATCH=== "
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        add_test(NAME kpu_run_dcsp_sweep_refuses_a_hard_linked_table
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw}/ht
                -DEXPECT_CODE=2
                -DMUST_MATCH=sweep.txt.is.not.a.regular.file.of.its.own
                "-DMUST_NOT_MATCH=== "
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        # A run directory that is itself a link, to a directory holding a link to the table (CodeRabbit on #933).
        add_test(NAME kpu_run_dcsp_sweep_refuses_a_linked_run_directory
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw}/r
                -DEXPECT_CODE=2
                -DMUST_MATCH=run.directory.kpu_dmm_1x1.is.a.link
                "-DMUST_NOT_MATCH=== "
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_sweep_refuses_a_linked_run_directory PROPERTIES FIXTURES_REQUIRED sweep_links
                             LABELS "program;driver;cycle;dmm")
        set_tests_properties(kpu_run_dcsp_sweep_refuses_a_linked_file kpu_run_dcsp_sweep_refuses_a_hard_linked_file
                             kpu_run_dcsp_sweep_refuses_a_hard_linked_table PROPERTIES FIXTURES_REQUIRED sweep_links
                             LABELS "program;driver;cycle;dmm")
        set_tests_properties(kpu_run_dcsp_sweep_refuses_one_directory_twice kpu_run_dcsp_sweep_refuses_a_linked_table
                             PROPERTIES FIXTURES_REQUIRED sweep_links LABELS "program;driver;cycle;dmm")
    endif()
    # A run that stops before its levels (a deployment of two devices) has every cell say so, not "-" (CodeRabbit on
    # #933), and the next deployment runs.
    add_test(NAME kpu_run_dcsp_sweep_row_of_a_run_that_stops
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/two_devices.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json
            -DEXPECT_CODE=2
            "-DMUST_MATCH=two_devices +- +not run .exit 2. +not run .exit 2. +not run .exit 2. +2.*kpu_dmm_1x1 +dmm1x1 +[0-9]+ +[0-9]+ +[0-9]+ +0"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_sweep_row_of_a_run_that_stops PROPERTIES LABELS "program;driver;cycle;dmm")
    # Every run stops before making its directory, and D does not exist: the table is still written (CodeRabbit on
    # #933). Two decks of two devices each; the second test reads the table.
    configure_file(${CMAKE_SOURCE_DIR}/tests/program/deploy/two_devices.json ${CMAKE_CURRENT_BINARY_DIR}/sweep_decks/two_devices_b.json COPYONLY)
    set(_sw_none ${CMAKE_CURRENT_BINARY_DIR}/runs/sweep_none_ran)
    add_test(NAME kpu_run_dcsp_sweep_none_ran_clean COMMAND ${CMAKE_COMMAND} -E rm -rf ${_sw_none})
    add_test(NAME kpu_run_dcsp_sweep_none_ran
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/two_devices.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/sweep_decks/two_devices_b.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw_none}
            -DEXPECT_CODE=2
            -DMUST_MATCH=sweep.table:
            -DMUST_NOT_MATCH=cannot.write
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_dcsp_sweep_none_ran_table
        COMMAND ${CMAKE_COMMAND}
            -DCMD=${CMAKE_COMMAND}
            -DARGS=-E$<SEMICOLON>cat$<SEMICOLON>${_sw_none}/sweep.txt
            -DEXPECT_CODE=0
            "-DMUST_MATCH=two_devices_b +- +not run .exit 2."
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_sweep_none_ran_clean PROPERTIES FIXTURES_SETUP sweep_none_clean)
    set_tests_properties(kpu_run_dcsp_sweep_none_ran PROPERTIES FIXTURES_REQUIRED sweep_none_clean FIXTURES_SETUP sweep_none_ran)
    set_tests_properties(kpu_run_dcsp_sweep_none_ran_table PROPERTIES FIXTURES_REQUIRED sweep_none_ran)
    set_tests_properties(kpu_run_dcsp_sweep_none_ran_clean kpu_run_dcsp_sweep_none_ran kpu_run_dcsp_sweep_none_ran_table
                         PROPERTIES LABELS "program;driver;cycle;dmm")
    # An input at D/sweep.txt (the program, or a deployment) is refused, and kept (CodeRabbit on #933).
    set(_sw_in ${CMAKE_CURRENT_BINARY_DIR}/runs/sweep_input)
    add_test(NAME kpu_run_dcsp_sweep_input_setup
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp ${_sw_in}/sweep.txt)
    set_tests_properties(kpu_run_dcsp_sweep_input_setup PROPERTIES FIXTURES_SETUP sweep_input)
    add_test(NAME kpu_run_dcsp_sweep_refuses_its_input_as_the_table
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_sw_in}/sweep.txt$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw_in}
            -DEXPECT_CODE=2
            -DMUST_MATCH=is.the.sweep.s.table
            "-DMUST_NOT_MATCH=== "
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # An input inside a run's directory, where the run writes (its summary.txt here), is refused too.
    set(_sw_in2 ${CMAKE_CURRENT_BINARY_DIR}/runs/sweep_input_in_run)
    add_test(NAME kpu_run_dcsp_sweep_input_in_run_setup
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp ${_sw_in2}/kpu_dmm_1x1/summary.txt)
    set_tests_properties(kpu_run_dcsp_sweep_input_in_run_setup PROPERTIES FIXTURES_SETUP sweep_input_in_run
                         LABELS "program;driver;cycle;dmm")
    add_test(NAME kpu_run_dcsp_sweep_refuses_an_input_in_a_run_directory
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_sw_in2}/kpu_dmm_1x1/summary.txt$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_sw_in2}
            -DEXPECT_CODE=2
            -DMUST_MATCH=is.inside.the.sweep.s.run.directory.kpu_dmm_1x1
            "-DMUST_NOT_MATCH=== "
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_dcsp_sweep_refuses_an_input_in_a_run_directory PROPERTIES
                         FIXTURES_REQUIRED sweep_input_in_run LABELS "program;driver;cycle;dmm")
    add_test(NAME kpu_run_dcsp_sweep_keeps_its_input
        COMMAND ${CMAKE_COMMAND} -E compare_files ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp ${_sw_in}/sweep.txt)
    set_tests_properties(kpu_run_dcsp_sweep_refuses_its_input_as_the_table PROPERTIES FIXTURES_REQUIRED sweep_input
                         FIXTURES_SETUP sweep_input_refused)
    set_tests_properties(kpu_run_dcsp_sweep_keeps_its_input PROPERTIES FIXTURES_REQUIRED "sweep_input;sweep_input_refused")
    set_tests_properties(kpu_run_dcsp_sweep_input_setup kpu_run_dcsp_sweep_refuses_its_input_as_the_table
                         kpu_run_dcsp_sweep_keeps_its_input PROPERTIES LABELS "program;driver;cycle;dmm")
    # What names one output for the run is refused in a sweep, before anything runs.
    add_test(NAME kpu_run_dcsp_sweep_refuses_one_output
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--emit-tileops$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/sweep.tileops
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-tileops.names.one.output
            "-DMUST_NOT_MATCH=== "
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
                         kpu_run_dcsp_sweep_runs_each_deployment_once kpu_run_dcsp_sweep_keeps_going
                         kpu_run_dcsp_sweep_refuses_one_output kpu_run_dcsp_takes_one_device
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
        # check_run_dir.py's self-test on a machine run: the checks every run directory answers to (status, the
        # manifest, its artifacts), and a machine run's own, its XUE bin against run.json's (#715).
        add_test(NAME kpu_run_dcsp_run_dir_check_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p4)
        set_tests_properties(kpu_run_dcsp_run_dir_check_selftest PROPERTIES LABELS "program;driver;cycle;dmm"
                             FIXTURES_REQUIRED dcsp_p4_run_dir)
        # The PE-array dataflow record (#836): --aflow writes aflow/ into the run directory, which check_run_dir.py
        # accepts and shape-checks, and its self-test breaks.
        set(_aflow_run ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_bias_row)
        set(_aflow_args --program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_16_t4_bias_row.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json)
        add_test(NAME kpu_run_aflow_run_dir
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=${_aflow_args}$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_run}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_MATCH=aflow:.1.node,.[0-9.]+.MB -DMUST_NOT_MATCH=TRUNCATED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_run_dir PROPERTIES FIXTURES_SETUP aflow_run_dir)
        add_test(NAME kpu_run_aflow_run_dir_check
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${_aflow_run} --status ok)
        add_test(NAME kpu_run_aflow_run_dir_check_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_run_dir.py ${_aflow_run})
        # aflow_check.py (#836 step 2): the record's orientation and conservation, its summary, and its self-test,
        # which breaks the clean record one invariant at a time (the fixture carries init rows, for A9).
        add_test(NAME aflow_check_bias_row
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_run}/aflow --summary)
        add_test(NAME aflow_check_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_aflow_check.py ${_aflow_run}/aflow
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_merge/aflow)   # _aflow_merge, set below
        # A sequence of tiles through lanes as deep as the array (docs/plans/block-algebra-programs.md §3.1, aflow
        # version 5): rung 2's k64 commands each consume 4 tiles on a 16 x 16 array, one vector a tile into each lane,
        # each one L2 read, and the record holds each vector as a row of its own; aflow_check.py follows each element
        # to its place in the lane's stream (A8) and checks the depths (A18).
        set(_aflow_long_k ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_long_k)
        add_test(NAME kpu_run_aflow_long_k
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_32x64x32_k64_pe16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_long_k}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_NOT_MATCH=TRUNCATED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_long_k PROPERTIES LABELS "program;driver;cycle;dmm" FIXTURES_SETUP aflow_long_k)
        add_test(NAME aflow_check_long_k
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_long_k}/aflow --summary)
        set_tests_properties(aflow_check_long_k PROPERTIES LABELS "program;driver;cycle;dmm" FIXTURES_REQUIRED aflow_long_k)
        # The L2's slots through merges (#390 step 2, aflow version 7): C += A.B, each result merged into the partial its
        # slot holds, so the record has reacquires and the Combiner's partial reads, and bank conflicts to check (A20-A25).
        set(_aflow_merge ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_merge)
        add_test(NAME csp_gen_aflow_merge
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --size 32 --tile 16 --init accumulate
                    --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json -o ${CMAKE_CURRENT_BINARY_DIR}/aflow_merge.csp)
        set_tests_properties(csp_gen_aflow_merge PROPERTIES LABELS "program;driver;cycle;dmm;aflow" FIXTURES_SETUP aflow_merge_program)
        add_test(NAME kpu_run_aflow_merge
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/aflow_merge.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_merge}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_NOT_MATCH=TRUNCATED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_merge PROPERTIES LABELS "program;driver;cycle;dmm;aflow"
                             FIXTURES_REQUIRED aflow_merge_program FIXTURES_SETUP aflow_merge)
        add_test(NAME aflow_check_merge
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_merge}/aflow --summary)
        set_tests_properties(aflow_check_merge PROPERTIES LABELS "program;driver;cycle;dmm;aflow" FIXTURES_REQUIRED aflow_merge
                             PASS_REGULAR_EXPRESSION "reacquire [1-9].*PASS")
        # A record of every node of a 2x2 mesh (#390 step 3a's local review): each node's banks, slots and stream buffers
        # on lanes of their own, checked A0-A25 and drawn below.
        set(_aflow_mesh ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_mesh)
        set(_mesh_deck ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json)
        add_test(NAME csp_gen_aflow_mesh
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul --distributed --m 32 --n 64 --k 48 --tile 16 --init bias
                    --target ${_mesh_deck} -o ${CMAKE_CURRENT_BINARY_DIR}/aflow_mesh.csp)
        set_tests_properties(csp_gen_aflow_mesh PROPERTIES LABELS "program;driver;cycle;dmm;aflow" FIXTURES_SETUP aflow_mesh_program)
        add_test(NAME kpu_run_aflow_mesh
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/aflow_mesh.csp$<SEMICOLON>--deploy$<SEMICOLON>${_mesh_deck}$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_mesh}$<SEMICOLON>--aflow$<SEMICOLON>node=0,node=1,node=2,node=3
                -DEXPECT_CODE=0 -DMUST_MATCH=aflow:.4.nodes -DMUST_NOT_MATCH=TRUNCATED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_mesh PROPERTIES LABELS "program;driver;cycle;dmm;aflow"
                             FIXTURES_REQUIRED aflow_mesh_program FIXTURES_SETUP aflow_mesh)
        add_test(NAME aflow_check_mesh
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_mesh}/aflow)
        set_tests_properties(aflow_check_mesh PROPERTIES LABELS "program;driver;cycle;dmm;aflow" FIXTURES_REQUIRED aflow_mesh)
        # Two aflow records joined by identity (#390 step 6a): each against itself, and against edited copies of itself;
        # the mesh run's tiles are joined by name.
        add_test(NAME aflow_diff_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_aflow_diff.py ${_aflow_merge}/aflow ${_aflow_mesh}/aflow)
        set_tests_properties(aflow_diff_selftest PROPERTIES FIXTURES_REQUIRED "aflow_merge;aflow_mesh"
                             LABELS "program;driver;cycle;dmm;aflow")
        # The spec record (#390 step 6c, tests/fixtures/aflow_spec): kpu-sim's record of the 8 x 8 x 16 matmul, checked
        # in as the record the RTL's must reproduce. It is unpacked and checked, and the program is run afresh and joined
        # to it: a change in the machine's timing or placement shows here first, and an intended one re-records the spec
        # (its README). The spec and the fresh run are viewer fixtures too. It runs on a 4 x 4 int8 array
        # (kpu_dmm_1x1_pe4.json, #993): 4-byte L2 rows, a sixteenth of the mover's beat, one row a mover clock.
        set(_aflow_spec ${CMAKE_CURRENT_BINARY_DIR}/aflow_spec/os_8x8x16_t4)
        set(_aflow_spec_fresh ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_spec_fresh)
        add_test(NAME aflow_spec_extract
            COMMAND ${CMAKE_COMMAND} -DARCHIVE=${CMAKE_SOURCE_DIR}/tests/fixtures/aflow_spec/os_8x8x16_t4.tar.gz
                    -DDEST=${CMAKE_CURRENT_BINARY_DIR}/aflow_spec -P ${CMAKE_SOURCE_DIR}/tests/fixtures/v6/extract_v6.cmake)
        set_tests_properties(aflow_spec_extract PROPERTIES FIXTURES_SETUP aflow_spec LABELS "program;driver;cycle;dmm;aflow")
        add_test(NAME aflow_check_spec
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_spec}/aflow --summary)
        set_tests_properties(aflow_check_spec PROPERTIES FIXTURES_REQUIRED aflow_spec PASS_REGULAR_EXPRESSION "PASS"
                             LABELS "program;driver;cycle;dmm;aflow")
        add_test(NAME kpu_run_aflow_spec_fresh
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8x8x16_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_pe4.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_spec_fresh}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_NOT_MATCH=TRUNCATED -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_spec_fresh PROPERTIES FIXTURES_SETUP aflow_spec_fresh
                             LABELS "program;driver;cycle;dmm;aflow")
        # aflow_diff exits 0 only when the two are the same, to the picosecond: 1 is drift from the spec, 2 unreadable
        add_test(NAME aflow_diff_spec
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_diff.py ${_aflow_spec}/aflow ${_aflow_spec_fresh}/aflow)
        set_tests_properties(aflow_diff_spec PROPERTIES FIXTURES_REQUIRED "aflow_spec;aflow_spec_fresh"
                             LABELS "program;driver;cycle;dmm;aflow")
        # aflow_diff joins the banks, slots and fires only: the fresh record's own invariants, all its streams, are
        # checked too (CodeRabbit on #999)
        add_test(NAME aflow_check_spec_fresh
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_spec_fresh}/aflow --summary)
        set_tests_properties(aflow_check_spec_fresh PROPERTIES FIXTURES_REQUIRED aflow_spec_fresh
                             PASS_REGULAR_EXPRESSION "PASS" LABELS "program;driver;cycle;dmm;aflow")
        # M6, the Streamer's stream into a held L1 lane (#1001 step 1): its record says the command is a stream, and its
        # fire records the stream's gates (a free lane, no drain), so it passes the checker. The pass rungs follow.
        set(_aflow_m6 ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_m6_stream)
        add_test(NAME kpu_run_aflow_m6_stream
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/ladder/m6_stream.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_m6}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_m6_stream PROPERTIES FIXTURES_SETUP aflow_m6 LABELS "program;driver;cycle;dmm;aflow")
        add_test(NAME aflow_check_m6_stream
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_m6}/aflow --summary)
        set_tests_properties(aflow_check_m6_stream PROPERTIES FIXTURES_REQUIRED aflow_m6 PASS_REGULAR_EXPRESSION "PASS"
                             LABELS "program;driver;cycle;dmm;aflow")
        # M6 by the program and M7 (#1001 step 2): a stream's row held in its lane until the identity pass starts it,
        # the clock after the pass fires. Both records pass the checker, and its pass self-test breaks M7's each way.
        foreach(_rung m6_stream_pass m7_pass_collect)
            set(_aflow_${_rung} ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_${_rung})
            add_test(NAME kpu_run_aflow_${_rung}
                COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                    -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/ladder/${_rung}.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_${_rung}}$<SEMICOLON>--aflow$<SEMICOLON>on
                    -DEXPECT_CODE=0 -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
            set_tests_properties(kpu_run_aflow_${_rung} PROPERTIES FIXTURES_SETUP aflow_${_rung}
                                 LABELS "program;driver;cycle;dmm;aflow")
            add_test(NAME aflow_check_${_rung}
                COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_${_rung}}/aflow --summary)
            set_tests_properties(aflow_check_${_rung} PROPERTIES FIXTURES_REQUIRED aflow_${_rung}
                                 PASS_REGULAR_EXPRESSION "PASS" LABELS "program;driver;cycle;dmm;aflow")
        endforeach()
        add_test(NAME aflow_check_pass_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_aflow_check_pass.py
                    ${_aflow_m7_pass_collect}/aflow)
        set_tests_properties(aflow_check_pass_selftest PROPERTIES FIXTURES_REQUIRED aflow_m7_pass_collect
                             LABELS "program;driver;cycle;dmm;aflow")
        # M7 recorded from clock 88: lane 5's stream row, written at 87, is held when the window opens, and its pass
        # starts it at 89 (CodeRabbit on #1004; 100, 99 and 101 until each mover's crossing carried a row a clock). The
        # record passes, and the pass self-test's breaks still fail on it.
        set(_aflow_m7_window ${CMAKE_BINARY_DIR}/tools/kpu-run/runs/aflow_m7_pass_collect_window)
        add_test(NAME kpu_run_aflow_m7_pass_collect_window
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/ladder/m7_pass_collect.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_m7_window}$<SEMICOLON>--aflow$<SEMICOLON>from=88
                -DEXPECT_CODE=0 -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_m7_pass_collect_window PROPERTIES FIXTURES_SETUP aflow_m7_window
                             LABELS "program;driver;cycle;dmm;aflow")
        add_test(NAME aflow_check_m7_pass_collect_window
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py ${_aflow_m7_window}/aflow)
        set_tests_properties(aflow_check_m7_pass_collect_window PROPERTIES FIXTURES_REQUIRED aflow_m7_window
                             PASS_REGULAR_EXPRESSION "PASS" LABELS "program;driver;cycle;dmm;aflow")
        add_test(NAME aflow_check_pass_selftest_window
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_aflow_check_pass.py ${_aflow_m7_window}/aflow)
        set_tests_properties(aflow_check_pass_selftest_window PROPERTIES FIXTURES_REQUIRED aflow_m7_window
                             LABELS "program;driver;cycle;dmm;aflow")
        # Both pages' whole suites on the pass rungs (#1001 step 4): a pass's wait named as its lanes held, its held
        # rows streaming when the pass starts them, no product and no north result (those tests say so and skip),
        # the east receiver on both pages, and the Streamer's bar for a pass from its fire to the rows it starts. The
        # browser checks skip without Playwright.
        foreach(_rung m6_stream_pass m7_pass_collect)
            add_test(NAME array_view_${_rung}
                COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/array/test_viewer.py
                        ${_aflow_${_rung}}/aflow)
            set_tests_properties(array_view_${_rung} PROPERTIES FIXTURES_REQUIRED aflow_${_rung}
                                 LABELS "program;driver;cycle;dmm;aflow;viewer")
            add_test(NAME occupancy_aflow_${_rung}
                COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/occupancy/test_viewer_aflow.py
                        ${_aflow_${_rung}})
            set_tests_properties(occupancy_aflow_${_rung} PROPERTIES FIXTURES_REQUIRED aflow_${_rung}
                                 LABELS "program;driver;cycle;dmm;aflow;viewer")
        endforeach()
        add_test(NAME occupancy_aflow_spec
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/occupancy/test_viewer_aflow.py
                    ${_aflow_spec} ${_aflow_spec_fresh})
        set_tests_properties(occupancy_aflow_spec PROPERTIES FIXTURES_REQUIRED "aflow_spec;aflow_spec_fresh"
                             LABELS "program;driver;cycle;dmm;aflow;viewer")
        # The occupancy page's aflow lanes (#390 step 3): the banks, the slots and the L1 stream buffers beside the run's
        # dflow, under Node against the checker's reading, and the page served in a headless Chromium (else it skips).
        add_test(NAME occupancy_aflow_lanes
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/occupancy/test_viewer_aflow.py
                    ${_aflow_run} ${_aflow_merge} ${_aflow_mesh})
        set_tests_properties(occupancy_aflow_lanes PROPERTIES FIXTURES_REQUIRED "aflow_run_dir;aflow_merge;aflow_mesh"
                             LABELS "program;driver;cycle;dmm;aflow;viewer")
        # The PE-array view (#836 step 3): its data layer, under Node, against this record (node on PATH, else it skips).
        add_test(NAME aflow_array_view
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/array/test_viewer.py ${_aflow_run}/aflow)
        # The wavefront video (aflow_wavefront.py): the record drawn as PNG frames, and its refusals. It needs numpy
        # and Pillow, and skips without them (exit 77).
        add_test(NAME aflow_wavefront_render
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/wavefront/test_aflow_wavefront.py
                    ${_aflow_run}/aflow)
        set_tests_properties(aflow_wavefront_render PROPERTIES FIXTURES_REQUIRED aflow_run_dir SKIP_RETURN_CODE 77
                             LABELS "program;driver;cycle;dmm;aflow;viewer")
        set_tests_properties(kpu_run_aflow_run_dir_check kpu_run_aflow_run_dir_check_selftest aflow_check_bias_row
                             aflow_array_view PROPERTIES FIXTURES_REQUIRED aflow_run_dir
                             LABELS "program;driver;cycle;dmm;aflow")
        # Its A23 case needs a clock with every read port of a bank taken, one by a merge's partial: the merge run's.
        set_tests_properties(aflow_check_selftest PROPERTIES FIXTURES_REQUIRED "aflow_run_dir;aflow_merge"
                             LABELS "program;driver;cycle;dmm;aflow")
        # The self-test runs the whole checker on a broken copy of the record about 80 times: some 105 s here, twice
        # that on the Windows runner, against CTest's default 300 s.
        set_tests_properties(aflow_check_selftest PROPERTIES TIMEOUT 600)
        # The receiving buffer (#891 step 5, aflow version 4): rung 2 merged in L2 on a 16 x 16 array interleaves its
        # first tiles' results, so both phases' FIFOs hold words and rows wait for the L2 (A15-A17 on both phases).
        set(_aflow_l2acc ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_l2acc)
        add_test(NAME kpu_run_aflow_l2acc
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_32x64x32_t16_pe16_l2acc.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_l2acc}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_MATCH=aflow:.1.node -DMUST_NOT_MATCH=TRUNCATED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_l2acc PROPERTIES FIXTURES_SETUP aflow_l2acc LABELS "program;driver;cycle;dmm;aflow")
        add_test(NAME aflow_check_l2acc_receiver
            COMMAND ${CMAKE_COMMAND} -DCMD=${KPU_RUN_PYTHON3}
                -DARGS=${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py$<SEMICOLON>${_aflow_l2acc}/aflow$<SEMICOLON>--summary
                -DEXPECT_CODE=0
                -DMUST_MATCH=checked.A0.*A15.A16.A17.*receiver:.256.result.rows.*phases.\\[0,.1\\].*PASS
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(aflow_check_l2acc_receiver PROPERTIES FIXTURES_REQUIRED aflow_l2acc
                             LABELS "program;driver;cycle;dmm;aflow")
        # The view of it (#891 step 6): the receiving buffer drawn from its words and rows, held to its frames, on a
        # record whose two phases interleave (node on PATH, else the data layer's checks skip).
        add_test(NAME aflow_array_view_l2acc
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/array/test_viewer.py ${_aflow_l2acc}/aflow)
        set_tests_properties(aflow_array_view_l2acc PROPERTIES FIXTURES_REQUIRED aflow_l2acc
                             LABELS "program;driver;cycle;dmm;aflow")
        # The values on the fp32 MAC (#836, the value view): a reduction over two commands, every sum checked against
        # the fused MAC (A12) on the record's own operands.
        set(_aflow_fp32 ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_fp32)
        add_test(NAME kpu_run_aflow_fp32
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_fp32.json$<SEMICOLON>--run-dir$<SEMICOLON>${_aflow_fp32}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_MATCH=aflow:.1.node -DMUST_NOT_MATCH=TRUNCATED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_fp32 PROPERTIES FIXTURES_SETUP aflow_fp32)
        add_test(NAME aflow_check_fp32
            COMMAND ${CMAKE_COMMAND} -DCMD=${KPU_RUN_PYTHON3}
                -DARGS=${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py$<SEMICOLON>${_aflow_fp32}/aflow$<SEMICOLON>--summary
                -DEXPECT_CODE=0 -DMUST_MATCH=A12.*values.fp32.into.fp32.*PASS
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_fp32 aflow_check_fp32 PROPERTIES LABELS "program;driver;cycle;dmm;aflow")
        set_tests_properties(aflow_check_fp32 PROPERTIES FIXTURES_REQUIRED aflow_fp32)
        # What each command waited on (#879, version 3's fires): the same 2 x 2 x 2-tile int8 gemm with one round of L2
        # slots and with two. With one, each command waits on the drain rule or its result slot's credit; with two,
        # mostly on B's tile reaching L2. The summary lists the causes by the clocks they cost, the largest first.
        foreach(_case "l2b1@waited.past.their.interval,.[0-9]+.clocks:.(drain|slot)"
                      "l2b2@waited.past.their.interval,.[0-9]+.clocks:.b.[0-9]")
            string(REPLACE "@" ";" _parts "${_case}")
            list(GET _parts 0 _b)
            list(GET _parts 1 _waits)
            set(_run ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_waits_${_b})
            add_test(NAME kpu_run_aflow_waits_${_b}
                COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                    -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_32_t16_${_b}.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_run}$<SEMICOLON>--aflow$<SEMICOLON>on
                    -DEXPECT_CODE=0 -DMUST_MATCH=every.tile.the.machine.left.*matches -DMUST_NOT_MATCH=TRUNCATED
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
            set_tests_properties(kpu_run_aflow_waits_${_b} PROPERTIES FIXTURES_SETUP aflow_waits_${_b})
            add_test(NAME aflow_check_waits_${_b}
                COMMAND ${CMAKE_COMMAND} -DCMD=${KPU_RUN_PYTHON3}
                    -DARGS=${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py$<SEMICOLON>${_run}/aflow$<SEMICOLON>--summary
                    -DEXPECT_CODE=0 -DMUST_MATCH=A13.A14.*8.fires.*${_waits}.*PASS
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
            set_tests_properties(aflow_check_waits_${_b} PROPERTIES FIXTURES_REQUIRED aflow_waits_${_b})
            set_tests_properties(kpu_run_aflow_waits_${_b} aflow_check_waits_${_b} PROPERTIES
                                 LABELS "program;driver;cycle;dmm;aflow")
        endforeach()
        # The L2's bank groups (docs/plans/l2-bank-architecture.md, Design B): the two-round rung on the 16-bank deck of
        # two-port macros, A, B and C each in groups of their own. Its values are L-B's, and its record's accesses are
        # each in its slot's group's bank (A22, from the manifest's group and slot_groups) within one read and one write
        # a bank a clock (A20), each gemm's A and B in different groups (A30), and no Streamer read or fill waiting for a
        # bank (A31). A program whose A and B share a group is refused before it runs.
        set(_run ${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_l2_groups)
        add_test(NAME kpu_run_aflow_l2_groups
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_32_t16_l2b2.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_l2b.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_run}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=0 -DMUST_MATCH=every.tile.the.machine.left.*matches -DMUST_NOT_MATCH=TRUNCATED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_l2_groups PROPERTIES FIXTURES_SETUP aflow_l2_groups)
        add_test(NAME aflow_check_l2_groups
            COMMAND ${CMAKE_COMMAND} -DCMD=${KPU_RUN_PYTHON3}
                -DARGS=${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py$<SEMICOLON>${_run}/aflow$<SEMICOLON>--summary
                -DEXPECT_CODE=0 -DMUST_MATCH=A20.A21.A22.*A29.A30.A31.*on.16.banks.*PASS
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(aflow_check_l2_groups PROPERTIES FIXTURES_REQUIRED aflow_l2_groups)
        add_test(NAME kpu_run_l2_groups_refused
            COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_4.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_l2b.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate
                -DEXPECT_CODE=0 -DMUST_MATCH=L-CA.*not.run.*both.in.bank.group.0
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_aflow_l2_groups aflow_check_l2_groups kpu_run_l2_groups_refused PROPERTIES
                             LABELS "program;driver;cycle;dmm;aflow")
        # The rungs on the grouped deck (the plan's step 6), each written for it by kpu-csp-gen: L-B's values, and a record
        # whose Streamer reads and fills never wait for a bank (A31), its operands in different groups (A30).
        foreach(_rung matmul_int8_32x16x32_t16_l2b matmul_int8_32x64x32_k64_l2b matmul_int8_32x64x32_t16_l2acc_l2b)
            set(_run ${CMAKE_CURRENT_BINARY_DIR}/runs/l2b_${_rung})
            add_test(NAME kpu_run_l2b_${_rung}
                COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                    -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/${_rung}.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_l2b.json$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--run-dir$<SEMICOLON>${_run}$<SEMICOLON>--aflow$<SEMICOLON>on
                    -DEXPECT_CODE=0 -DMUST_MATCH=every.tile.the.machine.left.*matches -DMUST_NOT_MATCH=TRUNCATED
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
            set_tests_properties(kpu_run_l2b_${_rung} PROPERTIES FIXTURES_SETUP l2b_${_rung})
            add_test(NAME aflow_check_l2b_${_rung}
                COMMAND ${CMAKE_COMMAND} -DCMD=${KPU_RUN_PYTHON3}
                    -DARGS=${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py$<SEMICOLON>${_run}/aflow$<SEMICOLON>--summary
                    -DEXPECT_CODE=0 -DMUST_MATCH=A29.A30.A31.*on.16.banks.*PASS
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
            set_tests_properties(aflow_check_l2b_${_rung} PROPERTIES FIXTURES_REQUIRED l2b_${_rung})
            set_tests_properties(kpu_run_l2b_${_rung} aflow_check_l2b_${_rung} PROPERTIES
                                 LABELS "program;driver;cycle;dmm;aflow")
        endforeach()
        # Its refusals, each before anything runs: no run directory, a node off the mesh, a spec it does not read.
        foreach(_case "needs_run_dir|on|it.needs.--run-dir|0"
                      "node_off_the_mesh|node=1|node.1.is.not.in.the.program.s.1-node.mesh|1"
                      "unknown_key|nodes=0|.nodes=0..is.not.one.of.node=|1"
                      "empty_window|from=10,to=10|from=10.is.not.before.to=10|1"
                      "cap_zero|cap=0|cap=0..a.record.of.no.bytes|1"
                      "node_twice|node=0,node=0|node=0.is.given.twice|1"
                      "aflow_twice|node=0$<SEMICOLON>--aflow$<SEMICOLON>node=0|--aflow.is.given.twice|1"
                      "not_a_number|to=12ns|to=.12ns..is.not.a.non-negative.integer|1")
            string(REPLACE "|" ";" _f "${_case}")
            list(GET _f 0 _name)
            list(GET _f 1 _spec)
            list(GET _f 2 _msg)
            list(GET _f 3 _with_dir)
            set(_dir_args "")
            if(_with_dir)
                set(_dir_args $<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/aflow_refused_${_name})
            endif()
            add_test(NAME kpu_run_aflow_${_name}
                COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:run>
                    -DARGS=${_aflow_args}${_dir_args}$<SEMICOLON>--aflow$<SEMICOLON>${_spec}
                    -DEXPECT_CODE=2 -DMUST_MATCH=${_msg}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
            set_tests_properties(kpu_run_aflow_${_name} PROPERTIES LABELS "program;driver;cycle;dmm;aflow")
        endforeach()
        set_tests_properties(kpu_run_aflow_run_dir kpu_run_aflow_run_dir_check kpu_run_aflow_run_dir_check_selftest
                             PROPERTIES LABELS "program;driver;cycle;dmm;aflow")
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
    # The matmul end-to-end guide (docs/getting-started/matmul/README.md): each of its matmuls generated by
    # kpu-csp-gen, run by kpu-run with --run-dir, and checked by check_matmul.py (the answer in exact integers,
    # the partial sums, the dataflow, the order of L-CA's transactions); and the checker's self-test, which
    # breaks the 2x2 run one way at a time and expects the check that names the fault to fail.
    set(_mm ${CMAKE_SOURCE_DIR}/docs/getting-started/matmul)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide)   # where the generated programs go
    set(_mm_runs                             # name|deck|kpu-csp-gen's arguments[|kpu-run's extra arguments], comma-separated
        "one_tile|kpu_dmm_1x1|--size,16,--tile,16|--aflow,on"
        "edge_tiles|kpu_dmm_1x1_s1|--m,7,--n,9,--k,6,--tile,4"
        "mesh2x2|kpu_dmm_2x2|--m,32,--n,64,--k,48,--tile,16"
        "mesh2x2_bias|kpu_dmm_2x2|--m,32,--n,64,--k,48,--tile,16,--init,bias"
        "mesh4x4|kpu_dmm_4x4|--size,64,--tile,16"
        "mesh4x4_ragged|kpu_dmm_4x4|--m,30,--n,29,--k,7,--tile,8,--init,bias-row"
        # Preloaded (#1057): every input tile in its node's L3 at 0, no DMA load, so every node starts at once.
        "mesh2x2_preload|kpu_dmm_2x2|--size,128,--tile,64,--preload"
        "mesh4x4_ragged_preload|kpu_dmm_4x4|--m,30,--n,29,--k,7,--tile,8,--init,bias-row,--preload")
    foreach(_r IN LISTS _mm_runs)
        string(REPLACE "|" ";" _f "${_r}")
        list(GET _f 0 _n)
        list(GET _f 1 _deck)
        list(GET _f 2 _gen)
        string(REPLACE "," ";" _gen "${_gen}")
        set(_run_extra "")
        list(LENGTH _f _nf)
        if(_nf GREATER 3)
            list(GET _f 3 _run_extra)
            string(REPLACE "," "$<SEMICOLON>" _run_extra "$<SEMICOLON>${_run_extra}")
        endif()
        set(_dir ${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide/${_n})
        add_test(NAME kpu_run_matmul_guide_${_n}_gen
            COMMAND $<TARGET_FILE:csp-gen> --algo matmul ${_gen}
                    --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/${_deck}.json
                    -o ${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide/${_n}.csp)
        set_tests_properties(kpu_run_matmul_guide_${_n}_gen PROPERTIES LABELS "program;driver;dmm"
                             FIXTURES_SETUP matmul_guide_${_n}_csp)
        # Each run starts from an empty run directory, so nothing in it is left from an earlier build's run.
        add_test(NAME kpu_run_matmul_guide_${_n}_clean COMMAND ${CMAKE_COMMAND} -E rm -rf ${_dir})
        set_tests_properties(kpu_run_matmul_guide_${_n}_clean PROPERTIES LABELS "program;driver;dmm"
                             FIXTURES_SETUP matmul_guide_${_n}_csp)
        add_test(NAME kpu_run_matmul_guide_${_n}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide/${_n}.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/${_deck}.json$<SEMICOLON>--run-dir$<SEMICOLON>${_dir}${_run_extra}
                -DEXPECT_CODE=0
                -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s.*replays.to.L-B.s.values.*operational.laws.hold.*L-T1.+makespan.*L-T1.s.values,.applied.in.its.timed.order,.match.L-B.s.*L-T2..makespan.[0-9]+.cycles.*L-T2.s.values,.applied.in.its.timed.order,.match.L-B.s
                -DMUST_NOT_MATCH=FAILED|not.run
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_matmul_guide_${_n} PROPERTIES LABELS "program;driver;cycle;dmm"
                             FIXTURES_REQUIRED matmul_guide_${_n}_csp FIXTURES_SETUP matmul_guide_${_n})
        # The run directory's trace.tileops is L-B's tile-op trace, whole: kpu-run executes it from the file.
        add_test(NAME kpu_run_matmul_guide_${_n}_tileops
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${_dir}/trace.tileops
                -DEXPECT_CODE=0
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_matmul_guide_${_n}_tileops PROPERTIES LABELS "program;driver;dmm"
                             FIXTURES_REQUIRED matmul_guide_${_n})
        if(KPU_RUN_PYTHON3)
            add_test(NAME kpu_run_matmul_guide_${_n}_check
                COMMAND ${KPU_RUN_PYTHON3} ${_mm}/check_matmul.py ${_dir})
            add_test(NAME kpu_run_matmul_guide_${_n}_run_dir
                COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/check_run_dir.py ${_dir} --status ok)
            set_tests_properties(kpu_run_matmul_guide_${_n}_check kpu_run_matmul_guide_${_n}_run_dir PROPERTIES
                                 LABELS "program;driver;cycle;dmm" FIXTURES_REQUIRED matmul_guide_${_n})
            # The chain check (#1023 step 5) on the three int8 matmuls: every C tile's chain complete, by count.
            set(_chain_results_one_tile 1)
            set(_chain_results_mesh2x2 24)
            set(_chain_results_mesh4x4 16)
            set(_chain_results_mesh2x2_preload 4)     # chains that start at preloaded tiles (#1057)
            set(_chain_results_mesh4x4_ragged_preload 16)
            if(DEFINED _chain_results_${_n})
                add_test(NAME chain_check_matmul_${_n}
                    COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/chain_check.py ${_dir}
                            --results ${_chain_results_${_n}})
                set_tests_properties(chain_check_matmul_${_n} PROPERTIES LABELS "program;cycle;dmm;chain_check;v0.11"
                                     FIXTURES_REQUIRED matmul_guide_${_n})
            endif()
        endif()
    endforeach()
    # The guide's PE-array record (section 5, "The PE-array view"): the one-tile run's aflow/ checked, with the
    # narrowest slack the guide quotes, and the view's data layer held to it (node on PATH, else it skips).
    if(KPU_RUN_PYTHON3)
        set(_one_aflow ${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide/one_tile/aflow)
        add_test(NAME kpu_run_matmul_guide_one_tile_aflow
            COMMAND ${CMAKE_COMMAND} -DCMD=${KPU_RUN_PYTHON3}
                -DARGS=${CMAKE_SOURCE_DIR}/tools/trace/aflow_check.py$<SEMICOLON>${_one_aflow}$<SEMICOLON>--summary
                -DEXPECT_CODE=0 -DMUST_MATCH=node.0:.32.rows,.narrowest.slack.6,.0.seamless.writes,.0.bubbles
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        add_test(NAME kpu_run_matmul_guide_one_tile_array_view
            COMMAND ${KPU_RUN_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/array/test_viewer.py ${_one_aflow})
        set_tests_properties(kpu_run_matmul_guide_one_tile_aflow kpu_run_matmul_guide_one_tile_array_view PROPERTIES
                             LABELS "program;driver;cycle;dmm;aflow" FIXTURES_REQUIRED matmul_guide_one_tile)
    endif()
    # The run directory's trace.tileops is the run's own: one that is not a tile-op trace, or a FIFO, is refused before the run; a
    # write that fails leaves the earlier one whole (run_dir_trace_not_ours.cmake).
    add_test(NAME kpu_run_run_dir_trace_not_ours
        COMMAND ${CMAKE_COMMAND} -DDIR=${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide/trace_not_ours
                -DCMD=$<TARGET_FILE:run>
                -DPROGRAM=${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide/one_tile.csp
                -DDECK=${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json
                -P ${CMAKE_CURRENT_SOURCE_DIR}/run_dir_trace_not_ours.cmake)
    set_tests_properties(kpu_run_run_dir_trace_not_ours PROPERTIES LABELS "program;driver;dmm"
                         FIXTURES_REQUIRED matmul_guide_one_tile_csp)
    if(KPU_RUN_PYTHON3)
        add_test(NAME kpu_run_matmul_guide_check_selftest
            COMMAND ${KPU_RUN_PYTHON3} ${_mm}/test_check_matmul.py ${CMAKE_CURRENT_BINARY_DIR}/runs/matmul_guide/mesh2x2)
        set_tests_properties(kpu_run_matmul_guide_check_selftest PROPERTIES LABELS "program;driver;cycle;dmm"
                             FIXTURES_REQUIRED matmul_guide_mesh2x2)
    endif()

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

        endforeach()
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
        # Two trace outputs naming one file through the junction (the flat machine's --system outputs did, until they
        # retired in M3d-2b-2; CodeRabbit on #800).
        add_test(NAME kpu_run_emit_outputs_through_a_junction
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--emit-tileops$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/junction/logs/t.tileops$<SEMICOLON>--emit-tileops-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/junction/latest/t.tileops
                -DEXPECT_CODE=2
                -DMUST_MATCH=name.the.same.file
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_emit_outputs_through_a_junction
                             PROPERTIES LABELS "program;driver;csp" FIXTURES_REQUIRED junction_dirs)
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
        add_test(NAME kpu_run_emit_outputs_through_a_junction_and_a_relative_link
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1_s1.json$<SEMICOLON>--emit-tileops$<SEMICOLON>${_j2}/data/out/t.tileops$<SEMICOLON>--emit-tileops-result$<SEMICOLON>${_j2}/latest/up/t.tileops
                -DEXPECT_CODE=2
                -DMUST_MATCH=name.the.same.file
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_emit_outputs_through_a_junction_and_a_relative_link
                             PROPERTIES LABELS "program;driver;csp" FIXTURES_REQUIRED junction2_dirs)
    endif()


    # The tile-flow checker (#286 step 3) over real bundles, and its self-test: every
    # invariant must fail on a bundle that breaks it. Skipped without a Python interpreter.
    find_program(KPU_PYTHON3 NAMES python3 python)
    if(KPU_PYTHON3)
        set(_tflow_check ${CMAKE_SOURCE_DIR}/tools/trace/tflow_check.py)
        # Version 3, a trace run's record, is still read: the checker, its self-test and the
        # viewer run on a v3 bundle kept as a fixture (tests/program/tflow/README.md), since
        # the trace's L-T1 executor that wrote it retired (kpu-run-csp-programs step 4e). It is the
        # #279 program: two readers of one tile, the higher-indexed one finishing first, clean
        # at L3 = 5, and the checker's TF9 is what fails it under the old release rule.
        set(_v3_bundle ${CMAKE_SOURCE_DIR}/tests/program/tflow/shared_reader_v3.tflow)
        add_test(NAME tflow_check_shared_reader
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${_v3_bundle})
        add_test(NAME tflow_check_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py ${_v3_bundle})
        # A preload (#1057 step 2): the preloaded matmul's L-T1 and L-T2 records. Each preloaded slot's residency is
        # Seeded, which TF9 accepts as filled by no DMA; without the flag TF9 refuses it (nothing filled the slot).
        set(_preload_dir ${CMAKE_CURRENT_BINARY_DIR}/runs/csp2_preload)
        add_test(NAME kpu_run_csp2_preload_run_dir
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_4_preload.csp$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_1x1.json$<SEMICOLON>--run-dir$<SEMICOLON>${_preload_dir}
                -DEXPECT_CODE=0
                -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s.*L-T1.s.values,.applied.in.its.timed.order,.match.L-B.s.*L-T2.s.values,.applied.in.its.timed.order,.match.L-B.s
                -DMUST_NOT_MATCH=FAILED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_csp2_preload_run_dir PROPERTIES LABELS "program;driver;csp2;v0.11"
                             FIXTURES_SETUP csp2_preload_run_dir)
        add_test(NAME tflow_check_csp2_preload_lt1 COMMAND ${KPU_PYTHON3} ${_tflow_check} ${_preload_dir}/tflow)
        add_test(NAME tflow_check_csp2_preload_lt2 COMMAND ${KPU_PYTHON3} ${_tflow_check} ${_preload_dir}/lt2.tflow)
        set_tests_properties(tflow_check_csp2_preload_lt1 tflow_check_csp2_preload_lt2 PROPERTIES
                             LABELS "program;trace;csp2;v0.11" FIXTURES_REQUIRED csp2_preload_run_dir)
        # Step 3: its L-CA record. P1 finds each preload's slot placed from 0 by no event; its chain starts at them.
        add_test(NAME dflow_check_csp2_preload COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_check.py ${_preload_dir}/dflow)
        add_test(NAME chain_check_csp2_preload
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/chain_check.py ${_preload_dir} --results 1)
        add_test(NAME mflow_check_csp2_preload COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py ${_preload_dir}/mem.mflow)
        set_tests_properties(dflow_check_csp2_preload chain_check_csp2_preload mflow_check_csp2_preload PROPERTIES
                             LABELS "program;cycle;trace;csp2;v0.11" FIXTURES_REQUIRED csp2_preload_run_dir)
        # The viewer (#286 step 4): pack a real bundle, refuse a non-bundle, parse the script.
        add_test(NAME tileflow_viewer_smoke
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_viewer.py
                    ${_v3_bundle})

        # The movement ladder's machine records (#937): each rung run with --run-dir, every record passing its checker,
        # each L3 residency's address and each DMA engine's DRAM traffic as its sidecar states, and each record twin
        # failing its checker by exactly the rules it states (tests/program/ladder/README.md).
        add_test(NAME ladder_records
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/program/ladder/check_records.py $<TARGET_FILE:run>
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/ladder)
        set_tests_properties(ladder_records PROPERTIES LABELS "program;driver;cycle;ladder;v0.11"
                             FIXTURES_SETUP ladder_records_run)
        # check_records.py's own tests (#1011): a malformed sidecar edit is that twin's problem, and a rung that raises
        # fails alone, the next still run.
        add_test(NAME ladder_records_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tests/program/ladder/test_check_records.py $<TARGET_FILE:run>
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/ladder_selftest)
        set_tests_properties(ladder_records_selftest PROPERTIES LABELS "program;driver;cycle;ladder;v0.11")
        # The L1 stations' record rules (#962): M7's L-T2 record, which ladder_records writes, broken one way at a time.
        add_test(NAME tflow_check_l1_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check_l1.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/ladder/m7_pass_collect/lt2.tflow)
        set_tests_properties(tflow_check_l1_selftest PROPERTIES FIXTURES_REQUIRED ladder_records_run
                             LABELS "program;tileflow;ladder;v0.11")
        # The chain check (#1023 step 5): every rung's result chains complete, back to DRAM and forward to L3, DRAM or
        # its held L2 slot, each rung with its number of results. And the check's own tests, on M7's and M7a's records broken.
        foreach(_rc c1_round_trip:0 c2_push_then_feed:0 m1_load:0 m1_load_2x2:0 m2_store:0 m3_push_east:0
                    m3b_push_two_hops:0 m4_feed:0 m4b_feed_permuted:0 m5_drain:0 m6_stream:0 m6_stream_pass:1
                    m7_pass_collect:1 m7a_collect:1 m7b_collect_relu:1)
            string(REPLACE ":" ";" _rc ${_rc})
            list(GET _rc 0 _rung)
            list(GET _rc 1 _results)
            add_test(NAME chain_check_ladder_${_rung}
                COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/chain_check.py
                        ${CMAKE_CURRENT_BINARY_DIR}/runs/ladder/${_rung} --results ${_results})
            set_tests_properties(chain_check_ladder_${_rung} PROPERTIES FIXTURES_REQUIRED ladder_records_run
                                 LABELS "program;cycle;ladder;chain_check;v0.11")
        endforeach()
        add_test(NAME chain_check_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_chain_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/ladder
                    ${_preload_dir})
        set_tests_properties(chain_check_selftest PROPERTIES FIXTURES_REQUIRED "ladder_records_run;csp2_preload_run_dir"
                             LABELS "program;cycle;ladder;chain_check;v0.11")
        # The Station view (#1023 step 6) over the server's windows of recorded runs: a ladder rung on one node and on
        # a 2x2 mesh, the pass and the collect, and the matmul guide's three (stations.js under Node; skips without it).
        add_test(NAME kpu_station_view_runs
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/stations/test_viewer.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs ladder/m1_load_2x2 ladder/m7_pass_collect ladder/m7a_collect
                    matmul_guide/one_tile matmul_guide/mesh2x2 matmul_guide/mesh4x4)
        set_tests_properties(kpu_station_view_runs PROPERTIES LABELS "program;cycle;ladder;viewer;v0.11"
                             FIXTURES_REQUIRED "ladder_records_run;matmul_guide_one_tile;matmul_guide_mesh2x2;matmul_guide_mesh4x4")

        add_test(NAME tileflow_bind_t64
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_bind.py
                    ${KPU_V6}/csp_t64.tflow
                    ${CMAKE_BINARY_DIR}/tools/floorplan/t64_floorplan.json)
        set_tests_properties(tileflow_bind_t64 PROPERTIES FIXTURES_REQUIRED t64_floorplan)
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
        add_test(NAME tileflow_bind_csp_t4
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_bind.py
                    ${KPU_V6}/csp_t4.tflow
                    ${CMAKE_BINARY_DIR}/tools/floorplan/t4_floorplan.json)
        set_tests_properties(tileflow_bind_csp_t4 PROPERTIES FIXTURES_REQUIRED t4_floorplan)
        # Residency across operators (step 4d): an inherited slot is Seeded, a retained one Held,
        # and both records keep all nine invariants.
        foreach(_chain matmul_relu_retain_32_t16 bias_inherit_32_t16)
            add_test(NAME tflow_check_csp_${_chain}
                COMMAND ${KPU_PYTHON3} ${_tflow_check} ${KPU_V6}/csp_${_chain}.tflow)
            set_tests_properties(tflow_check_csp_${_chain} PROPERTIES DEPENDS kpu_run_csp_tflow_${_chain})
            set_tests_properties(tflow_check_csp_${_chain} PROPERTIES LABELS "program;tileflow;csp")
        endforeach()
        set_tests_properties(tflow_check_csp_t4 tflow_check_csp_linear tflow_check_v4_selftest tileflow_viewer_csp_smoke tileflow_bind_csp_t4 PROPERTIES LABELS "program;tileflow;csp")

        set_tests_properties(tflow_check_shared_reader tflow_check_selftest tileflow_viewer_smoke tileflow_bind_t64 PROPERTIES LABELS "program;tileflow")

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
                -DMUST_MATCH=every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s.*L-T1..makespan.[0-9]+.cycles.*L-T1.s.values,.applied.in.its.timed.order,.match.L-B.s.*L-T2..makespan.[0-9]+.cycles.*L-T2.s.values,.applied.in.its.timed.order,.match.L-B.s
                -DMUST_NOT_MATCH=FAILED|not.timed
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_p1_tflow PROPERTIES FIXTURES_REQUIRED dcsp_p1_program FIXTURES_SETUP dcsp_p1_tflow)
        add_test(NAME tflow_check_dcsp_p1
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/tflow)
        add_test(NAME tflow_check_v7_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/tflow TflowCheckV7SelfTest)
        set_tests_properties(tflow_check_dcsp_p1 tflow_check_v7_selftest PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow)
        # L-T2's record (#286's first slice): lt2.tflow, the same run timed at L-T2 with each resource's transactions,
        # which tflow_check holds to every invariant (TF15-TF17 its own), and the checker's L-T2 rules fail on a bundle
        # that breaks them; the viewer reads it.
        add_test(NAME tflow_check_dcsp_p1_lt2
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/lt2.tflow)
        add_test(NAME tflow_check_lt2_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/lt2.tflow TflowCheckLt2SelfTest)
        add_test(NAME tileflow_viewer_lt2
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/tileflow/test_viewer.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/lt2.tflow)
        set_tests_properties(tflow_check_dcsp_p1_lt2 tflow_check_lt2_selftest tileflow_viewer_lt2 PROPERTIES
            FIXTURES_REQUIRED dcsp_p1_tflow LABELS "program;tileflow;csp;dmm;lt2")
        # A run of one level writes its own record and removes the other level's, so a viewer opened on the directory
        # never shows an earlier run's: L-T2 alone writes lt2.tflow/ and removes tflow/, and L-T1 alone the reverse.
        add_test(NAME kpu_run_dcsp_p1_one_level_records
            COMMAND ${KPU_PYTHON3} -c "import json, os, shutil, subprocess, sys; d = sys.argv[1]; shutil.rmtree(d, ignore_errors=True); cmd = sys.argv[2:]; arts = lambda: json.load(open(os.path.join(d, 'run.json'))).get('artifacts', {}); steps = [([], {'tflow', 'lt2_tflow'}), (['--level', 'resource-transactional'], {'lt2_tflow'}), (['--level', 'block-sequential'], {'tflow'})]; ok = True\nfor extra, want in steps:\n    p = subprocess.run(cmd + extra, capture_output=True, text=True); a = arts(); got = {k for k in a if k in ('tflow', 'lt2_tflow')}; there = {k for k, n in (('tflow', 'tflow'), ('lt2_tflow', 'lt2.tflow')) if os.path.isdir(os.path.join(d, n))}; print(extra, p.returncode, sorted(got), sorted(there)); ok = ok and p.returncode == 0 and got == want and there == want\nsys.exit(0 if ok else 1)"
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_levels $<TARGET_FILE:run> --program ${CMAKE_CURRENT_BINARY_DIR}/p1_2x2.dcsp
                    --deploy ${_dmm2} --run-dir ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_levels)
        set_tests_properties(kpu_run_dcsp_p1_one_level_records PROPERTIES FIXTURES_REQUIRED dcsp_p1_program
            LABELS "program;tileflow;csp;dmm;lt2")
        # An lt2.tflow/ that holds something else is left as it is, and noted; the run keeps its other records and its
        # result (CodeRabbit's local review of #286: write_tflow would have added the record beside it).
        add_test(NAME kpu_run_dcsp_p1_lt2_tflow_foreign
            COMMAND ${KPU_PYTHON3} -c "import json, os, shutil, subprocess, sys; d = sys.argv[1]; shutil.rmtree(d, ignore_errors=True); os.makedirs(os.path.join(d, 'lt2.tflow')); open(os.path.join(d, 'lt2.tflow', 'mine.txt'), 'w').write('keep'); p = subprocess.run(sys.argv[2:], capture_output=True, text=True); m = json.load(open(os.path.join(d, 'run.json'))); a = m.get('artifacts', {}); left = sorted(os.listdir(os.path.join(d, 'lt2.tflow'))); ok = p.returncode == 0 and m.get('status') == 'ok' and 'tflow' in a and 'lt2_tflow' not in a and left == ['mine.txt'] and 'lt2.tflow/) is not written' in p.stdout; print(p.stdout[-400:], m.get('status'), sorted(a), left); sys.exit(0 if ok else 1)"
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_lt2_foreign $<TARGET_FILE:run> --program ${CMAKE_CURRENT_BINARY_DIR}/p1_2x2.dcsp
                    --deploy ${_dmm2} --run-dir ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_lt2_foreign)
        set_tests_properties(kpu_run_dcsp_p1_lt2_tflow_foreign PROPERTIES FIXTURES_REQUIRED dcsp_p1_program
            LABELS "program;tileflow;csp;dmm;lt2")
        # A tile-flow bundle with a file of someone else's beside it is not removed by a run without that record: an
        # earlier run's lt2.tflow/ (a real one, its manifest kpu-tflow) plus mine.txt survives an L-T1-only run, noted
        # (CodeRabbit on #286: removing the bundle took the unrelated file with it).
        add_test(NAME kpu_run_dcsp_p1_lt2_tflow_not_removed_with_others
            COMMAND ${KPU_PYTHON3} -c "import json, os, shutil, subprocess, sys; d = sys.argv[1]; src = sys.argv[2]; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); shutil.copytree(src, os.path.join(d, 'lt2.tflow')); open(os.path.join(d, 'lt2.tflow', 'mine.txt'), 'w').write('keep'); p = subprocess.run(sys.argv[3:] + ['--level', 'block-sequential'], capture_output=True, text=True); a = json.load(open(os.path.join(d, 'run.json'))).get('artifacts', {}); left = os.listdir(os.path.join(d, 'lt2.tflow')); ok = p.returncode == 0 and 'lt2_tflow' not in a and 'tflow' in a and 'mine.txt' in left and 'manifest.json' in left and 'lt2.tflow/ is not removed' in p.stdout; print(p.stdout[-400:], sorted(a), sorted(left)); sys.exit(0 if ok else 1)"
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_lt2_others ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/lt2.tflow
                    $<TARGET_FILE:run> --program ${CMAKE_CURRENT_BINARY_DIR}/p1_2x2.dcsp
                    --deploy ${_dmm2} --run-dir ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_lt2_others)
        # A bundle file hard-linked to a file elsewhere is not rewritten: the shared file keeps its content, and the run
        # notes it (CodeRabbit on #936: write_tflow truncates the shared inode).
        add_test(NAME kpu_run_dcsp_p1_lt2_tflow_hard_link_kept
            COMMAND ${KPU_PYTHON3} -c "import json, os, shutil, subprocess, sys; d = sys.argv[1]; src = sys.argv[2]; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); shutil.copytree(src, os.path.join(d, 'lt2.tflow')); out = os.path.join(d, 'outside.json'); m = json.load(open(os.path.join(src, 'manifest.json'))); m['marker'] = 1; json.dump(m, open(out, 'w')); os.remove(os.path.join(d, 'lt2.tflow', 'manifest.json')); os.link(out, os.path.join(d, 'lt2.tflow', 'manifest.json')); p = subprocess.run(sys.argv[3:], capture_output=True, text=True); a = json.load(open(os.path.join(d, 'run.json'))).get('artifacts', {}); kept = json.load(open(out)).get('marker') == 1; ok = p.returncode == 0 and kept and 'lt2_tflow' not in a and 'lt2.tflow/) is not written' in p.stdout; print(p.stdout[-300:], kept, sorted(a)); sys.exit(0 if ok else 1)"
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_lt2_linked ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/lt2.tflow
                    $<TARGET_FILE:run> --program ${CMAKE_CURRENT_BINARY_DIR}/p1_2x2.dcsp
                    --deploy ${_dmm2} --run-dir ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1_lt2_linked)
        set_tests_properties(kpu_run_dcsp_p1_lt2_tflow_hard_link_kept PROPERTIES
            FIXTURES_REQUIRED "dcsp_p1_program;dcsp_p1_tflow" LABELS "program;tileflow;csp;dmm;lt2")
        set_tests_properties(kpu_run_dcsp_p1_lt2_tflow_not_removed_with_others PROPERTIES
            FIXTURES_REQUIRED "dcsp_p1_program;dcsp_p1_tflow" LABELS "program;tileflow;csp;dmm;lt2")
        # Each DMA engine's memory-flow record (M3c), one an engine as its LPDDR5 channel is: the 2x2 machine has four,
        # mem.mflow and mem.dma<e>.mflow, and each answers to the memory-side invariants (mflow_check.py).
        foreach(_e mem.mflow mem.dma1.mflow mem.dma2.mflow mem.dma3.mflow)
            add_test(NAME mflow_check_dcsp_p1_${_e}
                COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/mflow_check.py ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/${_e})
            set_tests_properties(mflow_check_dcsp_p1_${_e} PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow LABELS "memory;dmm")
        endforeach()
        # M8 on a machine run (#799): each engine's record against its own counts in run.json (result.mflow,
        # result.mflow_dma<e>) and its counter rows (dma<e>, dma<e>.lpddr5), and M7 and M8 failing on a copy that breaks
        # them. The checks above already run M8 on every engine's record (the clean case).
        add_test(NAME mflow_check_run_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_mflow_check_run.py ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1)
        set_tests_properties(mflow_check_run_selftest PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow LABELS "memory;dmm;tools")
        # check_run_dir.py's self-test on a run directory that holds tflow/: the optional bundle, named and whole.
        add_test(NAME kpu_run_dcsp_p1_run_dir_check_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_check_run_dir.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1)
        set_tests_properties(kpu_run_dcsp_p1_run_dir_check_selftest PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow)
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
                -DMUST_MATCH=L-CA..not.run:.*trsm.*L-B.s.tile-op.trace.is.not.made:.*renaming.call.*L-T1..makespan.[0-9]+.cycles.*L-T1.s.values,.applied.in.its.timed.order,.match.L-B.s.*L-T2..makespan.[0-9]+.cycles.*L-T2.s.values,.applied.in.its.timed.order,.match.L-B.s
                -DMUST_NOT_MATCH=FAILED
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_dcsp_lu_tflow PROPERTIES FIXTURES_SETUP dcsp_lu_tflow)
        add_test(NAME tflow_check_dcsp_lu
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_lu/tflow)
        set_tests_properties(tflow_check_dcsp_lu PROPERTIES FIXTURES_REQUIRED dcsp_lu_tflow)
        # The bound LU at L-T2: its permuted feeds read their pivots as side operands, which TF16 and TF17 hold to their legs.
        add_test(NAME tflow_check_dcsp_lu_lt2
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_lu/lt2.tflow)
        set_tests_properties(tflow_check_dcsp_lu_lt2 PROPERTIES FIXTURES_REQUIRED dcsp_lu_tflow LABELS "program;tileflow;csp;dmm;lt2")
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

    # The options that fed the trace's L-T1 executor are refused by name for a tile-op trace, with
    # where their job went (kpu-run-csp-programs step 4e), never ignored.
    foreach(_retired tflow timeline streams)
        add_test(NAME kpu_run_tileops_refuses_${_retired}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--${_retired}$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/should_not_exist_${_retired}
                -DEXPECT_CODE=2
                -DMUST_MATCH=--${_retired}.times.a.tile-op.trace.s.L-T1.run,.which.retired.*kpu-csp-gen
                -DMUST_NOT_MATCH=values.vs
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
        )
        set_tests_properties(kpu_run_tileops_refuses_${_retired} PROPERTIES LABELS "program;driver")
    endforeach()

    # An option present without its value must be an ERROR, not a silent absence: a
    # terminal --timeline once read as "no timeline requested".
    add_test(NAME kpu_run_rejects_valueless_option
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--emit-tileops
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-tileops:.missing.value
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_rejects_valueless_option PROPERTIES LABELS "program;driver")

    # --step on a tile-op trace re-executes it at L-B, one op per step. (A CSP program's L-T1
    # replay is kpu_run_csp_step_lt1, below.)
    add_test(NAME kpu_run_step_behavioral
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--level$<SEMICOLON>behavioral$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>4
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
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>4
            -DEXPECT_CODE=0
            -DMUST_MATCH=stopped.after.4.of
            -DMUST_NOT_MATCH=stopped.after.5.of
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_step_limit_is_exact PROPERTIES LABELS "program;driver")

    # --emit-tileops-result must be written only AFTER the comparison agrees, so a run whose
    # levels disagreed cannot leave a file that looks like a golden expected output. A tile-op trace
    # program runs at L-B alone, so there is no verdict to wait for and it is written; the
    # ordering contract (OK before wrote) is kpu_run_csp_emit_result's.
    add_test(NAME kpu_run_emit_after_agreement
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--emit-tileops$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/emit.tileops$<SEMICOLON>--emit-tileops-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/emit.result.tileops
            -DEXPECT_CODE=0
            -DMUST_MATCH=wrote.*emit.tileops.*L-B.ran.the.oracle.*wrote.*emit.result.tileops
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
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.tileops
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
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_32x32x32_t16_kernel.tileops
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
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_32x32x32_t16_kernel.tileops$<SEMICOLON>--fill-inputs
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
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.tileops$<SEMICOLON>--fill-inputs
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
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.tileops$<SEMICOLON>--algo$<SEMICOLON>lu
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
            -DARGS=--program$<SEMICOLON>${_corpus}/needs_a_newer_reader.tileops
            -DEXPECT_CODE=2
            -DMUST_MATCH=requires.a.reader
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_program_refuses_newer_reader PROPERTIES
        LABELS "program;driver")

    # ---- a CSP program (docs/plans/kpu-run-csp-programs.md step 2) -----------------
    # The program is the input; its tile-op trace is its oracle. Fixtures are written by kpu-csp-gen.
    set(_csp ${CMAKE_SOURCE_DIR}/tests/program/csp)

    add_test(NAME kpu_run_csp_matmul
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=csp.2.[A-Za-z0-9_]+.on.dmm1x1_s1.*L-CA..not.run:.*fp32.*tile-op.trace..[0-9]+.ops..replays.to.L-B.s.values.*L-T1..makespan.*L-T1.s.values,.applied.in.its.timed.order,.match.L-B.s.*L-T2..makespan.[0-9]+.cycles.*L-T2.s.values,.applied.in.its.timed.order,.match.L-B.s
            -DMUST_NOT_MATCH=FAILED
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # Through the platform (step 4a): every level's run id, and the agreed values written only
    # after the comparison passed.
    add_test(NAME kpu_run_csp_emit_result
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/linear_64_t16_relu.csp$<SEMICOLON>--inputs$<SEMICOLON>${_corpus}/linear_64_t16_relu.tileops$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--emit-tileops-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/linear_csp.result.tileops
            -DEXPECT_CODE=0
            -DMUST_MATCH=inputs.from.*linear_64_t16_relu.tileops.*replays.to.L-B.s.values.*wrote.*every.operand
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # ...and a tile-op trace, which runs at L-B on one deployment, refuses a repeated --deploy rather
    # than reading the first.
    add_test(NAME kpu_run_tileops_refuses_sweep
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.tileops$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_t4.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--deploy.is.repeated.*tile-op.trace.runs.at.L-B.on.one.deployment
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # The Combiner's integer epilogue (#427): a requantized linear, add(b[j]), scale and relu on the Combiner, b in
    # int32, written as csp 2 by the native generator (M5-2a), at L-B and L-T1; the mesh machine does not run an
    # epilogue yet (#794).
    add_test(NAME csp_gen_linear_requant
        COMMAND $<TARGET_FILE:csp-gen> --distributed --algo linear --size 64 --tile 16 --target ${_deploy}/kpu_dmm_1x1_s1.json
                --requant 3,9 -o ${CMAKE_CURRENT_BINARY_DIR}/linear_requant.csp)
    add_test(NAME kpu_run_csp_linear_requant
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/linear_requant.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run:.*tile-op.trace..[0-9]+.ops..replays.to.L-B.s.values
            -DMUST_NOT_MATCH=FAILED
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # A fixture, not DEPENDS: `ctest -R kpu_run_csp_linear_requant` alone must still generate it.
    set_tests_properties(csp_gen_linear_requant PROPERTIES FIXTURES_SETUP linear_requant_csp)
    set_tests_properties(kpu_run_csp_linear_requant PROPERTIES FIXTURES_REQUIRED linear_requant_csp)
    # Calibration (#458): timing answers to L-CA, so kpu-run reports L-T1's makespan against L-CA's
    # on every run that has both. Report only: recorded here on reference programs, not held to a
    # tolerance until the cycle-accurate tile (#401) settles L-CA's fabric timing.

    # A per-channel scale (#427): synthesized multipliers and shifts keep the scale's domains
    # (#457; driver::operand_roles), so the program runs at every level with no --inputs. A shift
    # outside 0..62, given explicitly, is still refused (test_csp_requant: "refuses bad values").
    add_test(NAME csp_gen_linear_requant_channels
        COMMAND $<TARGET_FILE:csp-gen> --distributed --algo linear --size 64 --tile 16 --target ${_deploy}/kpu_dmm_1x1_s1.json
                --requant 3,9 --requant-channels -o ${CMAKE_CURRENT_BINARY_DIR}/linear_requant_channels.csp)
    add_test(NAME kpu_run_csp_requant_channels_synthesized
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/linear_requant_channels.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run:.*tile-op.trace..[0-9]+.ops..replays.to.L-B.s.values
            -DMUST_NOT_MATCH=outside.0..62
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(csp_gen_linear_requant_channels PROPERTIES FIXTURES_SETUP linear_requant_channels_csp)
    set_tests_properties(kpu_run_csp_requant_channels_synthesized PROPERTIES FIXTURES_REQUIRED linear_requant_channels_csp)
    add_test(NAME kpu_run_csp_lu_skips_lca
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/lu_64_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run:.*laswp.*tile-op.trace..[0-9]+.ops..replays.to.L-B.s.values
            -DMUST_NOT_MATCH=FAILED
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # A CSP program runs translated onto csp 2 (the one-format migration's M3d-2a), on a mesh deck: an int8 matmul at
    # every level, its run directory whole and its records held to the invariants; a plain deck, or none, refused
    # with the mesh deck to use; the tile-op trace it writes runs as a trace; a program L-CA does not model yet (the
    # LU's laswp) runs at L-B and L-T1, and its run directory says why L-CA did not run.
    set(_s1m ${_deploy}/kpu_dmm_1x1_s1.json)
    add_test(NAME kpu_run_csp_int8_every_level
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8
            -DEXPECT_CODE=0
            -DMUST_MATCH=csp.2.[A-Za-z0-9_]+.on.*L-CA..[0-9.]+.ns.*every.tile.the.machine.left.in.L3,.L2.and.DRAM.matches.L-B.s.*replays.to.L-B.s.values.*operational.laws.hold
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
        # Its record has calls that stream A and B at once (two streamers, the s1 node): TF7's version-7 rule.
        add_test(NAME tflow_check_v7_selftest_csp_int8
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_tflow_check.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_int8/tflow TflowCheckV7SelfTest)
        set_tests_properties(kpu_run_csp_int8_run_dir_check mflow_check_csp_int8 dflow_mesh_check_csp_int8
                             tflow_check_csp_int8 tflow_check_v7_selftest_csp_int8 PROPERTIES
                             FIXTURES_REQUIRED csp_int8_run LABELS "program;driver;csp;dmm;memory")
        add_test(NAME kpu_run_csp_lu_run_dir
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/lu_64_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_lu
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
    # The flat machine's options retired with its path (M3d-2b-2): each is refused by name, with where its job went.
    foreach(_opt window trace-limit no-compare tflow dflow dflow-limit dflow-values dflow-values-cap dflow-lt1
                 dflow-lca timeline bubbles tile-commands memory-subsystem memory-trace memory-counters
                 memory-mflow compute-subsystem compute-trace compute-counters compute-heatmap system system-trace
                 system-counters)
        set(_why ".")
        if(_opt STREQUAL "timeline")
            set(_why ".*#791")
        elseif(_opt STREQUAL "bubbles")
            set(_why ".*#792")
        elseif(_opt STREQUAL "tile-commands")
            set(_why ".*#397")
        endif()
        add_test(NAME kpu_run_csp_retired_${_opt}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--${_opt}
                -DEXPECT_CODE=2
                -DMUST_MATCH=--${_opt}.retired.with.the.flat.machine.s.path${_why}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        set_tests_properties(kpu_run_csp_retired_${_opt} PROPERTIES LABELS "program;driver;csp")
    endforeach()
    # --step walks a csp 2 program after its run (#781; #283 step 5): at L-B an action a step, executed (the default),
    # and with --level resource-transactional at L-T2 a resource transaction a step, each action's values taking effect
    # once it finishes. L-T1 and L-CA do not step yet, and --step-limit alone is a usage error.
    set(_step_prog ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_7x5x6_t3x2x4.csp)
    add_test(NAME kpu_run_csp_step_lb
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_step_prog}$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>6
            -DEXPECT_CODE=0
            -DMUST_MATCH=stepping.L-B:.[0-9]+.steps..an.action,.executed.a.step.,.showing.the.first.6.*1..dma.0,.0.,.line.[0-9]+:.load.[AB].0,0..to.l3.0.:[0-9].*stopped.after.6.of.[0-9]+.steps
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_step_lt2
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_step_prog}$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--level$<SEMICOLON>resource-transactional$<SEMICOLON>--step$<SEMICOLON>--step-limit$<SEMICOLON>12
            -DEXPECT_CODE=0
            -DMUST_MATCH=stepping.L-T2:.[0-9]+.steps..a.resource.transaction.a.step.,.showing.the.first.12.*1..@0.00.+memory.0..read.block.1/1.of.[AB].0,0.,.load.of.dma.0,.0.,.line.*ran.dma.0,.0.,.line.[0-9]+:.load.*stopped.after.12.of.[0-9]+.steps
            -DMUST_NOT_MATCH=stepping.L-B
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_step_lt1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_step_prog}$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--level$<SEMICOLON>block-sequential$<SEMICOLON>--step
            -DEXPECT_CODE=2
            -DMUST_MATCH=--step:.stepping.a.csp.2.program.at.block-sequential.is.not.implemented
            -DMUST_NOT_MATCH=L-T1..makespan
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_step_lca
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_step_prog}$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--level$<SEMICOLON>cycle-accurate$<SEMICOLON>--step
            -DEXPECT_CODE=2
            -DMUST_MATCH=--step:.stepping.a.csp.2.program.at.cycle-accurate.is.not.implemented.*.625
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_step_limit_alone
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_step_prog}$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--step-limit$<SEMICOLON>3
            -DEXPECT_CODE=2
            -DMUST_MATCH=--step-limit.limits.--step,.which.is.not.given
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_csp_step_lb kpu_run_csp_step_lt2 kpu_run_csp_step_lt1 kpu_run_csp_step_lca
                         kpu_run_csp_step_limit_alone PROPERTIES LABELS "program;driver;csp;lt2;step")
    # --level selects one timed level beside L-B, the oracle (#283): resource-transactional runs L-T2 alone, and says
    # the others were not run; every level runs by default. An unknown level, or two, is refused.
    add_test(NAME kpu_run_csp_level_lt2
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--level$<SEMICOLON>resource-transactional
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run:.--level.resource-transactional.selects.L-T2.only.*replays.to.L-B.s.values.*L-T1..not.run:.--level.resource-transactional.selects.L-T2.only.*L-T2..makespan.[0-9]+.cycles,.[0-9]+.resource.transactions.*L-T2.s.busiest.resources:.*%.*L-T2.s.values,.applied.in.its.timed.order,.match.L-B.s
            -DMUST_NOT_MATCH=FAILED|not.timed|L-T1..makespan
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_level_lt1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--level$<SEMICOLON>L-T1
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run:.--level.block-sequential.selects.L-T1.only.*L-T1..makespan.[0-9]+.cycles.*L-T2..not.run:.--level.block-sequential
            -DMUST_NOT_MATCH=FAILED|L-T2..makespan
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_level_unknown
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--level$<SEMICOLON>lt3
            -DEXPECT_CODE=2
            -DMUST_MATCH=unknown.--level..lt3.
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_level_twice
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--level$<SEMICOLON>lt1$<SEMICOLON>--level$<SEMICOLON>lt2
            -DEXPECT_CODE=2
            -DMUST_MATCH=--level.is.given.twice
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    if(KPU_PYTHON3)
        # A value given empty (`--level "$LEVEL"` with LEVEL unset) is not all: refused, not every level run (CodeRabbit's
        # local review of #283 step 3). Through Python: expect_exit.cmake's argument list drops an empty argument.
        add_test(NAME kpu_run_csp_level_empty
            COMMAND ${KPU_PYTHON3} -c "import subprocess, sys; p = subprocess.run(sys.argv[1:] + ['--level', ''], capture_output=True, text=True); print(p.returncode, p.stderr[-300:]); sys.exit(0 if p.returncode == 2 and \"unknown --level ''\" in p.stderr else 1)"
                    $<TARGET_FILE:run> --program ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp --deploy ${_s1m})
        # A run that writes no tile-flow record (--level without L-T1) removes an earlier run's tflow/ from its run
        # directory, and run.json does not name one (CodeRabbit's local review of #283 step 3).
        add_test(NAME kpu_run_csp_level_removes_stale_tflow
            COMMAND ${KPU_PYTHON3} -c "import json, os, shutil, subprocess, sys; d = sys.argv[1]; shutil.rmtree(d, ignore_errors=True); cmd = sys.argv[2:] + ['--run-dir', d]; a = subprocess.run(cmd, capture_output=True, text=True); had = os.path.isdir(os.path.join(d, 'tflow')); b = subprocess.run(cmd + ['--level', 'resource-transactional'], capture_output=True, text=True); m = json.load(open(os.path.join(d, 'run.json'))); ok = a.returncode == 0 and had and b.returncode == 0 and not os.path.exists(os.path.join(d, 'tflow')) and 'tflow' not in m.get('artifacts', {}); print(a.returncode, had, b.returncode, os.path.exists(os.path.join(d, 'tflow')), sorted(m.get('artifacts', {}))); sys.exit(0 if ok else 1)"
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_level_stale_tflow $<TARGET_FILE:run>
                    --program ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp --deploy ${_s1m})
        # A run without L-CA leaves none of an earlier run's machine records (#872): dflow/, xue/, lb.dflow/,
        # structure.json, counters.json and mem.mflow/ go, and a structure.json that is not the run's own is refused.
        add_test(NAME kpu_run_csp_removes_stale_machine_records
            COMMAND ${KPU_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test_stale_machine_records.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_stale_machine_records $<TARGET_FILE:run>
                    --program ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp --deploy ${_s1m})
        set_tests_properties(kpu_run_csp_level_empty kpu_run_csp_level_removes_stale_tflow
                             kpu_run_csp_removes_stale_machine_records
                             PROPERTIES LABELS "program;driver;csp;lt2")
    endif()
    # A timed level that cannot run the program on the deployment fails the run (CodeRabbit on #871): a 2x2 LU on a
    # 1x1 deck names memory controllers L-T2 does not have. A call with no cost yet (P3's rowsum) is only "not timed",
    # at L-T1 and L-T2, and the run passes on L-CA's check.
    add_test(NAME kpu_run_csp_lt2_deploy_mismatch
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1.json$<SEMICOLON>--level$<SEMICOLON>resource-transactional
            -DEXPECT_CODE=1
            -DMUST_MATCH=FAILED:.L-T2:.the.deployment.has.no.memory
            -DMUST_NOT_MATCH=L-T2..not.timed
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_rowsum_gen
        COMMAND $<TARGET_FILE:csp-gen> --distributed --algo rowsum --size 32 --tile 16 --target ${_deploy}/kpu_dmm_2x2.json
                -o ${CMAKE_CURRENT_BINARY_DIR}/rowsum_2x2.csp)
    set_tests_properties(kpu_run_csp_rowsum_gen PROPERTIES FIXTURES_SETUP kpu_run_rowsum LABELS "program;driver;csp;lt2")
    add_test(NAME kpu_run_csp_no_cost_not_timed
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/rowsum_2x2.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=every.tile.the.machine.left.*L-T1..not.timed:.*no.cost.yet.*L-T2..not.timed:.*no.cost.yet
            -DMUST_NOT_MATCH=FAILED
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    set_tests_properties(kpu_run_csp_no_cost_not_timed PROPERTIES FIXTURES_REQUIRED kpu_run_rowsum TIMEOUT 120)
    set_tests_properties(kpu_run_csp_level_lt2 kpu_run_csp_level_lt1 kpu_run_csp_level_unknown kpu_run_csp_level_twice
                         kpu_run_csp_lt2_deploy_mismatch kpu_run_csp_no_cost_not_timed
                         PROPERTIES LABELS "program;driver;csp;lt2")
    # A repeated --deploy is a sweep (#782): one deployment given twice is refused, since each runs once, in a run
    # directory named after it.
    add_test(NAME kpu_run_csp_sweep_takes_a_deployment_once
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}
            -DEXPECT_CODE=2
            -DMUST_MATCH=--deploy.names.two.deployments.called
            "-DMUST_NOT_MATCH=== "
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # A run directory whose bundle path holds something that is not that bundle is refused before anything is
    # written, and what is there is kept (local review of M3d-2b-2: a stale engine's mem.mflow was removed whatever
    # it held).
    set(_foreign ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_foreign)
    add_test(NAME kpu_run_csp_foreign_bundle_clean
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${_foreign})   # a rerun starts without the last run's records
    add_test(NAME kpu_run_csp_foreign_bundle_setup
        COMMAND ${CMAKE_COMMAND} -E make_directory ${_foreign}/mem.mflow)
    set_tests_properties(kpu_run_csp_foreign_bundle_clean PROPERTIES FIXTURES_SETUP csp_foreign)
    add_test(NAME kpu_run_csp_foreign_bundle_file
        COMMAND ${CMAKE_COMMAND} -E touch ${_foreign}/mem.mflow/notes.txt)
    set_tests_properties(kpu_run_csp_foreign_bundle_setup PROPERTIES FIXTURES_SETUP csp_foreign
                         DEPENDS kpu_run_csp_foreign_bundle_clean)
    set_tests_properties(kpu_run_csp_foreign_bundle_file PROPERTIES FIXTURES_SETUP csp_foreign DEPENDS kpu_run_csp_foreign_bundle_setup)
    add_test(NAME kpu_run_csp_refuses_a_foreign_bundle_path
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${_foreign}
            -DEXPECT_CODE=2
            -DMUST_MATCH=mem.mflow.holds.something.that.is.not.a.kpu-mflow.bundle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_foreign_bundle_kept
        COMMAND ${CMAKE_COMMAND} -DFILE=${_foreign}/mem.mflow/notes.txt -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_file.cmake)
    set_tests_properties(kpu_run_csp_refuses_a_foreign_bundle_path PROPERTIES FIXTURES_REQUIRED csp_foreign
                         FIXTURES_SETUP csp_foreign_run)
    set_tests_properties(kpu_run_csp_foreign_bundle_kept PROPERTIES FIXTURES_REQUIRED csp_foreign_run)
    # The PE-array dataflow record's bundle and its temporary are the run's the same way, whether or not it asks for
    # one: something there that is not a kpu-aflow bundle is refused before anything is written, and kept
    # (CodeRabbit's local review of #836 PR 1).
    foreach(_b aflow aflow.tmp)
        string(REPLACE "." "_" _bn ${_b})
        set(_fa ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_foreign_${_bn})
        add_test(NAME kpu_run_csp_foreign_${_bn}_setup
            COMMAND ${CMAKE_COMMAND} -DDIR=${_fa} -DBUNDLE=${_b} -P ${CMAKE_CURRENT_SOURCE_DIR}/make_foreign_bundle.cmake)
        set_tests_properties(kpu_run_csp_foreign_${_bn}_setup PROPERTIES FIXTURES_SETUP csp_foreign_${_bn})
        add_test(NAME kpu_run_csp_refuses_a_foreign_${_bn}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${_fa}$<SEMICOLON>--aflow$<SEMICOLON>on
                -DEXPECT_CODE=2
                -DMUST_MATCH=${_b}.holds.something.that.is.not.a.kpu-aflow.bundle
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
        add_test(NAME kpu_run_csp_foreign_${_bn}_kept
            COMMAND ${CMAKE_COMMAND} -DFILE=${_fa}/${_b}/notes.txt -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_file.cmake)
        add_test(NAME kpu_run_csp_foreign_${_bn}_wrote_nothing   # no run.json: refused before anything is written
            COMMAND ${CMAKE_COMMAND} -DFILE=${_fa}/run.json -DABSENT=1 -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_file.cmake)
        set_tests_properties(kpu_run_csp_refuses_a_foreign_${_bn} PROPERTIES FIXTURES_REQUIRED csp_foreign_${_bn}
                             FIXTURES_SETUP csp_foreign_${_bn}_run)
        set_tests_properties(kpu_run_csp_foreign_${_bn}_kept kpu_run_csp_foreign_${_bn}_wrote_nothing PROPERTIES
                             FIXTURES_REQUIRED csp_foreign_${_bn}_run)
        set_tests_properties(kpu_run_csp_foreign_${_bn}_setup kpu_run_csp_refuses_a_foreign_${_bn}
                             kpu_run_csp_foreign_${_bn}_kept kpu_run_csp_foreign_${_bn}_wrote_nothing
                             PROPERTIES LABELS "program;driver;dmm;aflow")
    endforeach()
    # A run whose L-CA does not run writes no machine records, and leaves no earlier run's aflow/ beside its own
    # (CodeRabbit on #842).
    set(_stale ${CMAKE_CURRENT_BINARY_DIR}/runs/csp_stale_aflow)
    add_test(NAME kpu_run_csp_stale_aflow_setup
        COMMAND ${CMAKE_COMMAND} -DDIR=${_stale} -DBUNDLE=aflow -DOWNED=1 -P ${CMAKE_CURRENT_SOURCE_DIR}/make_foreign_bundle.cmake)
    add_test(NAME kpu_run_csp_lca_not_run_removes_aflow
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${_stale}$<SEMICOLON>--aflow$<SEMICOLON>on
            -DEXPECT_CODE=0
            -DMUST_MATCH=L-CA..not.run.*aflow:.not.recorded:.L-CA.did.not.run
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_stale_aflow_gone
        COMMAND ${CMAKE_COMMAND} -DFILE=${_stale}/aflow -DABSENT=1 -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_file.cmake)
    set_tests_properties(kpu_run_csp_stale_aflow_setup PROPERTIES FIXTURES_SETUP csp_stale_aflow)
    set_tests_properties(kpu_run_csp_lca_not_run_removes_aflow PROPERTIES FIXTURES_REQUIRED csp_stale_aflow
                         FIXTURES_SETUP csp_stale_aflow_run)
    set_tests_properties(kpu_run_csp_stale_aflow_gone PROPERTIES FIXTURES_REQUIRED csp_stale_aflow_run)
    set_tests_properties(kpu_run_csp_stale_aflow_setup kpu_run_csp_lca_not_run_removes_aflow kpu_run_csp_stale_aflow_gone
                         PROPERTIES LABELS "program;driver;dmm;aflow")
    add_test(NAME kpu_run_csp_needs_a_mesh_deck
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=kpu_s1.json.is.a..single..deployment.*1x1.mesh.*kpu_dmm_1x1.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_needs_a_deployment
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_nodeck
            -DEXPECT_CODE=2
            -DMUST_MATCH=a.csp.2.program.needs.--deploy.*kpu_dmm_1x1.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emit_trace
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--emit-tileops$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_matmul.tileops$<SEMICOLON>--emit-tileops-kernel$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_matmul_kernel.tileops
            -DEXPECT_CODE=0
            -DMUST_MATCH=wrote.*csp2_matmul.tileops.*inputs.inline.*wrote.*csp2_matmul_kernel.tileops.*structure.only
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # The flags' names before #837 are refused, each naming its replacement.
    add_test(NAME kpu_run_csp_emit_old_flag_names
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_32x32x32_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--emit-l0$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/old_flags.tileops$<SEMICOLON>--emit-l0-kernel$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/old_flags_kernel.tileops$<SEMICOLON>--emit-l0-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/old_flags.result.tileops
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-l0.is.gone.*renamed.in.#837.*use.--emit-tileops
            -DMUST_NOT_MATCH=wrote
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emitted_trace_runs
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_matmul.tileops
            -DEXPECT_CODE=0
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # Each trace output its own file, and none inside the run directory's bundles, checked before anything is written
    # (local review of M3d-2a).
    add_test(NAME kpu_run_csp_emit_outputs_are_distinct
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--emit-tileops$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_same.tileops$<SEMICOLON>--emit-tileops-result$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/csp2_same.tileops
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-tileops.and.--emit-tileops-result.name.the.same.file
            -DMUST_NOT_MATCH=wrote
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emit_outside_the_run_dir_bundles
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_in$<SEMICOLON>--emit-tileops$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_in/tflow/x.tileops
            -DEXPECT_CODE=2
            -DMUST_MATCH=--emit-tileops.*names.a.file.inside.the.run.directory.s.tflow.bundle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    add_test(NAME kpu_run_csp_emit_is_not_the_summary
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--run-dir$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_sum$<SEMICOLON>--emit-tileops$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/runs/csp_emit_sum/summary.txt
            -DEXPECT_CODE=2
            -DMUST_MATCH=summary.txt.and.--emit-tileops.name.the.same.file|--emit-tileops.and.the.run.directory.s.summary.txt.name.the.same.file
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    # A write whose last bytes fail to flush is the write's failure (/dev/full: every write fails, "no space").
    if(EXISTS /dev/full)
        add_test(NAME kpu_run_csp_emit_reports_a_failed_flush
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:run>
                -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp$<SEMICOLON>--deploy$<SEMICOLON>${_s1m}$<SEMICOLON>--emit-tileops-result$<SEMICOLON>/dev/full
                -DEXPECT_CODE=2
                -DMUST_MATCH=cannot.write.*/dev/full
                -DMUST_NOT_MATCH=wrote
                -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake)
    endif()
    set_tests_properties(kpu_run_csp_emit_trace PROPERTIES FIXTURES_SETUP csp2_emitted_trace)
    set_tests_properties(kpu_run_csp_emitted_trace_runs PROPERTIES FIXTURES_REQUIRED csp2_emitted_trace)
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
            add_test(NAME dflow_check_${_p}
                COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_${_p}.dflow)
            list(APPEND _dflow_tests dflow_check_${_p})
        endforeach()
        add_test(NAME dflow_check_matmul_int8
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_matmul_int8.dflow)
        list(APPEND _dflow_tests dflow_check_matmul_int8)
        foreach(_p matmul_relu_retain_32_t16 bias_inherit_32_t16)
            add_test(NAME dflow_check_${_p}
                COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_${_p}.dflow)
            list(APPEND _dflow_tests dflow_check_${_p})
        endforeach()
        add_test(NAME dflow_check_cut
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_cut.dflow)
        add_test(NAME dflow_check_reference
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_reference.dflow)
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
        add_test(NAME dflow_check_l2acc
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_l2acc.dflow)
        add_test(NAME tflow_check_l2acc
            COMMAND ${KPU_PYTHON3} ${_tflow_check} ${KPU_V6}/csp_l2acc.tflow)
        add_test(NAME l2acc_checks_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_l2acc_checks.py
                    ${KPU_V6}/csp_l2acc.dflow ${KPU_V6}/csp_l2acc.tflow)
        foreach(_t l2acc_lt1 l2acc_lca linear_lt1 linear_lca lu_lt1)
            add_test(NAME dflow_check_timed_${_t}
                COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/timed_${_t}.dflow)
        endforeach()
        # dflow_diff.py (#402): two records joined event by event. The RTL sample under the names
        # A, B and C, whose program L-CA runs, against L-CA's record of that program (the done-when:
        # they join, and the diff names the first divergence); and L-T1's against L-CA's.
        add_test(NAME dflow_rtl_sample_abc
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/dflow_rtl_sample.py --names A,B,C
                    -o ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_abc.dflow)
        set_tests_properties(dflow_rtl_sample_abc PROPERTIES FIXTURES_SETUP dflow_rtl_sample_abc)
        add_test(NAME dflow_diff_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_diff.py
                    ${KPU_V6}/timed_linear_lt1.dflow
                    ${KPU_V6}/timed_linear_lca.dflow
                    ${CMAKE_CURRENT_BINARY_DIR}/rtl_sample_abc.dflow
                    ${KPU_V6}/timed_sample_lca.dflow
                    ${KPU_V6}/csp_matmul_48x48x48_t16.dflow)
        set_tests_properties(dflow_diff_selftest PROPERTIES FIXTURES_REQUIRED dflow_rtl_sample_abc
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
        set_tests_properties(occupancy_viewer PROPERTIES FIXTURES_REQUIRED "dflow_rtl_sample;dflow_rtl_sample_addressed;dflow_rtl_sample_abc"
            LABELS "program;csp;domainflow;viewer")
        # And on a mesh program's record (.dflow version 7, the 2x2 matmul's dflow/; the one-format migration's
        # M3d-1): lanes on the run's blocks, each node's slots, holdings from the events' slots.
        add_test(NAME occupancy_viewer_v7
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/occupancy/test_viewer_v7.py
                    ${CMAKE_CURRENT_BINARY_DIR}/runs/dcsp_p1/dflow ${KPU_V6}/timed_l2acc_lca.dflow)
        set_tests_properties(occupancy_viewer_v7 PROPERTIES FIXTURES_REQUIRED dcsp_p1_tflow
            LABELS "program;csp;domainflow;viewer;dmm")
        add_test(NAME dflow_standalone_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_standalone.py
                    ${KPU_V6}/standalone_lb.dflow
                    ${KPU_V6}/standalone_lt1.dflow
                    ${KPU_V6}/timed_linear_lt1.dflow)
        set_tests_properties(dflow_standalone_selftest PROPERTIES LABELS "program;csp;domainflow")
        # The viewers on it (#456): the domain-flow and tile-flow pages in a headless browser (skipped
        # without Playwright), showing the partials and their merges for what they are.
        add_test(NAME l2acc_views
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/test_l2acc_views.py
                    ${KPU_V6}/csp_l2acc.dflow ${KPU_V6}/csp_l2acc.tflow)
        add_test(NAME dflow_check_selftest
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/trace/test_dflow_check.py
                    ${KPU_V6}/csp_linear_64_t16_relu.dflow
                    ${KPU_V6}/csp_staged.dflow)
        add_test(NAME dflow_check_streamed
            COMMAND ${KPU_PYTHON3} ${_dflow_check} ${KPU_V6}/csp_streamed.dflow)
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
        set_tests_properties(dflow_check_v6_selftest PROPERTIES FIXTURES_REQUIRED "dflow_rtl_sample;dflow_rtl_sample_addressed")
        # The viewer (step 3): pack each bundle, refuse a non-bundle, and run the page's data layer
        # in Node on the reference run, a retain chain, LU, a cut bundle and the RTL sample.
        # The playback speeds, slowest one step per second, in a headless browser (skipped without
        # Playwright).
        add_test(NAME domainflow_playback
            COMMAND ${KPU_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/visualization/domainflow/test_playback.py
                    ${KPU_V6}/csp_reference.dflow)
        set_tests_properties(domainflow_playback PROPERTIES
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
        set_tests_properties(domainflow_viewer PROPERTIES FIXTURES_REQUIRED "dflow_rtl_sample;dflow_rtl_sample_addressed")
        set_tests_properties(${_dflow_tests} dflow_check_cut dflow_check_l2acc tflow_check_l2acc l2acc_checks_selftest l2acc_views dflow_check_reference dflow_check_selftest domainflow_viewer dflow_check_streamed dflow_check_staged tflow_check_staged tflow_check_v6_selftest tileflow_viewer_staged dflow_rtl_sample dflow_check_rtl_sample dflow_result_rtl_sample dflow_check_v6_selftest dflow_rtl_sample_addressed dflow_check_rtl_sample_addressed PROPERTIES LABELS "program;domainflow;csp")
    endif()
    # A flat (csp 1.x) program is refused by name, with where its csp 2 form is (the one-format migration's M5-3b,
    # decided 2026-12-06). The flat files were deleted in M6-5; the refusal reads a stub that is only the header.
    add_test(NAME kpu_run_refuses_csp1
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_SOURCE_DIR}/testdata/csp1_header.csp$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=is.a.csp.1.x.program,.and.the.flat.format.retired.*tests/program/csp2/
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    add_test(NAME kpu_run_csp_rejects_algo
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_48x48x48_t16.csp$<SEMICOLON>--algo$<SEMICOLON>matmul
            -DEXPECT_CODE=2
            -DMUST_MATCH=--algo.left.kpu-run.*kpu-csp-gen
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # A tile-op trace file is a trace: L-CA runs CSP programs.
    add_test(NAME kpu_run_tileops_refuses_lca
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.tileops$<SEMICOLON>--level$<SEMICOLON>cycle-accurate
            -DEXPECT_CODE=2
            -DMUST_MATCH=a.tile-op.trace.is.a.trace.*kpu-csp-gen
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    # A tile-op trace is a trace: L-T2 runs CSP programs too (#283).
    add_test(NAME kpu_run_tileops_refuses_lt2
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${_corpus}/matmul_48x48x48_t16.tileops$<SEMICOLON>--level$<SEMICOLON>resource-transactional
            -DEXPECT_CODE=2
            -DMUST_MATCH=a.tile-op.trace.is.a.trace.*L-T2.runs.a.CSP.program
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_tileops_refuses_lt2 PROPERTIES LABELS "program;driver;csp;lt2")
    set_tests_properties(kpu_run_csp_matmul kpu_run_csp_emit_result kpu_run_csp_lu_skips_lca kpu_run_csp_rejects_algo kpu_run_tileops_refuses_lca kpu_run_refuses_csp1 csp_gen_linear_requant kpu_run_csp_linear_requant csp_gen_linear_requant_channels kpu_run_csp_requant_channels_synthesized kpu_run_tileops_refuses_sweep PROPERTIES LABELS "program;driver;csp")

    # ---- the machine as a spec (#282 increment 4) ---------------------------------
    add_test(NAME kpu_run_deploy_from_spec
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/adr_checkerboard16.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=checkerboard.cf16.*run.id.*L-B.ran.the.oracle
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_deploy_from_spec PROPERTIES LABELS "program;driver")

    # The device flags left with --algo (step 5): the machine is a deployment spec, and a tile-op trace
    # program runs at L-B, which models none of it. Refused by name, never ignored.
    add_test(NAME kpu_run_refuses_device_flags
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/canonical_single.json$<SEMICOLON>--topology$<SEMICOLON>news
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
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/adr_checkerboard16.json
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
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--deploy$<SEMICOLON>${_deploy}/two_devices.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=multi-device.execution.is.not.implemented
            -DMUST_NOT_MATCH=OK:.every.level
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_refuses_multi_device PROPERTIES LABELS "program;driver")

    add_test(NAME kpu_run_deploy_missing_file
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--deploy$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/no_such_deploy.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=cannot.read
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_deploy_missing_file PROPERTIES LABELS "program;driver")

    add_test(NAME kpu_run_program_missing_file
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:run>
            -DARGS=--program$<SEMICOLON>${CMAKE_CURRENT_BINARY_DIR}/no_such_program.tileops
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
            -DARGS=--program$<SEMICOLON>${CMAKE_SOURCE_DIR}/tests/program/corpus/matmul_48x48x48_t16.tileops$<SEMICOLON>--step-limit$<SEMICOLON>abc
            -DEXPECT_CODE=2
            -DMUST_MATCH=--step-limit
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit.cmake
    )
    set_tests_properties(kpu_run_rejects_bad_number PROPERTIES
        LABELS "program;driver")
endif()

# The version-6 records (tests/fixtures/v6, decided 2026-12-06): kpu-run's flat path, their only producer in
# kpu-sim, retires in the one-format migration's M3d-2b, and the version-6 readers' tests read these checked-in
# records instead, unpacked into ${KPU_V6} by this directory's own setup, so a ctest run here includes it (CodeRabbit
# on #814; tests/ and tools/debug-server unpack their own copies). Its consumers here are Python tests: with tests
# off, or without Python, none is registered, and a cached KPU_PYTHON3 must not reach them (local review of M3d-2b-1).
if(KPU_BUILD_TESTS AND KPU_PYTHON3)
    add_test(NAME v6_fixtures_extract_kpu_run
        COMMAND ${CMAKE_COMMAND} -DARCHIVE=${CMAKE_SOURCE_DIR}/tests/fixtures/v6/records.tar.gz -DDEST=${KPU_V6}
                -P ${CMAKE_SOURCE_DIR}/tests/fixtures/v6/extract_v6.cmake)
    set_tests_properties(v6_fixtures_extract_kpu_run PROPERTIES FIXTURES_SETUP v6_records_kpu_run
                         LABELS "program;domainflow;tileflow")
    foreach(_t tileflow_bind_t64 tflow_check_csp_t4 tflow_check_csp_linear tflow_check_v4_selftest tileflow_viewer_csp_smoke tileflow_bind_csp_t4 dflow_check_matmul_int8 dflow_check_reference dflow_check_staged tflow_check_staged tflow_check_v6_selftest tileflow_viewer_staged dflow_check_l2acc tflow_check_l2acc l2acc_checks_selftest dflow_diff_selftest occupancy_viewer occupancy_viewer_v7 dflow_standalone_selftest l2acc_views dflow_check_selftest dflow_check_v6_selftest domainflow_playback domainflow_viewer
               dflow_check_matmul_48x48x48_t16 dflow_check_linear_64_t16_relu dflow_check_lu_64_t16
               dflow_check_matmul_relu_retain_32_t16 dflow_check_bias_inherit_32_t16
               tflow_check_csp_matmul_relu_retain_32_t16 tflow_check_csp_bias_inherit_32_t16
               dflow_check_cut dflow_check_streamed dflow_check_timed_l2acc_lt1 dflow_check_timed_l2acc_lca
               dflow_check_timed_linear_lt1 dflow_check_timed_linear_lca dflow_check_timed_lu_lt1)
        if(TEST ${_t})
            set_property(TEST ${_t} APPEND PROPERTY FIXTURES_REQUIRED v6_records_kpu_run)
        else()
            message(FATAL_ERROR "the v6 records' consumer ${_t} is not a test")
        endif()
    endforeach()
endif()

