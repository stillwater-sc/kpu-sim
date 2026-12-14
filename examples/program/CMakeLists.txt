# ============================================================================
# examples/program/CMakeLists.txt
# Program-stack examples (#503): one CSP program at every level, checked against L-B.

add_executable(program_run_levels run_levels.cpp)
target_link_libraries(program_run_levels PRIVATE StillwaterKPU::Simulator)
target_compile_definitions(program_run_levels PRIVATE KPU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
kpu_set_target_options(program_run_levels)
set_target_properties(program_run_levels PROPERTIES FOLDER "Examples/Program")

# KPU_BUILD_TESTS, not BUILD_TESTING (empty in this project). Each fails on a value mismatch.
if(KPU_BUILD_TESTS)
    # A corpus matmul as csp 2: L-B and its trace's replay, L-T1, and L-CA not run (fp32, #794).
    add_test(NAME example_program_run_levels COMMAND program_run_levels)
    set_tests_properties(example_program_run_levels PROPERTIES   # L-T1's values are the only check beside L-B's here
        PASS_REGULAR_EXPRESSION "block-sequential +makespan [0-9]+ cycles. its values, in its timed order, are L-B's.*resource-transactional +makespan [0-9]+ cycles. its values, in its timed order, are L-B's.*every level that checks values agrees with L-B")
    # An int8 matmul at every level: the mesh machine runs it, every tile it leaves is L-B's.
    add_test(NAME example_program_int8 COMMAND program_run_levels
        --program ${CMAKE_SOURCE_DIR}/tests/program/csp2/matmul_int8_8_t4.csp)
    set_tests_properties(example_program_int8 PROPERTIES
        PASS_REGULAR_EXPRESSION "block-sequential +makespan [0-9]+ cycles. its values, in its timed order, are L-B's.*resource-transactional +makespan [0-9]+ cycles. its values, in its timed order, are L-B's.*every tile it left is L-B's.*every level that checks values agrees with L-B")
    # A level that cannot run the program fails its line, and the levels after it still run (CodeRabbit on #817):
    # L-T1 has no cost yet for P3's rowsum call, and the mesh machine runs it.
    if(KPU_BUILD_TOOLS)   # csp-gen is the tools' (configured after the examples)
        add_test(NAME example_program_rowsum_gen
            COMMAND $<TARGET_FILE:csp-gen> --distributed --algo rowsum --size 32 --tile 16
                    --target ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json
                    -o ${CMAKE_CURRENT_BINARY_DIR}/rowsum.csp)
        add_test(NAME example_program_level_fails COMMAND program_run_levels
            --program ${CMAKE_CURRENT_BINARY_DIR}/rowsum.csp --deploy ${CMAKE_SOURCE_DIR}/tests/program/deploy/kpu_dmm_2x2.json)
        set_tests_properties(example_program_rowsum_gen PROPERTIES FIXTURES_SETUP example_rowsum LABELS "program;example")
        set_tests_properties(example_program_level_fails PROPERTIES
            FIXTURES_REQUIRED example_rowsum LABELS "program;example" TIMEOUT 120
            PASS_REGULAR_EXPRESSION "block-sequential +FAILED: L-T1.*cycle-accurate +makespan.*a level FAILED or DISAGREES")
    endif()
    set_tests_properties(example_program_run_levels example_program_int8 PROPERTIES
        LABELS "program;example" TIMEOUT 120)
endif()
