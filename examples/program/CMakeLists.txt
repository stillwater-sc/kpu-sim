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
    # An int8 matmul at every level: the mesh machine runs it, every tile it leaves is L-B's.
    add_test(NAME example_program_int8 COMMAND program_run_levels
        --program ${CMAKE_SOURCE_DIR}/tests/program/tilecmd/matmul_int8_8_t4.csp)
    set_tests_properties(example_program_int8 PROPERTIES
        PASS_REGULAR_EXPRESSION "every tile it left is L-B's.*every level that checks values agrees with L-B")
    set_tests_properties(example_program_run_levels example_program_int8 PROPERTIES
        LABELS "program;example" TIMEOUT 120)
endif()
