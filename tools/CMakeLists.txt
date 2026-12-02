# ============================================================================
# tools/CMakeLists.txt
# Development tools and utilities
#
# Tool categories:
#   - compiler/     : Compilation toolchain (kpu-kernel-compiler)
#   - runtime/      : Runtime/loader tools (kpu-loader, kpu-driver)
#   - analysis/     : Analysis and profiling (kpu-profiler, kpu-trace-analyzer)
#   - development/  : Development tools (kpu-assembler, kpu-debugger)
#   - configuration/: Configuration tools (kpu-config)
#   - benchmark/    : Benchmarking tools (kpu-benchmark)
# ============================================================================

# Helper function to create tool executables
function(kpu_add_tool name)
    set(options "")
    set(oneValueArgs FOLDER DESCRIPTION)
    set(multiValueArgs SOURCES LIBS)
    cmake_parse_arguments(TOOL "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    add_executable(${name} ${TOOL_SOURCES})
    add_executable(StillwaterKPU::${name} ALIAS ${name})

    target_link_libraries(${name} PRIVATE
        StillwaterKPU::Simulator
        ${TOOL_LIBS}
    )

    kpu_set_target_options(${name})

    set_target_properties(${name} PROPERTIES
        OUTPUT_NAME kpu-${name}
        FOLDER "Tools/${TOOL_FOLDER}"
    )

    install(TARGETS ${name}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            COMPONENT Tools
    )
endfunction()

# ============================================================================
# Compiler Tools
# ============================================================================
add_subdirectory(compiler)

# ============================================================================
# Runtime Tools
# ============================================================================
add_subdirectory(runtime)

# ============================================================================
# Model Runner Tools
# ============================================================================
add_subdirectory(runner)

# ============================================================================
# Analysis Tools
# ============================================================================
add_subdirectory(analysis)

# Trace tools: tools/trace/ holds the Python record checkers (mflow_check.py, ...), run by the
# tests that write the records; it builds nothing.

# ============================================================================
# Development Tools
# ============================================================================
add_subdirectory(development)

# ============================================================================
# Configuration Tools
# ============================================================================
add_subdirectory(configuration)

# ============================================================================
# Benchmark Tools
# ============================================================================
add_subdirectory(benchmark)

# ============================================================================
# Calibration Tools
# ============================================================================
add_subdirectory(calibration)

# ============================================================================
# DFG Tools - Standalone Data Flow Graph toolchain
# ============================================================================
add_subdirectory(dfg)

# ============================================================================
# Harness Tools - Component test harness CLI
# ============================================================================
add_subdirectory(harness)

# ============================================================================
# Driver — execute a Domain Flow Program and compare the levels (#285)
# ============================================================================
add_subdirectory(kpu-run)

# ============================================================================
# CSP program generator -- writes the programs kpu-run executes
# (docs/plans/kpu-run-csp-programs.md step 1)
# ============================================================================
add_subdirectory(csp-gen)

# CSP program checker -- a program bound to a mesh against its deployment (#607)
add_subdirectory(csp-check)

# CSP coverage report -- every pattern class's program bound to a mesh, measured (#617)
add_subdirectory(csp-coverage)

# ============================================================================
# Floorplan — the physical shape of a deployment (#286 step 1)
# ============================================================================
add_subdirectory(floorplan)
add_subdirectory(kpu-memsim)

# ============================================================================
# The debug server: runs and their viewers, to a browser on loopback
# (docs/plans/cycle-mflow-and-debug-server.md step 7). Python, tested here.
# ============================================================================
add_subdirectory(debug-server)

# ============================================================================
# Legacy C++ tools (deprecated - to be migrated)
# ============================================================================
# add_subdirectory(cpp)

# ============================================================================
# Python tools
# ============================================================================
if(KPU_BUILD_PYTHON_BINDINGS)
    add_subdirectory(python)
endif()
