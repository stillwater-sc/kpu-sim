# cmake/Dependencies.cmake
# External dependency management

include(FetchContent)

# Set common FetchContent properties
set(FETCHCONTENT_QUIET OFF)
set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

# Function to add external dependency
function(kpu_add_dependency name)
    set(options REQUIRED OPTIONAL)
    set(oneValueArgs GIT_REPOSITORY GIT_TAG CMAKE_ARGS)
    set(multiValueArgs TARGETS)
    cmake_parse_arguments(DEP "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    
    if(NOT TARGET ${name})
        message(STATUS "Adding dependency: ${name}")
        
        FetchContent_Declare(${name}
            GIT_REPOSITORY ${DEP_GIT_REPOSITORY}
            GIT_TAG ${DEP_GIT_TAG}
            ${DEP_CMAKE_ARGS}
        )
        
        FetchContent_MakeAvailable(${name})
        
        # Set folder for IDE organization
        if(DEP_TARGETS)
            foreach(target ${DEP_TARGETS})
                if(TARGET ${target})
                    set_target_properties(${target} PROPERTIES
                        FOLDER "Third Party/${name}"
                    )
                endif()
            endforeach()
        endif()
    endif()
endfunction()

# Define common dependencies
if(KPU_BUILD_TESTS)
    kpu_add_dependency(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.4.0
        TARGETS Catch2 Catch2WithMain
    )
endif()

kpu_add_dependency(spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG v1.15.3
    TARGETS spdlog spdlog_header_only
)
# Note: v1.15.3 bundles fmt v11, which no longer references
# stdext::checked_array_iterator. Earlier versions (1.12 bundled fmt v9)
# required _SILENCE_STDEXT_ARR_ITERS_DEPRECATION_WARNING on MSVC, and
# eventually broke entirely on MSVC 14.51+ where the symbol was removed.

# FlatBuffers, for the KPU loadable container (#305).
#
# Every option this project does not want is forced OFF *before* FetchContent runs, which is
# the lesson cmake/DomainFlowIntegration.cmake already wrote down: an optional tool in a
# dependency drags in heavy packages and broke the Windows configure until it was disabled up
# front. flatc IS wanted -- the schema is the source of truth and the generated header is built
# from it rather than checked in -- but its tests, samples, benchmarks and install rules are not.
set(FLATBUFFERS_BUILD_FLATC       ON  CACHE BOOL "" FORCE)   # the schema compiler, wanted
set(FLATBUFFERS_BUILD_FLATLIB     ON  CACHE BOOL "" FORCE)
set(FLATBUFFERS_BUILD_TESTS       OFF CACHE BOOL "" FORCE)
set(FLATBUFFERS_BUILD_FLATHASH    OFF CACHE BOOL "" FORCE)
set(FLATBUFFERS_BUILD_BENCHMARKS  OFF CACHE BOOL "" FORCE)
set(FLATBUFFERS_INSTALL           OFF CACHE BOOL "" FORCE)
set(FLATBUFFERS_BUILD_CPP17       ON  CACHE BOOL "" FORCE)

kpu_add_dependency(flatbuffers
    GIT_REPOSITORY https://github.com/google/flatbuffers.git
    GIT_TAG v24.3.25
    TARGETS flatbuffers flatc
)

kpu_add_dependency(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3  # Latest stable version
    TARGETS nlohmann_json
)

# fmt 11.2.0 matches the copy spdlog v1.15.3 bundles. fmt 10.x fails to compile under
# Apple Clang 21 (FMT_STRING is "not a constant expression" in its consteval checks).
kpu_add_dependency(fmt
    GIT_REPOSITORY https://github.com/fmtlib/fmt.git
    GIT_TAG 11.2.0
    TARGETS fmt fmt-header-only
)

if(KPU_BUILD_PYTHON_BINDINGS)
    # Suppress pybind11's FindPython policy warnings by temporarily setting policy
    if(POLICY CMP0148)
        cmake_policy(PUSH)
        cmake_policy(SET CMP0148 OLD)  # Allow pybind11 to use old FindPython modules
    endif()

    kpu_add_dependency(pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.13.6  # Latest stable with improved CMake support
        TARGETS pybind11 pybind11_headers
    )

    # Restore policy
    if(POLICY CMP0148)
        cmake_policy(POP)
    endif()
endif()

# Universal library for arbitrary precision number types
# Provides: bfloat16, half, cfloat (for FP8/FP4 variants), integer, and the OCP Microscaling block
# formats (mxfloat: mxint8, mxfp8; v3.95+), which the Combiner converts results into (#427)
# This is a header-only library - we only need the include directory
# SOURCE_SUBDIR points to non-existent dir to skip CMakeLists.txt processing

# The version kpu-sim pins: one place, so the log below names what was asked for.
set(KPU_UNIVERSAL_TAG v5.17.0)
FetchContent_Declare(universal
    GIT_REPOSITORY https://github.com/stillwater-sc/universal.git
    GIT_TAG ${KPU_UNIVERSAL_TAG}
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR _skip_cmake  # Non-existent subdir prevents CMakeLists.txt processing
)

FetchContent_MakeAvailable(universal)

# Set include path for targets that need Universal types
# Universal v3.91+ moved headers under include/sw/, so use that as the include root
# This allows old-style includes like <universal/number/cfloat/cfloat.hpp> to work
set(UNIVERSAL_INCLUDE_DIR ${universal_SOURCE_DIR}/include/sw CACHE PATH "Universal library include directory")
# The version actually used: the checkout's own tag (git describe), which differs from the pin when
# FETCHCONTENT_SOURCE_DIR_UNIVERSAL points at a local clone; the pin when the source has no git
# history (a source archive). Printed here and in the configuration summary.
set(KPU_UNIVERSAL_VERSION "${KPU_UNIVERSAL_TAG}")
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${universal_SOURCE_DIR}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" describe --tags --always --dirty
                    WORKING_DIRECTORY "${universal_SOURCE_DIR}"
                    OUTPUT_VARIABLE _kpu_universal_describe OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET RESULT_VARIABLE _kpu_universal_rc)
    if(_kpu_universal_rc EQUAL 0 AND _kpu_universal_describe)
        set(KPU_UNIVERSAL_VERSION "${_kpu_universal_describe}")
    endif()
endif()
if(KPU_UNIVERSAL_VERSION STREQUAL KPU_UNIVERSAL_TAG)
    message(STATUS "Universal library: ${KPU_UNIVERSAL_VERSION} (${UNIVERSAL_INCLUDE_DIR})")
else()
    message(STATUS "Universal library: ${KPU_UNIVERSAL_VERSION}, pinned ${KPU_UNIVERSAL_TAG} (${UNIVERSAL_INCLUDE_DIR})")
endif()

