cmake_minimum_required(VERSION 3.25.2)
project(fideslib_py LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

# FIDESlib (a.k.a. OurFIDESlib): cloned and built entirely inside this build tree, pinned to an
# exact commit. No system install, no external fideslib_DIR, no path outside this repo -- override
# FIDESLIB_REPOSITORY/FIDESLIB_GIT_TAG to point at a fork or a different pinned commit.
#
# These defaults are deliberately NOT CACHE variables: a cached entry takes precedence over the
# set() below, so bumping the pin here would silently do nothing on an existing build tree (the
# fetched copy stays on the old commit and the wrapper then fails to compile against it). Passing
# -DFIDESLIB_GIT_TAG=... still works and does create a cache entry -- which then shadows this line
# until you clear it with `cmake -B build -U FIDESLIB_GIT_TAG`.
if (NOT DEFINED FIDESLIB_REPOSITORY)
    set(FIDESLIB_REPOSITORY "git@github.com:AI-Tech-Research-Lab/FIDESlib.git")
endif ()
if (NOT DEFINED FIDESLIB_GIT_TAG)
    # FIDESlib 2.2.0 / patched OpenFHE 1.6.1, with FE functional bootstrapping, VRAM caches and the
    # OpenFHE EvalSum family; standard and FE functional bootstrapping can share a slot count;
    # CKKS plaintext encoding finishes on the GPU by default (SetGPUPlaintextEncoding); NVTX memory
    # timelines are opt-in (FIDESLIB_NVTX_LIFETIMES); device ciphertext copies are ordered on the GPU
    # instead of blocking the host. FIDESLIB_DISABLE_SLAB_POOL selects CUDA's allocator directly,
    # and fatal CUDA checks exit with a nonzero status.
    # Includes the shared VRAM budget, diagnostics, configurable slab sizes and a planner
    # that defaults to Prefetch when enabled and records traces without a fixed event cap.
    set(FIDESLIB_GIT_TAG "c7831205d0db1483b8618bd9ee9f0f64b4054cb0")
endif ()

# Library only: skip FIDESlib's own test/benchmark suites (and their gtest/benchmark fetches).
set(FIDESLIB_COMPILE_TESTS OFF CACHE BOOL "" FORCE)
set(FIDESLIB_COMPILE_BENCHMARKS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    fideslib
    GIT_REPOSITORY ${FIDESLIB_REPOSITORY}
    GIT_TAG        ${FIDESLIB_GIT_TAG}
    # FIDESlib installs its patched OpenFHE through deps/build.sh when needed.
    GIT_SUBMODULES ""
)
FetchContent_MakeAvailable(fideslib)

find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

# pybind11 (self-contained fetch, no system install needed)
set(PYBIND11_FINDPYTHON ON)  # use modern FindPython, honors -DPython_EXECUTABLE
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6
)
FetchContent_MakeAvailable(pybind11)

pybind11_add_module(_core src/bindings.cpp)

# Keep overrides pointing to older FIDESlib checkouts buildable without the planner.
if (EXISTS "${fideslib_SOURCE_DIR}/api/MemoryPlanner.hpp")
    target_sources(_core PRIVATE src/memory_planner.cpp)
    target_compile_definitions(_core PRIVATE PYFIDESLIB_MEMORY_PLANNER)
    message(STATUS "Memory planner enabled from ${fideslib_SOURCE_DIR}")
else ()
    message(STATUS "Memory planner unavailable in ${fideslib_SOURCE_DIR}")
endif ()

# Internal GPU helpers need src/; public API and OpenFHE includes come from fideslib.
target_include_directories(_core PRIVATE "${fideslib_SOURCE_DIR}/src")
target_compile_definitions(_core PRIVATE MULTI_GPU NCCL RCCL)

target_link_libraries(_core PRIVATE fideslib OpenMP::OpenMP_CXX CUDA::cudart)

set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/fideslib_py"
    BUILD_RPATH "/usr/local/cuda/lib64"
    INSTALL_RPATH "/usr/local/cuda/lib64"
)

# Built explicitly by benchmark/run.py alongside the matching Python module.
add_executable(fides_benchmark EXCLUDE_FROM_ALL benchmark/native.cpp)
target_compile_definitions(fides_benchmark PRIVATE MULTI_GPU NCCL RCCL)
target_link_libraries(fides_benchmark PRIVATE fideslib OpenMP::OpenMP_CXX CUDA::cudart)
