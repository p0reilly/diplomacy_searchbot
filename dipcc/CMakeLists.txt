cmake_minimum_required(VERSION 3.10)
project(dipcc VERSION 0.0.1 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

# For pybind11 to work on Linux.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Set default output directory
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/out)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/out)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/out)

# Declare dependencies
find_package(PythonInterp 3 REQUIRED)
find_package(PythonLibs 3 REQUIRED)
find_package(pybind11 REQUIRED)
find_package(glog REQUIRED)
include_directories(${PYTHON_INCLUDE_DIRS})
include_directories(${pybind11_INCLUDE_DIR})

# Compiler flags
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -pg")

# Include torch
# Use python3 on macOS (python may not exist), python on Linux.
if(APPLE)
    set(PYTHON_EXEC python3)
else()
    set(PYTHON_EXEC python)
endif()

# ABI stuff must go before any add_subdirectory.
# _GLIBCXX_USE_CXX11_ABI is a GCC/libstdc++ macro; skip on macOS (uses libc++).
if(NOT APPLE)
    execute_process(
      COMMAND ${PYTHON_EXEC} -c "import torch; import os; print(int(torch._C._GLIBCXX_USE_CXX11_ABI), end='')"
      OUTPUT_VARIABLE TorchAbi
    )
    add_definitions(-D_GLIBCXX_USE_CXX11_ABI=${TorchAbi})
endif()
execute_process(
  COMMAND ${PYTHON_EXEC} -c "import torch; import os; print(os.path.dirname(torch.__file__), end='')"
  OUTPUT_VARIABLE TORCH_PATH
)
list(APPEND CMAKE_PREFIX_PATH ${TORCH_PATH})
# set cuda arch list so that the built binary can be run on both pascal and volta
if(NOT APPLE)
    set(TORCH_CUDA_ARCH_LIST "6.0;7.0")
endif()
find_package(Torch REQUIRED)
if(APPLE)
    set(TORCH_PYTHON_LIBRARIES "${TORCH_PATH}/lib/libtorch_python.dylib")
else()
    set(TORCH_PYTHON_LIBRARIES "${TORCH_PATH}/lib/libtorch_python.so")
endif()

# Compile dipcc
file(GLOB SOURCES "dipcc/cc/*.cc")
add_library(dipcc ${SOURCES})
target_compile_options(dipcc PRIVATE -Wall -Wextra -pedantic -Wno-sign-compare)
target_link_libraries(dipcc glog::glog pthread ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARIES})

# Compile python interface
file(GLOB PY_SOURCES "dipcc/pybind/*.cc")
pybind11_add_module(pydipcc ${PY_SOURCES} ${SOURCES})
target_link_libraries(pydipcc PRIVATE glog::glog pthread ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARIES})
IF (DEFINED ENV{PYDIPCC_OUT_DIR})
    set_target_properties(pydipcc PROPERTIES LIBRARY_OUTPUT_DIRECTORY $ENV{PYDIPCC_OUT_DIR})
ELSE()
    set_target_properties(pydipcc PROPERTIES LIBRARY_OUTPUT_DIRECTORY "dipcc/python/")
ENDIF()

# Profiling executables omitted (not needed for inference)

# Compile tests
IF(NOT DEFINED ENV{SKIP_TESTS})
    enable_testing()
    add_subdirectory(${CMAKE_SOURCE_DIR}/../thirdparty/github/fairinternal/postman/third_party/grpc/third_party/googletest ${CMAKE_CURRENT_BINARY_DIR}/googletest)
    include(GoogleTest)
    file(GLOB TEST_SRC "dipcc/tests/*.cc")
    add_executable(test_dipcc ${TEST_SRC} ${SOURCES})
    target_link_libraries(test_dipcc dipcc gtest gtest_main gmock)
    gtest_add_tests(TARGET test_dipcc AUTO)
ENDIF()
