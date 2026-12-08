cmake_minimum_required(VERSION 3.26)
project(synthesize CXX)
option(CXX "" ON)
enable_language(CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -v")
set(CMAKE_CXX_FLAGS_DEBUG "-g -Wall")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread")

add_compile_options(-Og)

# Set the SCIP Optimization Suite directory
set(SCIP_SUITE_DIR "/usr/local/scipoptsuite-9.2.2/install" CACHE PATH "Path to SCIP Optimization Suite installation")
message(STATUS "Using SCIP Optimization Suite from: ${SCIP_SUITE_DIR}")
# 导出compile_demands.json
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Set the SCIPpp (C++ wrapper) directory
set(SCIP_PP_DIR "/usr/local/install" CACHE PATH "Path to SCIPpp installation")
message(STATUS "Using SCIPpp from: ${SCIP_PP_DIR}")
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR})

# Find the SCIP Optimization Suite package
# We point CMake to the location of the SCIPConfig.cmake file
set(SCIP_DIR ${SCIP_SUITE_DIR}/lib64/cmake/scip)
find_package(SCIP REQUIRED)

# Find the SCIPpp library manually
find_library(SCIP_PP_LIB
    NAMES ScipPP
    PATHS ${SCIP_PP_DIR}/lib64
    REQUIRED
)

file(GLOB_RECURSE SOURCE_FILES
    src/common/*.cpp
    src/Sketch/*.cpp
    src/PerfModel/*.cpp
    src/Solver/*.cpp
)

add_executable(${CMAKE_PROJECT_NAME} main.cpp ${SOURCE_FILES})
target_sources(${CMAKE_PROJECT_NAME} PRIVATE ${SRC_LIST})

include_directories(
    include
    ${SCIP_INCLUDE_DIRS}
    ${SCIP_PP_DIR}/include
)

target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE
    ${SCIP_LIBRARIES}
    ${SCIP_PP_LIB}
)

if(${CMAKE_SOURCE_DIR} STREQUAL ${CMAKE_CURRENT_SOURCE_DIR})
  include(FeatureSummary)
  feature_summary(WHAT ALL)
endif()
