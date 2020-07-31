file(GLOB  PERF_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")

if (ENABLE_GPU)
    find_package(CUDA REQUIRED)
    message("perf CUDA_PATH: ${CUDA_PATH}")
    message("perf CUDA_INCLUDE_DIRS: ${CUDA_INCLUDE_DIRS}")
    include_directories(${CUDA_INCLUDE_DIRS})
else()
  list(REMOVE_ITEM PERF_SRC_LIST "gpu_utilization.cc")
endif()

add_library(engine-perf OBJECT ${PERF_SRC_LIST})
