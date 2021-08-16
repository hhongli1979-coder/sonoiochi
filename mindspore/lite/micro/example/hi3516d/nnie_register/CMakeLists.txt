cmake_minimum_required(VERSION 3.14)
project(nnie_reg_sample)

include_directories(${MS_RUNTIME_PATH}/runtime/)
include_directories(${MS_RUNTIME_PATH}/runtime/include)
include_directories(${MS_RUNTIME_PATH}/runtime/include/third_party)
include_directories(${MS_RUNTIME_PATH}/tools/codegen/include/registry)
link_directories(${MS_RUNTIME_PATH}/tools/codegen/lib)

set(NNIE_SRC 
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_infer.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_kernel_reg.cc
  )

add_library(nnie_reg SHARED ${NNIE_SRC})
target_link_libraries(nnie_reg registry)

