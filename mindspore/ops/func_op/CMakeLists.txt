include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/frontend/operator/meta_dsl/)

file(GLOB_RECURSE FUNC_OP_SRC_LIST ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

add_library(mindspore_ops_func_op SHARED ${FUNC_OP_SRC_LIST})

target_link_libraries(mindspore_ops_func_op PRIVATE mindspore_core mindspore_frontend)
