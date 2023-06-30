set(EXPRESSION_MID_SRC "")

file(GLOB EXPRESSION_MID_OPS
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/*.cc
        )

set(EXPRESSION_MID_SRC
        ${EXPRESSION_MID_OPS}
        ${CMAKE_CURRENT_SOURCE_DIR}/export.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/expr.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/import.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/net.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/node.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/param.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/sequential.cc
        )
add_library(expression_mid OBJECT ${EXPRESSION_MID_SRC})
add_dependencies(expression_mid fbs_src fbs_inner_src)
