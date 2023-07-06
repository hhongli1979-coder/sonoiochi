set(CXX_API_EXPRESSION_MID_SRC "")

file(GLOB CXX_API_EXPRESSION_MID_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cc
        )

add_library(cxx_api_expression_mid OBJECT ${CXX_API_EXPRESSION_MID_SRC})
add_dependencies(cxx_api_expression_mid fbs_src fbs_inner_src)
