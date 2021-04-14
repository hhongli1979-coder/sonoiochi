include_directories(${CMAKE_SOURCE_DIR}/mindspore/)

file(GLOB_RECURSE _CXX_GRAPH_API_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CXX_GRAPH_API_SRC_LIST} PROPERTY COMPILE_DEFINITIONS
        SUBMODULE_ID=mindspore::SubModuleId::SM_CXX_GRAPH_API)
add_library(_mindspore_cxx_graph_api_obj OBJECT ${_CXX_GRAPH_API_SRC_LIST})


string(REPLACE " -Werror " " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
string(REPLACE " -fvisibility=hidden" " -fvisibility=default" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
