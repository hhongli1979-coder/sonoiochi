include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc)
file(GLOB_RECURSE _PARALLEL_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")

if("${ENABLE_HIDDEN}" STREQUAL "OFF" AND NOT MSVC)
    string(REPLACE " -Werror " " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE " -fvisibility=hidden" " -fvisibility=default" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

if(ENABLE_DUMP_PROTO)
    list(REMOVE_ITEM _PARALLEL_SRC_FILES "parallel/strategy_checkpoint/parallel_strategy_checkpoint.cc")
    list(REMOVE_ITEM _PARALLEL_SRC_FILES "parallel/strategy_checkpoint/strategy_checkpoint_info.cc")
    file(GLOB_RECURSE NODE_STRATEGY_PROTO_PY RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "../../utils/node_strategy.proto")
    ms_protobuf_generate_py(NODE_STRATEGY_PY_SRCS NODE_STRATEGY_PY_HDRS NODE_STRATEGY_PY_PYS ${NODE_STRATEGY_PROTO_PY})
    list(APPEND _PARALLEL_SRC_FILES ${NODE_STRATEGY_PY_SRCS})
    file(GLOB_RECURSE PROFILING_PARALLEL_PROTO_PY RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
            "../../utils/profiling_parallel.proto")
    ms_protobuf_generate_py(PROFILING_PARALLEL_PY_SRCS PROFILING_PARALLEL_PY_HDRS PROFILING_PARALLEL_PY_PYS
            ${PROFILING_PARALLEL_PROTO_PY})
    list(APPEND _PARALLEL_SRC_FILES ${PROFILING_PARALLEL_PY_SRCS})
    add_custom_target(gen_frontend_parallel_proto_src ALL DEPENDS ${NODE_STRATEGY_PY_SRCS}
            ${PROFILING_PARALLEL_PY_SRCS})
endif()

if(CMAKE_SYSTEM_NAME MATCHES "Darwin")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-delete-non-abstract-non-virtual-dtor")
endif()

set_property(SOURCE ${_PARALLEL_SRC_FILES} PROPERTY COMPILE_DEFINITIONS
    SUBMODULE_ID=mindspore::SubModuleId::SM_PARALLEL)
add_library(_mindspore_frontend_parallel_obj OBJECT ${_PARALLEL_SRC_FILES})
add_dependencies(_mindspore_frontend_parallel_obj gen_frontend_parallel_proto_src)
