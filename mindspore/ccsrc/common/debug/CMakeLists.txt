file(GLOB_RECURSE _COMMON_DEBUG_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
file(STRINGS "${TOP_DIR}/version.txt" VERSION)
add_definitions(-DVERSION=\"${VERSION}\")
set_property(SOURCE ${_COMMON_DEBUG_SRC_LIST} PROPERTY COMPILE_DEFINITIONS
            SUBMODULE_ID=mindspore::SubModuleId::SM_DEBUG)
if(ENABLE_DUMP_PROTO)
    file(GLOB_RECURSE ANF_IR_PROTO_PY RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "../../utils/anf_ir.proto")
    ms_protobuf_generate_py(ANF_IR_PY_SRCS ANF_IR_PY_HDRS ANF_IR_PY_PYS ${ANF_IR_PROTO_PY})
    list(APPEND _COMMON_DEBUG_SRC_LIST ${ANF_IR_PY_SRCS})
endif()

file(GLOB_RECURSE CORE_PROTO_IN ${CMAKE_SOURCE_DIR}/mindspore/core/proto/*.proto)
ms_protobuf_generate(CORE_PROTO_SRC CORE_PROTO_HDR ${CORE_PROTO_IN})
list(APPEND _COMMON_DEBUG_SRC_LIST ${CORE_PROTO_SRC})
add_custom_target(gen_common_debug_proto_src ALL DEPENDS ${ANF_IR_PY_SRCS} ${CORE_PROTO_SRC})

add_library(_mindspore_common_debug_obj OBJECT ${_COMMON_DEBUG_SRC_LIST})
add_dependencies(_mindspore_common_debug_obj gen_common_debug_proto_src)