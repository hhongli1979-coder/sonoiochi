if(ENABLE_D OR ENABLE_ACL)
    file(GLOB_RECURSE _TRANSFORM_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
    list(REMOVE_ITEM _TRANSFORM_SRC_LIST "callbacks_ge.cc")
    set_property(SOURCE ${_TRANSFORM_SRC_LIST} PROPERTY COMPILE_DEFINITIONS
      SUBMODULE_ID=mindspore::SubModuleId::SM_GE_ADPT)
    add_subdirectory(${TOP_DIR}/mindspore/ccsrc/plugin/res_manager/ascend/op_adapter/
        _mindspore_ascend_op_adapter_obj)
    add_subdirectory(${TOP_DIR}/mindspore/ccsrc/plugin/res_manager/ascend/symbol_interface
        _mindspore_ascend_symbol_obj)
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/utils/config_manager.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/common/debug/common.cc")

    # libmindspore_converter.so
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/backend/common/optimizer/graph_optimizer.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/backend/common/optimizer/pattern_engine.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/backend/common/optimizer/visitor.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/utils/convert_utils.cc")

    if(NOT WIN32)
        list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/utils/anfalgo.cc")
        list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/utils/utils.cc")
        list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/utils/parallel_context.cc")
    endif()

    # libmindspore_graph_ir.so
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/kernel/kernel_info.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/utils/comm_manager.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/utils/compile_cache_context.cc")

    # mindir_serializer_mid
    file(STRINGS "${TOP_DIR}/version.txt" VERSION)
    add_definitions(-DVERSION=\"${VERSION}\")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/common/debug/mindir_exporter.cc")

    # libmindspore_converter.so, ops
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ops/kernel/common/format_utils.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ops/kernel/common/kernel_factory.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ops/kernel/common/kernel_tensor.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ops/kernel/common/device_address.cc")
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ops/kernel/common/kernel_build_info.cc")

    # libmindspore_graph_ir.so, remaining symbols
    list(APPEND _TRANSFORM_SRC_LIST "${TOP_DIR}/mindspore/ccsrc/minddata/dataset/core/types.cc")

    add_library(mindspore_graph_ir SHARED ${_TRANSFORM_SRC_LIST} $<TARGET_OBJECTS:_mindspore_ascend_symbol_obj>
        $<TARGET_OBJECTS:_mindspore_ascend_op_adapter_obj>)
    if (TARGET mindspore_ascend_res_manager)
        target_link_libraries(mindspore_graph_ir PRIVATE mindspore_ascend_res_manager)
    endif()

    target_link_libraries(mindspore_graph_ir PRIVATE mindspore_core mindspore_ops mindspore::protobuf)
    find_library(ACL ascendcl ${ASCEND_CANN_RUNTIME_PATH} ${ASCEND_TOOLKIT_RUNTIME_PATH})
    find_library(GE_RUNNER ge_runner ${ASCEND_CANN_RUNTIME_PATH} ${ASCEND_TOOLKIT_RUNTIME_PATH})
    find_library(GRAPH graph ${ASCEND_CANN_RUNTIME_PATH} ${ASCEND_TOOLKIT_RUNTIME_PATH})
    target_link_libraries(mindspore_graph_ir PRIVATE ${GE_RUNNER} ${GRAPH} ${ACL})
    set_target_properties(mindspore_graph_ir PROPERTIES INSTALL_RPATH $ORIGIN:$ORIGIN/../..)
endif()
