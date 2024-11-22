include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/debug/)
include_directories(${CMAKE_BINARY_DIR})
file(STRINGS "${CMAKE_SOURCE_DIR}/version.txt" MSVERSION)
add_definitions(-DMSVERSION=\"${MSVERSION}\")

set(_DEBUG_SRC_LIST)

if(ENABLE_DUMP_IR)
    file(GLOB_RECURSE _RDR_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "rdr/*.cc")
endif()

if("${ENABLE_HIDDEN}" STREQUAL "OFF" AND NOT MSVC)
    string(REPLACE " -Werror " " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE " -fvisibility=hidden" " -fvisibility=default" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

if(ENABLE_DEBUGGER)
    list(APPEND _DEBUG_SRC_LIST
        "${CMAKE_CURRENT_SOURCE_DIR}/debugger/debugger.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/debugger/proto_exporter.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/debugger/tensor_summary.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/debug_services.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/debugger/debugger_utils.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/tensor_stat_dump.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/utils.cc"
        )
else()
    list(APPEND _DEBUG_SRC_LIST
        "${CMAKE_CURRENT_SOURCE_DIR}/debugger/proto_exporter_stub.cc"
        )
endif()

if(NOT ENABLE_SECURITY)
    list(APPEND _DEBUG_SRC_LIST
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/cpu_e2e_dump.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/overflow_dumper.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/dump_json_parser.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/dump_utils.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/data_dumper.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/npy_header.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/utils.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/common/csv_writer.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/summary/summary.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/acl_dump_json_writer.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/dump_control.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/tensordump_control.cc"
        )
    if(NOT CMAKE_SYSTEM_NAME MATCHES "Windows")
        list(APPEND _DEBUG_SRC_LIST
            "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/e2e_dump.cc"
            "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/tensor_statistic.cc"
            )
        file(GLOB_RECURSE _DEVICE_STATISTIC_LIST "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/device_statistic/*.cc")
    endif()
endif()

set_property(SOURCE ${_DEBUG_SRC_LIST} ${_RDR_SRC_LIST} PROPERTY COMPILE_DEFINITIONS
    SUBMODULE_ID=mindspore::SubModuleId::SM_DEBUG)
list(APPEND _DEBUG_SRC_LIST ${_RDR_SRC_LIST})
file(GLOB_RECURSE _TFT_SRC_LIST "${CMAKE_CURRENT_SOURCE_DIR}/tft_adapter/*.cc")
list(APPEND _DEBUG_SRC_LIST ${_TFT_SRC_LIST})
list(LENGTH _DEBUG_SRC_LIST debug_files_size)
list(APPEND _DEBUG_SRC_LIST ${_DEVICE_STATISTIC_LIST})
if(${debug_files_size} GREATER 0)
  add_library(_mindspore_debug_obj OBJECT ${_DEBUG_SRC_LIST})
  if(CMAKE_SYSTEM_NAME MATCHES "Windows")
      target_compile_definitions(_mindspore_debug_obj PRIVATE BACKEND_DLL)
  endif()
  add_dependencies(_mindspore_debug_obj proto_input)
endif()

set(_DUMP_CONTROL_SRC_LIST "${CMAKE_CURRENT_SOURCE_DIR}/data_dump/dump_control_py.cc")
set_property(SOURCE ${_DUMP_CONTROL_SRC_LIST} PROPERTY COMPILE_DEFINITIONS
  SUBMODULE_ID=mindspore::SubModuleId::SM_DEBUG)
add_library(_c_dumpcontrol SHARED ${_DUMP_CONTROL_SRC_LIST})
target_link_libraries(_c_dumpcontrol PRIVATE mindspore::pybind11_module mindspore_backend)
add_dependencies(_c_dumpcontrol mindspore_backend)
set_target_properties(_c_dumpcontrol PROPERTIES PREFIX "${PYTHON_MODULE_PREFIX}" SUFFIX "${PYTHON_MODULE_EXTENSION}")

if(CMAKE_SYSTEM_NAME MATCHES "Linux")
    target_link_options(_c_dumpcontrol PRIVATE -Wl,-init,common_log_init)
    set(ORIGIN_PATH $ORIGIN)
elseif(CMAKE_SYSTEM_NAME MATCHES "Darwin")
    set_target_properties(_c_dumpcontrol PROPERTIES MACOSX_RPATH ON)
    set(ORIGIN_PATH @loader_path)
elseif(CMAKE_SYSTEM_NAME MATCHES "Windows")
    set(ORIGIN_PATH $ORIGIN)
endif()

set_target_properties(_c_dumpcontrol PROPERTIES INSTALL_RPATH
  ${ORIGIN_PATH}:${ORIGIN_PATH}/lib:${ORIGIN_PATH}/lib/plugin)
