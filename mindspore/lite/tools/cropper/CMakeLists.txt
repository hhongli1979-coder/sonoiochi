# add shared link library
set(COMMON_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/flag_parser.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/file_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/log.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/errorcode.cc
        )

if(MSLITE_ENABLE_RUNTIME_GLOG)
        set(COMMON_SRC ${COMMON_SRC}
            ${TOP_DIR}/mindspore/core/utils/log_adapter.cc
            ${TOP_DIR}/mindspore/core/gvar/logging_level.cc
            ${TOP_DIR}/mindspore/core/gvar/log_adapter_common.cc)
        list(REMOVE_ITEM COMMON_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/log.cc)
endif()

add_executable(cropper
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/cropper.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/cropper_flags.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/cropper_utils.cc
        ${COMMON_SRC})

if(MSLITE_ENABLE_RUNTIME_GLOG)
        target_link_libraries(cropper mindspore::glog)
endif()

add_dependencies(cropper fbs_src)

target_link_libraries(cropper)

add_custom_command(TARGET cropper POST_BUILD COMMAND
        bash build_cropper_config.sh WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
