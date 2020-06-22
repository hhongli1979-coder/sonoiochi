#include_directories(${PYTHON_INCLUDE_DIRS})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")

set(COMMON_SRC
        ${SRC_DIR}/tools/lite/common/flag_parser.cc
        ${SRC_DIR}/tools/lite/common/file_utils.cc
        ${SRC_DIR}/tools/lite/common/storage.cc
        )

set(CONVERTER_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/converter.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/converter_flags.cc
)

add_executable(converter ${CONVERTER_SRC} ${COMMON_SRC} )
add_dependencies(converter minnie_fbs onnx_proto)

# add link library
target_link_libraries(converter PRIVATE ${PYTHON_LIB} ${SECUREC_LIBRARY} mindspore mindspore_gvar ${PYTHON_LIBRARIES} onnx_proto mindspore::protobuf)

if (USE_GLOG)
    target_link_libraries(converter PRIVATE mindspore::glog)
else()
    if (CMAKE_SYSTEM_NAME MATCHES "Linux")
        target_link_options(converter PRIVATE -Wl,-init,mindspore_log_init)
    elseif (CMAKE_SYSTEM_NAME MATCHES "Darwin")
        set_target_properties(converter PROPERTIES MACOSX_RPATH ON)
    endif ()
endif()

#add_subdirectory(parser/caffe)
#add_subdirectory(parser/onnx)