include_directories(${CMAKE_BINARY_DIR}/)
include_directories(${PYTHON_INCLUDE_DIRS})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")

# add shared link library
add_library(inference SHARED
        ${SRC_DIR}/session/inference_common.cc
        ${SRC_DIR}/session/inference.cc
        ${SRC_DIR}/ir/ms_tensor.cc
        ${LOAD_ONNX_SRC})
add_dependencies(inference onnx_proto)

# add link library
target_link_libraries(inference PRIVATE ${PYTHON_LIB} ${SECUREC_LIBRARY} -Wl,--whole-archive mindspore -Wl,--no-whole-archive
                     mindspore_gvar mindspore::dnnl mindspore::protobuf onnx_proto)

if (USE_GLOG)
    target_link_libraries(inference PRIVATE mindspore::glog)
else()
    if (CMAKE_SYSTEM_NAME MATCHES "Linux")
        target_link_options(inference PRIVATE -Wl,-init,mindspore_log_init)
    elseif (CMAKE_SYSTEM_NAME MATCHES "Darwin")
        set_target_properties(inference PROPERTIES MACOSX_RPATH ON)
    endif ()
endif()