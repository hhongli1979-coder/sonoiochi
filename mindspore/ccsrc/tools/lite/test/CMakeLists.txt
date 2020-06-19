include_directories(${PYTHON_INCLUDE_DIRS})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")

# add shared link library
set(COMMON_SRC
        ${SRC_DIR}/tools/lite/common/flag_parser.cc
        ${SRC_DIR}/tools/lite/common/file_utils.cc
        ${SRC_DIR}/tools/lite/common/func_utils.cc
        ${SRC_DIR}/tools/lite/common/utils.cc
        )

add_executable(lite-test
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/convolution_fp16_test.cc
        ${COMMON_SRC})
if(BUILD_SERVER)
    target_link_libraries(lite-test inference mindspore_gvar ${PYTHON_LIBRARIES} mindspore::protobuf)
elseif(BUILD_DEVICE)
    target_link_libraries(lite-test minnieir ${SECUREC_LIBRARY})
else()
    message(FATAL_ERROR "Fatal: Need build cloud or minnie before")
endif()
if (USE_GLOG)
    target_link_libraries(lite-test mindspore::glog)
endif()
