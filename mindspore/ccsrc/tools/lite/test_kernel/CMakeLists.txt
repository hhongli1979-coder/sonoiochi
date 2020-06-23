include_directories(${PYTHON_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../kernel/cpu/arm/common/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../kernel/cpu/arm/fp32/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../kernel/cpu/arm/optimized/)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")

# add shared link library

	#message("************************************** ${CMAKE_CURRENT_SOURCE_DIR}/mat_add.S")
add_executable(test_kernel
	#${CMAKE_CURRENT_SOURCE_DIR}/mat_add.S
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${COMMON_SRC})
if(BUILD_SERVER)
    target_link_libraries( inference mindspore_gvar ${PYTHON_LIBRARIES} mindspore::protobuf)
elseif(BUILD_DEVICE)
    target_link_libraries(test_kernel minnieir ${SECUREC_LIBRARY})
else()
    message(FATAL_ERROR "Fatal: Need build cloud or minnie before")
endif()
if (USE_GLOG)
    target_link_libraries(test_kernel mindspore::glog)
endif()
