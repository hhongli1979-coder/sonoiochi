include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc)

# This set up makes the source code more portable.
include_directories(${PYTHON_INCLUDE_DIRS})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")

# add shared link library
add_library(inference SHARED ${CMAKE_CURRENT_SOURCE_DIR}/run.cc)

# add link library
#if (${CMAKE_SYSTEM_NAME} MATCHES "Windows")
#    target_link_libraries(inference PRIVATE mindspore::sqlite mindspore mindspore::protobuf)
#else()
    target_link_libraries(inference PRIVATE mindspore::sqlite ${PYTHON_LIB} ${SECUREC_LIBRARY} mindspore mindspore_gvar mindspore::protobuf)
#endif()

if (USE_GLOG)
    target_link_libraries(inference PRIVATE mindspore::glog)
else()
    if (CMAKE_SYSTEM_NAME MATCHES "Linux")
        target_link_options(inference PRIVATE -Wl,-init,mindspore_log_init)
    elseif (CMAKE_SYSTEM_NAME MATCHES "Darwin")
        set_target_properties(inference PROPERTIES MACOSX_RPATH ON)
    endif ()
endif()

add_executable(demo main.cc)
target_link_libraries(demo inference mindspore_gvar ${PYTHON_LIBRARIES})
if (USE_GLOG)
    target_link_libraries(demo mindspore::glog)
endif()
