set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../)
include_directories(${SRC_DIR})

# This set up makes the source code more portable.
include_directories(${PYTHON_INCLUDE_DIRS})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")
set(CMAKE_VERBOSE_MAKEFILE on)

# add shared link library
set(COMMON_SRC
        ${SRC_DIR}/tools/common/flag_parser.cc
        ${SRC_DIR}/tools/common/file_utils.cc
        ${SRC_DIR}/tools/common/func_utils.cc
        ${SRC_DIR}/tools/common/utils.cc
        )
add_library(benchmark SHARED ${CMAKE_CURRENT_SOURCE_DIR}/benchmark.cc ${COMMON_SRC})
add_dependencies(benchmark minnie_fbs)

# add link library
target_link_libraries(benchmark PRIVATE ${PYTHON_LIB} ${SECUREC_LIBRARY} mindspore mindspore_gvar mindspore::protobuf)

if (USE_GLOG)
    target_link_libraries(benchmark PRIVATE mindspore::glog)
else()
    if (CMAKE_SYSTEM_NAME MATCHES "Linux")
        target_link_options(benchmark PRIVATE -Wl,-init,mindspore_log_init)
    elseif (CMAKE_SYSTEM_NAME MATCHES "Darwin")
        set_target_properties(benchmark PROPERTIES MACOSX_RPATH ON)
    endif ()
endif()

set(FOO_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/../../utils/misc.cc)
add_executable(benchmark.out ${CMAKE_CURRENT_SOURCE_DIR}/main.cc ${FOO_SRC})
target_link_libraries(benchmark.out benchmark mindspore_gvar ${PYTHON_LIBRARIES})
if (USE_GLOG)
    target_link_libraries(benchmark.out mindspore::glog)
endif()

##include 3rd
#include_directories(${3RD_DIR}/protobuf/build/include)
#include_directories(${3RD_DIR}/securec/include)
#include_directories(${3RD_DIR}/flatbuffers/include)
#include_directories(${3RD_DIR}/googletest/googletest/include)
#include_directories(${3RD_DIR}/googletest/googlemock/include)
#include_directories(${3RD_DIR}/dlpack/include)
#include_directories(${3RD_DIR}/flatbuffers/include)
#include_directories(${3RD_DIR}/securec)
#include_directories(${3RD_DIR}/securec/include)
#link_directories(${CMAKE_SOURCE_DIR}/output/lib/)
#link_directories(${3RD_DIR}/securec/build/src)
