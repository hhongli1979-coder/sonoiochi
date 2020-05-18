cmake_minimum_required(VERSION 3.14)
project(minnie)
set(CMAKE_CXX_STANDARD 11)

if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fvisibility=default")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fvisibility=default")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fvisibility=hidden")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fvisibility=hidden")
endif()

option(CMAKE_BUILD_TYPE "build type" Release)

set(MINNIE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(MINNIE_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build)
set(3RD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${3RD_DIR})
include_directories(${3RD_DIR}/flatbuffers/include/)
include_directories(${3RD_DIR}/protobuf/build/include/)
include_directories(${3RD_DIR}/googletest/googletest/include/)
include_directories(${3RD_DIR}/googletest/googlemock/include/)

if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DDebug -g")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -DDebug -g")
else()
    ##enable for binscope for release
    set(CMAKE_C_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong ${CMAKE_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong ${CMAKE_CXX_FLAGS}")
    string(REPLACE " -g " " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

if(EXISTS "${MINNIE_DIR}/../build/securec/src/libsecurec.a")
    link_directories(${MINNIE_DIR}/../build/securec/src)
else()
    include(${MINNIE_DIR}/../cmake/dependency_securec.cmake)
    link_directories(${MINNIE_BUILD_DIR}/securec/src)
endif()

# include libgtest.so x86
if(EXISTS "${MINNIE_DIR}/../build/googletest/googlemock/gtest/libgtest.so")
    link_directories(${MINNIE_DIR}/../build/googletest/googlemock/gtest)
else()
    include(${MINNIE_DIR}/../cmake/dependency_gtest.cmake)
    link_directories(${MINNIE_BUILD_DIR}/googletest/googlemock/gtest)
endif()

add_definitions(-Wno-unused-variable)

message("--------------------------- Build flatbuffer files ---------------------------")
set(FLATC ${3RD_DIR}/flatbuffers/build/flatc)
file(GLOB FBS_FILES ${MINNIE_DIR}/schema/*.fbs)
foreach(FBS_FILE ${FBS_FILES})
    execute_process(
            COMMAND ${FLATC} -c -b ${FBS_FILE}
            COMMAND mkdir -p ${MINNIE_DIR}/schema/inner
            COMMAND ${FLATC} -c -b --reflect-types --gen-mutable --reflect-names --gen-object-api -o ${MINNIE_DIR}/schema/inner ${FBS_FILE}
            WORKING_DIRECTORY ${MINNIE_DIR}/schema
    )
endforeach()

message("--------------------------- Build ANFGraph ---------------------------")
set(ANF_GRAPH_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../mindspore/ccsrc/ir/)
set(ANF_GRAPH_SRC ${ANF_GRAPH_DIR}/func_graph.cc)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/benchmark)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/converter)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src)
