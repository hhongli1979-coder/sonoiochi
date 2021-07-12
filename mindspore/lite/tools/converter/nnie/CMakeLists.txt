cmake_minimum_required(VERSION 3.14)
project(NNIE_CONVERTER)

file(GLOB NNIE_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/proto/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/common/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/deparser/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/infer/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/checker/*.cc
        )

include_directories(${CMAKE_CURRENT_SOURCE_DIR})  # data process
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/opencv-4.2.0/include/opencv4)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/libnnie_mapper/include)  #  mindir to wk

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter)  # nnie pass
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/include/third_party)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/include/registry)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/include/schema)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/include/core)  # mindspore core
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/include/third_party/eigen3)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/include/third_party/securec)

add_definitions(-DUSE_GLOG)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")
string(REPLACE "-g" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
string(REPLACE "-g" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -DDebug -g")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DDebug -g")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fvisibility=default")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fvisibility=default")
else()
    set(CMAKE_C_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong -Wno-attributes \
    -Wno-deprecated-declarations -Wno-missing-braces ${CMAKE_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong -Wno-attributes \
    -Wno-deprecated-declarations -Wno-missing-braces -Wno-overloaded-virtual ${CMAKE_CXX_FLAGS}")
    if(NOT WIN32)
        set(CMAKE_SHARED_LINKER_FLAGS "-Wl,-z,relro,-z,now -Wl,-z,noexecstack ${CMAKE_SHARED_LINKER_FLAGS}")
        set(CMAKE_EXE_LINKER_FLAGS "-Wl,-z,relro,-z,now -Wl,-z,noexecstack ${CMAKE_EXE_LINKER_FLAGS}")
    endif()
endif()

link_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ms_lite/tools/converter/lib)
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party)

if(NOT WIN32)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/data_process)
endif()

set_property(SOURCE ${NNIE_SRC} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)

add_library(mslite_nnie_converter SHARED ${NNIE_SRC})

target_link_libraries(mslite_nnie_converter
        mslite_converter_plugin
        -Wl,--whole-archive mindspore_core -Wl,--no-whole-archive
        mindspore_gvar
        crypto
        securec
        glog
        protobuf)

if(NOT WIN32)
    add_dependencies(mslite_nnie_converter mslite_nnie_data_process)
    target_link_libraries(mslite_nnie_converter dl)
endif()

if((NOT WIN32) AND ${CMAKE_BUILD_TYPE} STREQUAL "Release")
    add_custom_command(TARGET mslite_nnie_converter POST_BUILD COMMAND strip
            ${CMAKE_CURRENT_BINARY_DIR}/libmslite_nnie_converter.so)
endif()
