cmake_minimum_required(VERSION 3.12)
project(benchmark)

set(CMAKE_CXX_STANDARD 11)

set(MINNIE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../)

#include 3rd
#include_directories(${3RD_DIR}/protobuf/build/include)
#include_directories(${3RD_DIR}/securec/include)
#include_directories(${3RD_DIR}/flatbuffers/include)
#include_directories(${3RD_DIR}/googletest/googletest/include)
#include_directories(${3RD_DIR}/googletest/googlemock/include)
#include_directories(${3RD_DIR}/dlpack/include)
#include_directories(${3RD_DIR}/flatbuffers/include)
#include_directories(${3RD_DIR}/securec)
#include_directories(${3RD_DIR}/securec/include)

#include ms
#include_directories(${MINNIE_DIR})

#link_directories(${CMAKE_SOURCE_DIR}/output/lib/)
#link_directories(${3RD_DIR}/securec/build/src)

set(COMMON_SRC
    ${MINNIE_DIR}/common/flag_parser.cc
    ${MINNIE_DIR}/common/file_utils.cc
    ${MINNIE_DIR}/common/func_utils.cc
    ${MINNIE_DIR}/common/utils.cc
    )

#set(COMMON_SRC_STATIC
#    ${MINNIE_DIR}/common/image_utils.cc
#    ${MINNIE_DIR}/common/flag_parser.cc
#    ${MINNIE_DIR}/common/func_utils.cc
#    )

#add_executable(benchmark main.cc benchmark.cc ${COMMON_SRC})
add_executable(benchmark main.cc ${COMMON_SRC})
target_link_libraries(benchmark mindspore mindspore::protobuf mindspore::pybind11_module mindspore::glog mindspore_gvar ${PYTHON_LIBRARIES})

#add_executable(benchmark_static main.cc benchmark.cc ${COMMON_SRC_STATIC})
#if(ENABLE_MINNIE_ARM64 OR ENABLE_MINNIE_ARM32)
#  if(SUPPORT_MOBILE_NPU)
#    set(NPU_LIBS hiai hiai_ir hiai_ir_build)
#  endif()
#  target_link_libraries(benchmark_static -Wl,--whole-archive msminnie_static -Wl,--no-whole-archive log ${NPU_LIBS} libsecurec.a)
#else()
#  target_link_libraries(benchmark_static -Wl,--whole-archive msminnie_static -Wl,--no-whole-archive pthread libsecurec.a)
#endif()
#add_custom_command(TARGET benchmark POST_BUILD
#    COMMAND mkdir -pv ${DOTEST_DIR}
#    COMMAND cp ${MINNIE_BUILD_DIR}/benchmark/benchmark ${DOTEST_DIR}
#    COMMAND mkdir -pv ${MINNIE_DIR}/output/benchmark
#    COMMAND cp ${MINNIE_BUILD_DIR}/benchmark/benchmark ${MINNIE_DIR}/output/benchmark/)
#
#add_custom_command(TARGET benchmark_static POST_BUILD
#    COMMAND mkdir -pv ${DOTEST_DIR}
#    COMMAND cp ${MINNIE_BUILD_DIR}/benchmark/benchmark_static ${DOTEST_DIR}
#    COMMAND mkdir -pv ${MINNIE_DIR}/output/benchmark
#    COMMAND cp ${MINNIE_BUILD_DIR}/benchmark/benchmark_static ${MINNIE_DIR}/output/benchmark/)
