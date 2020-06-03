cmake_minimum_required(VERSION 3.12)
project(dataset-test)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fvisibility=default")
option(ENABLE_ASAN "Enable Google Sanitizer to find memory bugs" OFF)

if (DEBUG_MODE)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
option(ENABLE_ASAN "Enable Google Sanitizer to find memory bugs" ON)
endif()

set(CMAKE_CXX_STANDARD 17)
if (ENABLE_ANDROID)
add_compile_definitions(ENABLE_ANDROID)
endif()

if (ENABLE_X86)
  add_compile_definitions(ENABLE_X86)
endif()

#include 3rd
include_directories(${3RD_DIR}/securec/include)
include_directories(${3RD_DIR}/flatbuffers/include)
include_directories(${3RD_DIR}/googletest/googletest/include)
include_directories(${3RD_DIR}/googletest/googlemock/include)
include_directories(${3RD_DIR}/securec/include)
include_directories(${PREDICT_DIR}/../mindspore)
include_directories(${PREDICT_DIR})
include_directories(.)
include_directories(./common)
include_directories(${PREDICT_DIR}/../mindspore/ccsrc)

link_directories(${PREDICT_DIR}/output/lib)
link_directories(${PREDICT_DIR}/build/dataset)

SET(DE_UT_SRCS
  common/cvop_common.cc
  common/common.cc
  common/common_test.cc
  data_helper_test.cc
  test_main.cc
  task_manager_test.cc
  mnist_op_test.cc
  batch_op_test.cc
  random_data_op_test.cc
  decode_op_test.cc
  normalize_op_test.cc
  center_crop_op_test.cc
  random_crop_op_test.cc
  image_folder_op_test.cc
  pipeline_test.cc
  album_op_test.cc
)

if (NOT ENABLE_X86)
  SET(DE_UT_SRCS
    ${DE_UT_SRCS}
    path_test.cc
  )
endif()

add_executable(dataset-test ${DE_UT_SRCS})

add_dependencies(dataset-test dataset_lite)
add_dependencies(dataset-test securec)
add_dependencies(dataset-test gtest)

target_link_libraries(dataset-test dataset_lite mindspore_gvar gtest libsecurec.a)

set(TEST_DIR ${PREDICT_BUILD_DIR}/dataset-test)

add_custom_command(TARGET dataset-test POST_BUILD
        COMMAND mkdir -pv ${TEST_DIR}/sdcard/data/
        COMMAND cp -r ${PREDICT_DIR}/../tests/ut/data/dataset/* ${TEST_DIR}/sdcard/data/
        COMMAND cp ${PREDICT_DIR}/dataset-test/run_tests.sh ${TEST_DIR})
