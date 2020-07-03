cmake_minimum_required(VERSION 3.12)
project(dataset-test)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fvisibility=default")
option(ENABLE_ASAN "Enable Google Sanitizer to find memory bugs" OFF)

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
include_directories(${MD_LITE_DIR}/../mindspore)
include_directories(.)
include_directories(./common)
include_directories(${MD_LITE_DIR}/../mindspore/ccsrc)
include_directories(${MD_LITE_DIR}/..)

link_directories(${MD_LITE_DIR}/output/lib)
link_directories(${MD_LITE_DIR}/build/dataset)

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
  cut_out_op_test.cc
  random_crop_op_test.cc
  image_folder_op_test.cc
  pipeline_test.cc
  random_vertical_flip_op_test.cc
  random_horizontal_flip_op_test.cc
  random_color_adjust_op_test.cc
  random_crop_and_resize_op_test.cc
  pad_op_test.cc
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

target_link_libraries(dataset-test dataset_lite mindspore_gvar securec)
if (ENABLE_X86)
  target_link_libraries(dataset-test mindspore::gtest)
else(ENABLE_X86)
  target_link_libraries(dataset-test gtest)
endif(ENABLE_X86)

if (ENABLE_X86)
add_custom_command(TARGET dataset-test POST_BUILD
        COMMAND mkdir -pv ${MD_LITE_BUILD_DIR}/dataset-test/sdcard/data/
        COMMAND cp -r ${MD_LITE_DIR}/dataset-test/data ${MD_LITE_BUILD_DIR}/dataset-test/sdcard/
        COMMAND cp ${MD_LITE_DIR}/dataset-test/run_tests_x86.sh ${MD_LITE_BUILD_DIR}/dataset-test/run_tests.sh)
endif()
