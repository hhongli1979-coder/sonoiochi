include(${CMAKE_CURRENT_SOURCE_DIR}/../../../../../cmake/dependency_gtest.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../make/cmake/sources.cmake)
# test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
include_directories(${TEST_DIR})
set(TEST_SRC
        ${MINNIE_SRC}
        ${TEST_DIR}/common/common_test.cc
        ${TEST_DIR}/common/test_lite_main.cc
        ${TEST_DIR}/device/cpu/arm/graph_test.cc
        ${TEST_DIR}/kernel/cpu/arm/common/pack_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/uint8/convolution_uint8_tests.cc
        ${TEST_DIR}../../../../mindspore/ccsrc/tools/lite/lite_common/utils.cc
        ${TEST_DIR}../../../../mindspore/ccsrc/tools/lite/lite_common/file_utils.cc
)
if (PLATFORM_ARM64 OR PLATFORM_ARM32)
    if (ENABLE_FP16)
        set(TEST_SRC
                ${TEST_SRC}
                ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_tests.cc
                )
    endif ()
endif()

add_executable(lite-test ${TEST_SRC})
#add_dependencies(minnieir minnie_fbs)
target_link_libraries(lite-test ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
