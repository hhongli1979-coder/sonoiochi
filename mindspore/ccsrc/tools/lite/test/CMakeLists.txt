include(${CMAKE_CURRENT_SOURCE_DIR}/../../../../../cmake/dependency_gtest.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../make/cmake/sources.cmake)
# test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
include_directories(${TEST_DIR})
set(TEST_SRC
        ${MINNIE_SRC}
        ${TEST_DIR}/common/common_test.cc
        ${TEST_DIR}/common/test_lite_main.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_3x3_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_winograd_test.cc
        ${TEST_DIR}/kernel/cpu/arm/uint8/convolution_uint8_test.cc
        ${TEST_DIR}/kernel/cpu/arm/uint8/convolution_uint8_3x3_test.cc
)
if (PLATFORM_ARM64 OR PLATFORM_ARM32)
    if (ENABLE_FP16)
        set(TEST_SRC
                ${TEST_SRC}
                ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_test.cc
                ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_3x3_test.cc
                )
    endif ()
endif()

add_executable(lite-test ${TEST_SRC})
#add_dependencies(minnieir minnie_fbs)
target_link_libraries(lite-test ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
