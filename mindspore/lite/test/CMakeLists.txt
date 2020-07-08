include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/dependency_gtest.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/sources.cmake)
# test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
set(LITE_DIR ${TEST_DIR}../../../../mindspore/lite/)
include_directories(${TEST_DIR})
set(TEST_SRC
        ${MINNIE_SRC}
        ${TEST_DIR}/common/common_test.cc
        ${TEST_DIR}/common/test_lite_main.cc
        ${TEST_DIR}/device/cpu/arm/graph_test.cc
        ${TEST_DIR}/kernel/cpu/arm/common/pack_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/fullconnection_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/bias_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/reduce_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/pooling_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/data_trans_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/softmax_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/activation_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_depthwise_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/fused_batchnorm_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/reduce_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/mat_add_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/range_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/strassen_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/uint8/convolution_uint8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/arg_min_max_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/arithmetic_self_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/concat_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/ceil_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/uint8/convolution_uint8_tests.cc
        ${TEST_DIR}../../../../mindspore/ccsrc/tools/lite/common/utils.cc
        ${LITE_DIR}/tools/common/file_utils.cc
        ${LITE_DIR}/src/load_anf/load_anf.cc
        ${TEST_DIR}/device/cpu/arm/train_test.cc
)

if (ENABLE_FP16)
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_tests.cc)
endif ()


add_executable(lite-test ${TEST_SRC})
#add_dependencies(minnieir minnie_fbs)
target_link_libraries(lite-test ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
