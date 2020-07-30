#include <iostream>
#include "common/common_test.h"
#include "mindspore/core/utils/log_adapter.h"
#include "mindspore/lite/src/common/file_utils.h"
#include "mindspore/lite/src/runtime/opencl/opencl_runtime.h"
#include "mindspore/lite/src/runtime/kernel/opencl/subgraph_opencl_kernel.h"

#ifndef TESTS_UT_OPENCL_KERNLE_TESTS_H
#define TESTS_UT_OPENCL_KERNLE_TESTS_H

namespace mindspore {

class TestOpenCLKernel : public mindspore::Common {
 public:
  TestOpenCLKernel() {}
};

}  // namespace mindspore
#endif  // TESTS_UT_OPENCL_KERNLE_TESTS_H
