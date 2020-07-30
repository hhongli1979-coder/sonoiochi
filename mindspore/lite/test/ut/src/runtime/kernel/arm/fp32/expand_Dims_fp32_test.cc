/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <iostream>
#include <memory>
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "include/context.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/expandDims.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

using mindspore::lite::Context;

namespace mindspore {

class TestExpandDimsFp32 : public mindspore::Common {
 public:
  TestExpandDimsFp32() {}
};

TEST_F(TestExpandDimsFp32, ExpandDimsTest) {
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;

  ExpandDimsParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_ExpandDims;

  std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  std::vector<int> in_shape = {2, 4, 3};

  lite::tensor::Tensor input0_tensor;
  inputs_tensor.push_back(&input0_tensor);
  input0_tensor.SetData(input.data());
  input0_tensor.set_shape(in_shape);

  std::vector<float> output(24);
  std::vector<int> output_shape = {2, 4, 1, 3};

  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.set_shape(output_shape);
  output0_tensor.SetData(output.data());

  lite::Context *ctx = new Context();
  ctx->threadNum = 4;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_ExpandDims};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);

  kernel->Run();
  CompareOutputData(output.data(), input.data(), 24, 0.00001);

  input0_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  delete ctx;
}
}  // namespace mindspore
