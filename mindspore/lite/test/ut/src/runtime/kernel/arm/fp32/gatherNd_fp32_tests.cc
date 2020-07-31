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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/gatherNd.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

using mindspore::lite::Context;

namespace mindspore {

class TestGatherNdFp32 : public mindspore::Common {
 public:
  TestGatherNdFp32() {}
};

TEST_F(TestGatherNdFp32, GatherNdTest) {
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;

  GatherNdParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_GatherNd;
  op_param.batchDims_ = 0;

  std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  std::vector<int> in_shape = {2, 2, 2, 3};
  std::vector<int> indices = {0, 1, 1, 0, 1, 0};
  std::vector<int> indices_shape = {3, 2};

  lite::tensor::Tensor input0_tensor;
  lite::tensor::Tensor input1_tensor;
  inputs_tensor.push_back(&input0_tensor);
  inputs_tensor.push_back(&input1_tensor);
  input0_tensor.SetData(input.data());
  input1_tensor.SetData(indices.data());
  input0_tensor.set_shape(in_shape);
  input1_tensor.set_shape(indices_shape);

  std::vector<float> output(18);
  std::vector<int> output_shape = {3, 2, 3};

  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.set_shape(output_shape);
  output0_tensor.SetData(output.data());

  lite::Context *ctx = new Context();
  ctx->threadNum = 4;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_GatherNd};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  kernel->Run();
  std::vector<float> expect_output = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 13, 14, 15, 16, 17, 18};
  CompareOutputData(output.data(), expect_output.data(), 18, 0.00001);

  input0_tensor.SetData(nullptr);
  input1_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  delete ctx;
}
}  // namespace mindspore