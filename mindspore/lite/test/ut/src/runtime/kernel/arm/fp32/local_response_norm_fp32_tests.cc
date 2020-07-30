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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/local_response_norm.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

using mindspore::lite::Context;

namespace mindspore {

namespace {
void CompareOutput(float *output_data, float *correct_data, int size) {
  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - correct_data[i]);
    ASSERT_LE(abs, 0.000001);
  }
}
}  // namespace

class TestLocalResponseNormFp32 : public mindspore::Common {
 public:
  TestLocalResponseNormFp32() {}
};

TEST_F(TestLocalResponseNormFp32, LocalResponseNormFp32) {
  int N, H, W, C, depth_radius, bias, alpha, beta, length;
  N = 1;
  H = 2;
  W = 2;
  C = 8;
  depth_radius = 2;
  bias = 0;
  alpha = 1;
  beta = 1;

  length = 32;

  float input[32] = {1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2, 1, 4, 3, 2, 1, 8, 7, 6, 5, 1, 2, 3, 4, 5, 6, 7, 8};
  float *output = (float *)malloc(sizeof(float) * length);
  float expect_output[32] = {0.07142857, 0.06666667, 0.05454545, 0.04444445, 0.03703704, 0.03157895, 0.04022989,
                             0.05369128, 0.05369128, 0.04022989, 0.03157895, 0.03703704, 0.04444445, 0.05454545,
                             0.06666667, 0.07142857, 0.13793103, 0.10000001, 0.0212766,  0.00787402, 0.05194805,
                             0.04,       0.03448276, 0.04545454, 0.07142857, 0.06666667, 0.05454545, 0.04444445,
                             0.03703704, 0.03157895, 0.04022989, 0.05369128};

  LocalResponseNorm(input, N * W * H, C, output, depth_radius, bias, alpha, beta);
  CompareOutput(output, expect_output, length);
  free(output);
}

TEST_F(TestLocalResponseNormFp32, LocalResponseNorm_test) {
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;

  LocalResponseNormParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_LocalResponseNormalization;
  op_param.depth_radius_ = 2;
  op_param.bias_ = 0;
  op_param.alpha_ = 1;
  op_param.beta_ = 1;

  std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2, 1,
                              4, 3, 2, 1, 8, 7, 6, 5, 1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int> in_shape = {1, 2, 2, 8};

  lite::tensor::Tensor input0_tensor;
  inputs_tensor.push_back(&input0_tensor);
  input0_tensor.SetData(input.data());
  input0_tensor.set_shape(in_shape);

  std::vector<float> output(32);
  std::vector<int> output_shape = {1, 2, 2, 8};

  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.SetData(output.data());

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_LocalResponseNormalization};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  lite::Context ctx;
  ctx.threadNum = 2;
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, &ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  //todo
  //ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  float expect_output[32] = {0.07142857, 0.06666667, 0.05454545, 0.04444445, 0.03703704, 0.03157895, 0.04022989,
                             0.05369128, 0.05369128, 0.04022989, 0.03157895, 0.03703704, 0.04444445, 0.05454545,
                             0.06666667, 0.07142857, 0.13793103, 0.10000001, 0.0212766,  0.00787402, 0.05194805,
                             0.04,       0.03448276, 0.04545454, 0.07142857, 0.06666667, 0.05454545, 0.04444445,
                             0.03703704, 0.03157895, 0.04022989, 0.05369128};
  CompareOutput(output.data(), expect_output, 32);

  input0_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
}
}  // namespace mindspore
