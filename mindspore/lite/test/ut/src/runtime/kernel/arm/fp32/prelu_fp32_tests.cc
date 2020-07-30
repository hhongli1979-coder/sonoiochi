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

#include <memory>
#include "common/common_test.h"
#include "schema/ops_generated.h"

#include "mindspore/lite/src/runtime/kernel/arm/opclib/prelu.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "mindspore/lite/src/ir/tensor.h"

namespace mindspore {

class TestPreluFp32 : public mindspore::Common {
 public:
  TestPreluFp32() = default;
};

TEST_F(TestPreluFp32, PreluTest1) {
  PReluParameter PreluParameter;
  std::vector<float> input1 = {-1.0, 3.0, 4.0};

  float output[3];
  std::vector<int> output_shape = {3};
  std::vector<int> shape1 = {3};

  lite::tensor::Tensor *input_tensor0 = new lite::tensor::Tensor;
  TypeId tid_float32 = kNumberTypeFloat32;
  input_tensor0->SetData(input1.data());
  input_tensor0->set_shape(shape1);
  input_tensor0->set_data_type(tid_float32);

  std::vector<lite::tensor::Tensor *> inputs_tensor(1);
  inputs_tensor[0] = input_tensor0;

  std::vector<lite::tensor::Tensor *> outputs_tensor(1);
  lite::tensor::Tensor *output0_tensor = new lite::tensor::Tensor;
  output0_tensor->SetData(output);
  output0_tensor->set_shape(output_shape);
  outputs_tensor[0] = output0_tensor;

  float temp_alpha[2] = {0.25, 0.25};
  PreluParameter.negtive_slope_[0] = temp_alpha[0];
  lite::Context *ctx = new lite::Context;
  ctx->threadNum = 2;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Prelu};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&PreluParameter, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor->shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  std::vector<float> except_out1 = {-0.25, 3.0, 4.0};
  CompareOutputData(output, except_out1.data(), except_out1.size(), 0.000001);

  input_tensor0->SetData(nullptr);
  output0_tensor->SetData(nullptr);
  delete input_tensor0;
  delete output0_tensor;
  delete ctx;
}
}  // namespace mindspore
