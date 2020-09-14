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
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {

class TestNchw2nhwcFp16 : public mindspore::CommonTest {
 public:
  TestNchw2nhwcFp16() {}
};

TEST_F(TestNchw2nhwcFp16, Nchw2nhwcFp16) {
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;

  OpParameter op_param;
  op_param.type_ = schema::PrimitiveType_Nchw2Nhwc;

  std::vector<float> input;
  std::vector<int> in_shape = {1, 9, 4, 4};
  for (int i = 1; i <= 144; i++) {
    input.push_back(i);
  }

  lite::tensor::Tensor input0_tensor;
  inputs_tensor.push_back(&input0_tensor);
  input0_tensor.SetData(input.data());
  input0_tensor.set_shape(in_shape);
  input0_tensor.set_data_type(kNumberTypeFloat16);

  std::vector<float> output(144);
  std::vector<int> output_shape = {1, 4, 4, 9};

  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.SetData(output.data());
  output0_tensor.set_shape(output_shape);
  output0_tensor.SetFormat(schema::Format_NHWC);

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeFloat16, schema::PrimitiveType_Nchw2Nhwc};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  ASSERT_NE(creator, nullptr);
  lite::Context ctx;
  ctx.thread_num_ = 7;
  kernel::LiteKernel *kernel =
    creator(inputs_tensor, outputs_tensor, reinterpret_cast<OpParameter *>(&op_param), &ctx, desc, nullptr);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  kernel->Run();

  std::vector<float> expect_output(144);
  for (int i = 0; i < 9; i++) {
    for (int j = 0; j < 16; j++) {
      expect_output[i + j * 9] = input[i * 16 + j];
    }
  }
  CompareOutputData(output.data(), expect_output.data(), 144, 0.00001);
  input0_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
}
}  // namespace mindspore
