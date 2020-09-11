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
#include "common/common_test.h"
#include "mindspore/lite/src/runtime/kernel/arm/nnacl/fp32/caffe_prelu.h"
#include "mindspore/lite/src/kernel_registry.h"

namespace mindspore {
class TestCaffePReluFp32 : public mindspore::Common {
 public:
  TestCaffePReluFp32() {}
};

TEST_F(TestCaffePReluFp32, CaffePRelu) {
  std::vector<float> input1 = {1, 2, -3, 6, -5, 4, -9, 8, 7, -10, 12, 11};
  bool input2[1] = {true};
  std::vector<float> input3 = {0.3, 0.1, 0.4, 0.5};
  std::vector<int> shape1 = {2, 2, 3};
  std::vector<int> shape2 = {1};
  std::vector<int> shape3 = {2, 2};
  std::vector<float *> input(1, nullptr);
  input[0] = input1.data();

  const int output_size = 12;
  float output[12];
  std::vector<int> output_shape = {12};
  lite::tensor::Tensor *input_tensor1 = new lite::tensor::Tensor;
  TypeId tid_float32 = kNumberTypeFloat32;
  input_tensor1->SetData(input1.data());
  input_tensor1->set_shape(shape1);
  input_tensor1->set_data_type(tid_float32);

  lite::tensor::Tensor *input_tensor2 = new lite::tensor::Tensor;
  TypeId tid_bool = kNumberTypeBool;
  input_tensor2->SetData(input2);
  input_tensor2->set_shape(shape2);
  input_tensor2->set_data_type(tid_bool);

  lite::tensor::Tensor *input_tensor3 = new lite::tensor::Tensor;
  input_tensor3->SetData(input3.data());
  input_tensor3->set_shape(shape3);
  input_tensor3->set_data_type(tid_float32);

  std::vector<lite::tensor::Tensor *> inputs_tensor(3);
  inputs_tensor[0] = input_tensor1;
  inputs_tensor[1] = input_tensor2;
  inputs_tensor[2] = input_tensor3;

  std::vector<lite::tensor::Tensor *> outputs_tensor(1);
  lite::tensor::Tensor *output0_tensor = new lite::tensor::Tensor;
  output0_tensor->SetData(output);
  output0_tensor->set_shape(output_shape);
  output0_tensor->set_data_type(tid_float32);
  outputs_tensor[0] = output0_tensor;

  CaffePReluParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_CaffePReLU;
  lite::Context *ctx = new lite::Context;
  ctx->thread_num_ = 2;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeFloat32, schema::PrimitiveType_CaffePReLU};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel =
    creator(inputs_tensor, outputs_tensor, reinterpret_cast<OpParameter *>(&op_param), ctx, desc);
  ASSERT_NE(kernel, nullptr);
  kernel->Run();
  float expect0[12] = {1.0, 2.0, -0.9, 6.0, -0.5, 4.0, -3.6, 8.0, 7.0, -5.0, 12.0, 11.0};
  CompareOutputData(output, expect0, output_size, 0.000001);

  input_tensor1->SetData(nullptr);
  output0_tensor->SetData(nullptr);
  delete input_tensor1;
  delete output0_tensor;
  delete ctx;
}
}  // namespace mindspore
