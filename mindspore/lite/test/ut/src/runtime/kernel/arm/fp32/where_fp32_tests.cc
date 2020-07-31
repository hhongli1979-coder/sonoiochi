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
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"

#include "mindspore/lite/src/runtime/kernel/arm/opclib/where.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "mindspore/lite/src/ir/tensor.h"

namespace mindspore {

class TestWhereFp32 : public mindspore::Common {
 public:
  TestWhereFp32() = default;
};

TEST_F(TestWhereFp32, WhereTest1) {
  WhereParameter whereParameter;
  bool input0[5] = {true, false, false, true, false};
  std::vector<float> input1 = {9.2, 5.2, 4.3, 1.1, 1.0};
  std::vector<int> shape1 = {5};
  std::vector<float> input2 = {9.2, 1.2, 4.2, 1.2, 2.0};
  std::vector<int> shape2 = {5};

  float output[5];
  std::vector<int> output_shape = {5};
  lite::tensor::Tensor *input_tensor0 = new lite::tensor::Tensor;
  TypeId tid_bool = kNumberTypeBool;
  input_tensor0->SetData(input0);
  input_tensor0->set_shape(shape1);
  input_tensor0->set_data_type(tid_bool);

  lite::tensor::Tensor *input_tensor1 = new lite::tensor::Tensor;
  TypeId tid_float32 = kNumberTypeFloat32;
  input_tensor1->SetData(input1.data());
  input_tensor1->set_shape(shape1);
  input_tensor1->set_data_type(tid_float32);

  lite::tensor::Tensor *input_tensor2 = new lite::tensor::Tensor;
  input_tensor2->SetData(input2.data());
  input_tensor2->set_shape(shape2);
  input_tensor2->set_data_type(tid_float32);

  std::vector<lite::tensor::Tensor *> inputs_tensor(3);
  inputs_tensor[0] = input_tensor0;
  inputs_tensor[1] = input_tensor1;
  inputs_tensor[2] = input_tensor2;

  std::vector<lite::tensor::Tensor *> outputs_tensor(1);
  lite::tensor::Tensor *output0_tensor = new lite::tensor::Tensor;
  output0_tensor->SetData(output);
  output0_tensor->set_shape(output_shape);
  outputs_tensor[0] = output0_tensor;

  lite::Context *ctx = new lite::Context;
  ctx->threadNum = 1;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Where};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&whereParameter, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor->shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  std::vector<float> except_out1 = {9.2, 1.2, 4.2, 1.1, 2.0};
  CompareOutputData(output, except_out1.data(), except_out1.size(), 0.000001);

  input_tensor0->SetData(nullptr);
  input_tensor1->SetData(nullptr);
  input_tensor2->SetData(nullptr);
  output0_tensor->SetData(nullptr);
  delete input_tensor0;
  delete input_tensor1;
  delete input_tensor2;
  delete output0_tensor;
  delete ctx;
}

TEST_F(TestWhereFp32, WhereTest2) {
  bool ind[1] = {true};
  std::vector<float> in1 = {9.2, 5.2, 4.3, 1.1, 1.0};
  std::vector<float> in2 = {9.2, 1.2, 4.2, 1.2, 2.0};
  std::vector<float> except_out = {9.2, 5.2, 4.3, 1.1, 1.0};
  float out[except_out.size()];
  WhereParameter *whereParameter = new WhereParameter;
  whereParameter->num_ = 1;
  whereParameter->num1_ = 5;
  whereParameter->num2_ = 5;
  whereParameter->number_ = 5;
  whereParameter->op_parameter_.thread_num_ = 4;

  Where(ind, in1.data(), in2.data(), out, whereParameter, 0);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 1);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 2);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 3);

  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
  delete[] whereParameter;
}

TEST_F(TestWhereFp32, WhereTest3) {
  bool ind[1] = {false};
  std::vector<float> in1 = {9.2, 5.2, 4.3, 1.1, 1.0};
  std::vector<float> in2 = {9.2, 1.2, 4.2, 1.2, 2.0};
  std::vector<float> except_out = {9.2, 1.2, 4.2, 1.2, 2.0};

  float out[except_out.size()];
  float out1[except_out.size()];
  float out2[except_out.size()];
  float out3[except_out.size()];
  WhereParameter *whereParameter = new WhereParameter;
  whereParameter->num_ = 1;
  whereParameter->num1_ = 5;
  whereParameter->num2_ = 5;
  whereParameter->number_ = 5;
  whereParameter->op_parameter_.thread_num_ = 4;

  Where(ind, in1.data(), in2.data(), out, whereParameter, 0);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 1);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 2);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 3);

  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
  delete[] whereParameter;
}

TEST_F(TestWhereFp32, WhereTest4) {
  bool ind[5] = {true, false, false, true, false};
  std::vector<float> in1 = {9.2, 5.2, 4.3, 1.1, 1.0};
  std::vector<float> in2 = {9.1};
  std::vector<float> except_out = {9.2, 9.1, 9.1, 1.1, 9.1};
  float out[except_out.size()];
  WhereParameter *whereParameter = new WhereParameter;
  whereParameter->num_ = 5;
  whereParameter->num1_ = 5;
  whereParameter->num2_ = 1;
  whereParameter->number_ = 5;
  whereParameter->op_parameter_.thread_num_ = 4;

  Where(ind, in1.data(), in2.data(), out, whereParameter, 0);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 1);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 2);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 3);

  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
  delete[] whereParameter;
}

TEST_F(TestWhereFp32, WhereTest5) {
  bool ind[5] = {true, false, false, true, true};
  std::vector<float> in1 = {9.2};
  std::vector<float> in2 = {9.1};
  std::vector<float> except_out = {9.2, 9.1, 9.1, 9.2, 9.2};
  float out[except_out.size()];
  WhereParameter *whereParameter = new WhereParameter;
  whereParameter->num_ = 5;
  whereParameter->num1_ = 1;
  whereParameter->num2_ = 1;
  whereParameter->number_ = 5;
  whereParameter->op_parameter_.thread_num_ = 4;

  Where(ind, in1.data(), in2.data(), out, whereParameter, 0);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 1);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 2);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 3);

  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
  delete[] whereParameter;
}

TEST_F(TestWhereFp32, WhereTest6) {
  bool ind[5] = {true, false, false, true, true};
  std::vector<float> in1 = {9.2};
  std::vector<float> in2 = {9.1};
  std::vector<float> except_out = {9.2, 9.1, 9.1, 9.2, 9.2};
  float out[except_out.size()];
  WhereParameter *whereParameter = new WhereParameter;
  whereParameter->num_ = 5;
  whereParameter->num1_ = 1;
  whereParameter->num2_ = 1;
  whereParameter->number_ = 5;
  whereParameter->op_parameter_.thread_num_ = 3;

  Where(ind, in1.data(), in2.data(), out, whereParameter, 0);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 1);
  Where(ind, in1.data(), in2.data(), out, whereParameter, 2);

  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
  delete[] whereParameter;
}

}  // namespace mindspore
