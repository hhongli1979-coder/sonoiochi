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
#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/src/backend/arm/base/concat_base.h"
#include "mindspore/lite/src/backend/arm/int8/concat_int8.h"
#include "mindspore/lite/src/backend/arm/opclib/concat.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "mindspore/lite/src/ir/tensor.h"

namespace mindspore {

class TestConcatUint8 : public UT::Common {
 public:
  TestConcatUint8() {}
};

TEST_F(TestConcatUint8, Concat0_axis0_quan0) {
  std::vector<int8_t> input1 = {1, 2, 3, 4, 5, 6};
  std::vector<int8_t> input2 = {7, 8, 9, 10, 11, 12};
  std::vector<int8_t *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();

  int8_t output[input1.size() + input2.size()];

  QuantConcatParam *quant_concat_parm_ = new QuantConcatParam;
  quant_concat_parm_->output_dim_ = 2;
  quant_concat_parm_->input_num_ = 2;

  std::vector<int> shape1 = {3, 2};
  std::vector<int> shape2 = {3, 2};
  std::vector<int *> shapes(2, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  quant_concat_parm_->input_shapes_ = shapes.data();

  int input_size[] = {6, 6};
  quant_concat_parm_->input_sizes_ = input_size;

  float input_scale[] = {1.0, 1.0};
  int input_zp[] = {0, 0};
  quant_concat_parm_->inputs_scale_ = input_scale;
  quant_concat_parm_->inputs_zp_ = input_zp;

  quant_concat_parm_->output_scale_ = 1.0;
  quant_concat_parm_->output_zp_ = 0;

  int output_shape[] = {6, 2};
  quant_concat_parm_->output_shape_ = output_shape;

  Concat(input.data(), output, quant_concat_parm_, 0);
  std::vector<int8_t> except_result = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  PrintData("output data", output, input1.size() + input2.size());
  CompareOutputData(output, except_result.data(), input1.size() + input2.size(), 0.000001);
  delete[] quant_concat_parm_;
}

TEST_F(TestConcatUint8, Concat0_axis1_quan0) {
  std::vector<int8_t> input1 = {1, 2, 3, 4, 5, 6};

  std::vector<int8_t> input2 = {7, 8, 9, 10, 11, 12};

  std::vector<int8_t *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();

  int8_t output[input1.size() + input2.size()];

  QuantConcatParam *quant_concat_parm_ = new QuantConcatParam;
  quant_concat_parm_->output_dim_ = 2;
  quant_concat_parm_->input_num_ = 2;

  std::vector<int> shape1 = {3, 2};
  std::vector<int> shape2 = {3, 2};
  std::vector<int *> shapes(2, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  quant_concat_parm_->input_shapes_ = shapes.data();

  int input_size[] = {6, 6};
  quant_concat_parm_->input_sizes_ = input_size;

  float input_scale[] = {1.0, 1.0};
  int input_zp[] = {0, 0};
  quant_concat_parm_->inputs_scale_ = input_scale;
  quant_concat_parm_->inputs_zp_ = input_zp;

  quant_concat_parm_->output_scale_ = 1.0;
  quant_concat_parm_->output_zp_ = 0;

  int output_shape[] = {3, 4};
  quant_concat_parm_->output_shape_ = output_shape;

  Concat(input.data(), output, quant_concat_parm_, 1);
  std::vector<int8_t> except_result = {1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12};
  PrintData("output data", output, input1.size() + input2.size());
  CompareOutputData(output, except_result.data(), input1.size() + input2.size(), 0.000001);
  delete[] quant_concat_parm_;
}

TEST_F(TestConcatUint8, Concat0_axis0_quan1) {
  std::vector<int8_t> input1 = {1, 2, 3, 4, 5, 6};

  std::vector<int8_t> input2 = {7, 8, 9, 10, 11, 12};

  std::vector<int8_t *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();

  int8_t output[input1.size() + input2.size()];

  QuantConcatParam *quant_concat_parm_ = new QuantConcatParam;
  quant_concat_parm_->output_dim_ = 2;
  quant_concat_parm_->input_num_ = 2;

  std::vector<int> shape1 = {3, 2};
  std::vector<int> shape2 = {3, 2};
  std::vector<int *> shapes(2, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  quant_concat_parm_->input_shapes_ = shapes.data();

  int input_size[] = {6, 6};
  quant_concat_parm_->input_sizes_ = input_size;

  float input_scale[] = {2.0, 3.0};
  int input_zp[] = {0, 0};
  quant_concat_parm_->inputs_scale_ = input_scale;
  quant_concat_parm_->inputs_zp_ = input_zp;

  quant_concat_parm_->output_scale_ = 1.0;
  quant_concat_parm_->output_zp_ = 0;

  int output_shape[] = {6, 2};
  quant_concat_parm_->output_shape_ = output_shape;

  Concat(input.data(), output, quant_concat_parm_, 0);
  std::vector<int8_t> except_result = {2, 4, 6, 8, 10, 12, 21, 24, 27, 30, 33, 36};
  PrintData("output data", output, input1.size() + input2.size());
  CompareOutputData(output, except_result.data(), input1.size() + input2.size(), 0.000001);
  delete[] quant_concat_parm_;
}

TEST_F(TestConcatUint8, Concat0_axis1_quan1) {
  std::vector<int8_t> input1 = {1, 2, 3, 4, 5, 6};

  std::vector<int8_t> input2 = {7, 8, 9, 10, 11, 12};

  std::vector<int8_t *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();

  int8_t output[input1.size() + input2.size()];

  QuantConcatParam *quant_concat_parm_ = new QuantConcatParam;
  quant_concat_parm_->output_dim_ = 2;
  quant_concat_parm_->input_num_ = 2;

  std::vector<int> shape1 = {3, 2};
  std::vector<int> shape2 = {3, 2};
  std::vector<int *> shapes(2, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  quant_concat_parm_->input_shapes_ = shapes.data();

  int input_size[] = {6, 6};
  quant_concat_parm_->input_sizes_ = input_size;

  float input_scale[] = {2.0, 3.0};
  int input_zp[] = {0, 0};
  quant_concat_parm_->inputs_scale_ = input_scale;
  quant_concat_parm_->inputs_zp_ = input_zp;

  quant_concat_parm_->output_scale_ = 1.0;
  quant_concat_parm_->output_zp_ = 0;

  int output_shape[] = {3, 4};
  quant_concat_parm_->output_shape_ = output_shape;

  Concat(input.data(), output, quant_concat_parm_, 1);
  std::vector<int8_t> except_result = {2, 4, 21, 24, 6, 8, 27, 30, 10, 12, 33, 36};
  PrintData("output data", output, input1.size() + input2.size());
  CompareOutputData(output, except_result.data(), input1.size() + input2.size(), 0.000001);
  delete[] quant_concat_parm_;
}

TEST_F(TestConcatUint8, Concat1_axis0) {
  std::vector<uint8_t> input1 = {1, 2, 3, 4, 5, 6};
  std::vector<int> shape1 = {3, 2};
  std::vector<uint8_t> input2 = {7, 8, 9, 10, 11, 12};
  std::vector<int> shape2 = {3, 2};
  std::vector<uint8_t *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();

  uint8_t output[input1.size() + input2.size()];
  std::vector<int> output_shape = {6, 2};

  tensor::QuantArg input_quant_arg;
  input_quant_arg.scale = 1.0;
  input_quant_arg.zeroPoint = 0;
  tensor::QuantArg output_quant_arg;
  output_quant_arg.scale = 1.0;
  output_quant_arg.zeroPoint = 0;

  tensor::Tensor *input_tensor1 = new tensor::Tensor;
  TypeId tid_uint8 = kNumberTypeUInt8;
  input_tensor1->SetData(input1.data());
  input_tensor1->set_shape(shape1);
  input_tensor1->AddQuantParam(input_quant_arg);
  input_tensor1->set_data_type(tid_uint8);

  tensor::Tensor *input_tensor2 = new tensor::Tensor;
  input_tensor2->SetData(input2.data());
  input_tensor2->set_shape(shape2);
  input_tensor2->AddQuantParam(input_quant_arg);
  input_tensor2->set_data_type(tid_uint8);

  std::vector<tensor::Tensor *> inputs_tensor(2);
  inputs_tensor[0] = input_tensor1;
  inputs_tensor[1] = input_tensor2;

  std::vector<tensor::Tensor *> outputs_tensor(1);
  tensor::Tensor *output0_tensor = new tensor::Tensor;
  output0_tensor->SetData(output);
  output0_tensor->set_shape(output_shape);
  output0_tensor->AddQuantParam(output_quant_arg);
  output0_tensor->set_data_type(tid_uint8);
  outputs_tensor[0] = output0_tensor;

  ConcatParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Concat;
  op_param.axis_ = 0;
  lite::Context *ctx = new lite::Context;
  ctx->threadNum = 1;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Concat};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor->shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  std::vector<uint8_t> except_result = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  PrintData("output data", output, input1.size() + input2.size());
  CompareOutputData(output, except_result.data(), input1.size() + input2.size(), 0.000001);
  input_tensor1->SetData(nullptr);
  input_tensor2->SetData(nullptr);
  output0_tensor->SetData(nullptr);
  delete input_tensor1;
  delete input_tensor2;
  delete output0_tensor;
  delete ctx;
}

TEST_F(TestConcatUint8, Concat1_axis1) {
  std::vector<uint8_t> input1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  std::vector<int> shape1 = {2, 3, 2};
  std::vector<uint8_t> input2 = {30, 31, 32, 33};
  std::vector<int> shape2 = {2, 1, 2};
  std::vector<uint8_t *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();

  uint8_t output[input1.size() + input2.size()];
  std::vector<int> output_shape = {2, 4, 2};

  tensor::QuantArg input_quant_arg;
  input_quant_arg.scale = 1.0;
  input_quant_arg.zeroPoint = 0;
  tensor::QuantArg output_quant_arg;
  output_quant_arg.scale = 1.0;
  output_quant_arg.zeroPoint = 0;

  tensor::Tensor *input_tensor1 = new tensor::Tensor;
  TypeId tid_uint8 = kNumberTypeUInt8;
  input_tensor1->SetData(input1.data());
  input_tensor1->set_shape(shape1);
  input_tensor1->AddQuantParam(input_quant_arg);
  input_tensor1->set_data_type(tid_uint8);

  tensor::Tensor *input_tensor2 = new tensor::Tensor;
  input_tensor2->SetData(input2.data());
  input_tensor2->set_shape(shape2);
  input_tensor2->AddQuantParam(input_quant_arg);
  input_tensor2->set_data_type(tid_uint8);

  std::vector<tensor::Tensor *> inputs_tensor(2);
  inputs_tensor[0] = input_tensor1;
  inputs_tensor[1] = input_tensor2;

  std::vector<tensor::Tensor *> outputs_tensor(1);
  tensor::Tensor *output0_tensor = new tensor::Tensor;
  output0_tensor->SetData(output);
  output0_tensor->set_shape(output_shape);
  output0_tensor->AddQuantParam(output_quant_arg);
  output0_tensor->set_data_type(tid_uint8);
  outputs_tensor[0] = output0_tensor;

  ConcatParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Concat;
  op_param.axis_ = 1;
  lite::Context *ctx = new lite::Context;
  ctx->threadNum = 1;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Concat};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor->shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  std::vector<uint8_t> except_result = {10, 11, 12, 13, 14, 15, 30, 31, 20, 21, 22, 23, 24, 25, 32, 33};
  PrintData("output data", output, input1.size() + input2.size());
  CompareOutputData(output, except_result.data(), input1.size() + input2.size(), 0.000001);

  input_tensor1->SetData(nullptr);
  input_tensor2->SetData(nullptr);
  output0_tensor->SetData(nullptr);
  delete input_tensor1;
  delete input_tensor2;
  delete output0_tensor;
  delete ctx;
}
TEST_F(TestConcatUint8, Concat1_axis1_int8) {
  std::vector<int8_t> input1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  std::vector<int> shape1 = {2, 3, 2};
  std::vector<int8_t> input2 = {30, 31, 32, 33};
  std::vector<int> shape2 = {2, 1, 2};
  std::vector<int8_t *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();

  int8_t output[input1.size() + input2.size()];
  std::vector<int> output_shape = {2, 4, 2};

  tensor::QuantArg input_quant_arg;
  input_quant_arg.scale = 1.0;
  input_quant_arg.zeroPoint = 0;
  tensor::QuantArg output_quant_arg;
  output_quant_arg.scale = 1.0;
  output_quant_arg.zeroPoint = 0;

  tensor::Tensor *input_tensor1 = new tensor::Tensor;
  TypeId tid_int8 = kNumberTypeInt8;
  input_tensor1->SetData(input1.data());
  input_tensor1->set_shape(shape1);
  input_tensor1->AddQuantParam(input_quant_arg);
  input_tensor1->set_data_type(tid_int8);

  tensor::Tensor *input_tensor2 = new tensor::Tensor;
  input_tensor2->SetData(input2.data());
  input_tensor2->set_shape(shape2);
  input_tensor2->AddQuantParam(input_quant_arg);
  input_tensor2->set_data_type(tid_int8);

  std::vector<tensor::Tensor *> inputs_tensor(2);
  inputs_tensor[0] = input_tensor1;
  inputs_tensor[1] = input_tensor2;

  std::vector<tensor::Tensor *> outputs_tensor(1);
  tensor::Tensor *output0_tensor = new tensor::Tensor;
  output0_tensor->SetData(output);
  output0_tensor->set_shape(output_shape);
  output0_tensor->AddQuantParam(output_quant_arg);
  output0_tensor->set_data_type(tid_int8);
  outputs_tensor[0] = output0_tensor;

  ConcatParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Concat;
  op_param.axis_ = 1;
  lite::Context *ctx = new lite::Context;
  ctx->threadNum = 1;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Concat};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor->shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  std::vector<int8_t> except_result = {10, 11, 12, 13, 14, 15, 30, 31, 20, 21, 22, 23, 24, 25, 32, 33};
  PrintData("output data", output, input1.size() + input2.size());
  CompareOutputData(output, except_result.data(), input1.size() + input2.size(), 0.000001);
  input_tensor1->SetData(nullptr);
  input_tensor2->SetData(nullptr);
  output0_tensor->SetData(nullptr);
  delete input_tensor1;
  delete input_tensor2;
  delete output0_tensor;
  delete ctx;
}
}  // namespace mindspore
