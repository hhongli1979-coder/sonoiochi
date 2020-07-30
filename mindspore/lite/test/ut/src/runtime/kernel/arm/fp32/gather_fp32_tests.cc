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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/gather.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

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

class TestGatherFp32 : public mindspore::Common {
 public:
  TestGatherFp32() {}
};

TEST_F(TestGatherFp32, GatherFp32) {
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;

  GatherParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Gather;
  op_param.axis_ = 0;
  op_param.batchDims_ = 0;

  std::vector<float> input = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
                              17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
                              33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
  std::vector<int> in_shape = {2, 2, 3, 4};
  std::vector<int> indices = {1};
  std::vector<int> indices_shape = {1};

  lite::tensor::Tensor input0_tensor;
  lite::tensor::Tensor input1_tensor;
  inputs_tensor.push_back(&input0_tensor);
  inputs_tensor.push_back(&input1_tensor);
  input0_tensor.SetData(input.data());
  input1_tensor.SetData(indices.data());
  input0_tensor.set_shape(in_shape);
  input1_tensor.set_shape(indices_shape);

  std::vector<float> output(48);
  std::vector<int> output_shape;

  switch (op_param.axis_) {
    case 0: {
      std::vector<int> shape = {1, 2, 3, 4};
      output_shape.assign(shape.begin(), shape.end());
      break;
    }
    case 1: {
      std::vector<int> shape = {2, 1, 3, 4};
      output_shape.assign(shape.begin(), shape.end());
      break;
    }
    case 2: {
      std::vector<int> shape = {2, 2, 1, 4};
      output_shape.assign(shape.begin(), shape.end());
      break;
    }
    case 3: {
      std::vector<int> shape = {2, 2, 3, 1};
      output_shape.assign(shape.begin(), shape.end());
      break;
    }
    default:
      break;
  }

  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.SetData(output.data());

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Gather};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  lite::Context ctx;
  ctx.threadNum = 2;
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, &ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  kernel->Run();

  std::cout << std::endl;
  switch (op_param.axis_) {
    case 0: {
      std::vector<float> expect_output = {25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
                                          37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
      CompareOutput(output.data(), expect_output.data(), 24);
      break;
    }
    case 1: {
      std::vector<float> expect_output = {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                                          37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
      CompareOutput(output.data(), expect_output.data(), 24);
      break;
    }
    case 2: {
      std::vector<float> expect_output = {5, 6, 7, 8, 17, 18, 19, 20, 29, 30, 31, 32, 41, 42, 43, 44};
      CompareOutput(output.data(), expect_output.data(), 16);
      break;
    }
    case 3: {
      std::vector<float> expect_output = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46};
      CompareOutput(output.data(), expect_output.data(), 12);
      break;
    }
    default:
      break;
  }

  input0_tensor.SetData(nullptr);
  input1_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
}

TEST_F(TestGatherFp32, Gather_indices) {
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;

  GatherParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Gather;
  op_param.axis_ = 2;
  op_param.batchDims_ = 0;

  std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  std::vector<int> in_shape = {2, 2, 5};
  std::vector<int> indices = {0, 1, 3, 4};
  std::vector<int> indices_shape = {2, 2};

  lite::tensor::Tensor input0_tensor;
  lite::tensor::Tensor input1_tensor;
  inputs_tensor.push_back(&input0_tensor);
  inputs_tensor.push_back(&input1_tensor);
  input0_tensor.SetData(input.data());
  input1_tensor.SetData(indices.data());
  input0_tensor.set_shape(in_shape);
  input1_tensor.set_shape(indices_shape);

  std::vector<float> output(16);
  std::vector<int> output_shape = {2, 2, 2, 2};

  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.SetData(output.data());

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Gather};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  lite::Context ctx;
  ctx.threadNum = 2;
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, &ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  kernel->Run();

  std::vector<float> expect_output = {1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19, 20};
  CompareOutput(output.data(), expect_output.data(), 16);

  input0_tensor.SetData(nullptr);
  input1_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
}

}  // namespace mindspore