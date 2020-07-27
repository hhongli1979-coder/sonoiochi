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
#include "mindspore/lite/src/runtime/kernel/arm/fp32/concat.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/concat.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {
namespace {
void CompareOutput(float *output_data, float *correct_data, int size) {
  std::cout << "Compare concat outout:\n";
  for (int i = 0; i < size && i < 30; i++) {
    std::cout << output_data[i] << " ";
  }
  std::cout << std::endl;

  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - correct_data[i]);
    ASSERT_LE(abs, 0.000001);
  }
}
}

class TestConcatFp32 : public UT::Common {
 public:
  TestConcatFp32() {}
};

TEST_F(TestConcatFp32, Concat1_axis_0) {
  std::vector<float> input1 = {1, 2,
                               3, 4,
                               5, 6};
  std::vector<int> shape1 = {3, 2};
  std::vector<float> input2 = {7, 8,
                               9, 10,
                               11, 12};
  std::vector<int> shape2 = {3, 2};
  std::vector<float *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();
  float output[input1.size() + input2.size()];
  std::vector<int> output_shape = {6, 2};
  std::vector<int *> shapes(3, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  shapes[2] = output_shape.data();

  Concat(input.data(), input.size(), 0, shapes.data(), shape1.size(), output);
  std::vector<float> except_result = {1, 2,
                                      3, 4,
                                      5, 6,
                                      7, 8,
                                      9, 10,
                                      11, 12};
  CompareOutput(output, except_result.data(),  input1.size() + input2.size());
}

TEST_F(TestConcatFp32, Concat1_axis_1) {
  std::vector<float> input1 = {1, 2,
                               3, 4,
                               5, 6};
  std::vector<int> shape1 = {3, 2};
  std::vector<float> input2 = {7, 8,
                               9, 10,
                               11, 12};
  std::vector<int> shape2 = {3, 2};
  std::vector<float *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();
  float output[input1.size() + input2.size()];
  std::vector<int> output_shape = {3, 4};
  std::vector<int *> shapes(3, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  shapes[2] = output_shape.data();

  Concat(input.data(), input.size(), 1, shapes.data(), shape1.size(), output);
  std::vector<float> except_result = {1, 2, 7, 8,
                                      3, 4, 9, 10,
                                      5, 6, 11, 12};
  CompareOutput(output, except_result.data(),  input1.size() + input2.size());
}

TEST_F(TestConcatFp32, Concat1_test_2) {
  std::vector<float> input1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  std::vector<int> shape1 = {2, 3, 2};
  std::vector<float> input2 = {30, 31,
                               32, 33};
  std::vector<int> shape2 = {2, 1, 2};
  std::vector<float *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();
  float output[input1.size() + input2.size()];
  std::vector<int> output_shape = {2, 4, 2};
  std::vector<int *> shapes(3, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  shapes[2] = output_shape.data();

  Concat(input.data(), input.size(), 1, shapes.data(), shape1.size(), output);
  std::vector<float> except_result = {10, 11, 12, 13, 14, 15, 30, 31, 20, 21, 22, 23, 24, 25, 32, 33};
  CompareOutput(output, except_result.data(),  input1.size() + input2.size());
}

TEST_F(TestConcatFp32, Concat2_test_0) {
  std::vector<float> input1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  std::vector<int> shape1 = {2, 3, 2};
  std::vector<float> input2 = {30, 31,
                               32, 33};
  std::vector<int> shape2 = {2, 1, 2};
  std::vector<float *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();
  float output[input1.size() + input2.size()];
  std::vector<int> output_shape = {2, 4, 2};
  std::vector<int *> shapes(3, nullptr);
  shapes[0] = shape1.data();
  shapes[1] = shape2.data();
  shapes[2] = output_shape.data();
  lite::tensor::Tensor input_tensor1;
  input_tensor1.SetData(input1.data());
  input_tensor1.set_shape(shape1);

  lite::tensor::Tensor input_tensor2;
  input_tensor2.SetData(input2.data());
  input_tensor2.set_shape(shape2);
  std::vector<lite::tensor::Tensor *> inputs_tensor(2);
  inputs_tensor[0] = &input_tensor1;
  inputs_tensor[1] = &input_tensor2;
  std::vector<lite::tensor::Tensor *> outputs_tensor;
  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);

  ConcatParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Concat;
  op_param.axis_ = 1;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Concat};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, nullptr, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  output0_tensor.SetData(output);
  kernel->Run();
  
  std::vector<float> except_result = {10, 11, 12, 13, 14, 15, 30, 31, 20, 21, 22, 23, 24, 25, 32, 33};
  CompareOutput(output, except_result.data(),  input1.size() + input2.size());
  input_tensor1.SetData(nullptr);
  input_tensor2.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  std::cout << "test Concat2_test_0 success.\n";

}
}  // namespace mindspore
