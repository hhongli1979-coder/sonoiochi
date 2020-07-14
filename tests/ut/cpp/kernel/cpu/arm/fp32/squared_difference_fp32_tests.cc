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
#include "mindspore/lite/src/backend/arm/fp32/squared_difference.h"
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"
#include "mindspore/lite/src/backend/arm/opclib/arithmetic.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {
namespace {
void CompareOutput(float *output_data, float *correct_data, int size) {
  std::cout << "Compare squared_difference outout:\n";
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
class TestSquaredDifferenceFp32 : public UT::Common {
 public:
  TestSquaredDifferenceFp32(){};
};

TEST_F(TestSquaredDifferenceFp32, SquaredDifference_test_0) {
  std::vector<float> input1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  std::vector<int> shape1 = {2, 3, 2};
  std::vector<float> input2 = {30, 31,
                               32, 33};
  std::vector<int> shape2 = {2, 1, 2};
  std::vector<float *> input(2, nullptr);
  input[0] = input1.data();
  input[1] = input2.data();
  float output[input1.size()];
  std::vector<int> output_shape = {2, 3, 2};

  tensor::Tensor input_tensor1;
  input_tensor1.SetData(input1.data());
  input_tensor1.set_shape(shape1);
  input_tensor1.set_data_type(kNumberTypeFloat32);

  tensor::Tensor input_tensor2;
  input_tensor2.SetData(input2.data());
  input_tensor2.set_shape(shape2);
  input_tensor2.set_data_type(kNumberTypeFloat32);

  std::vector<tensor::Tensor *> inputs_tensor(2);
  inputs_tensor[0] = &input_tensor1;
  inputs_tensor[1] = &input_tensor2;
  std::vector<tensor::Tensor *> outputs_tensor;
  tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);

  SquaredDifferenceParameter op_param;
  op_param.op_parameter_.type = schema::PrimitiveType_SquaredDifference;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_SquaredDifference};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, nullptr, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  output0_tensor.SetData(output);
  kernel->Run();
  
  std::vector<float> except_result = {400, 400, 324, 324, 256, 256, 144, 144, 100, 100,  64,  64};
  CompareOutput(output, except_result.data(),  input1.size());
  input_tensor1.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  std::cout << "test SquaredDifference_test_0 success.\n";
}

}  // namespace mindspore
