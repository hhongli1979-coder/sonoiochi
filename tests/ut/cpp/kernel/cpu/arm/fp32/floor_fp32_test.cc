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
#include "mindspore/lite/src/backend/arm/opclib/arithmetic_self.h"
#include "mindspore/lite/src/backend/arm/opclib/floor.h"
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {

class TestFloorTestFp32 : public UT::Common {
 public:
  TestFloorTestFp32() = default;
};

TEST_F(TestFloorTestFp32, FloorTest) {
  std::vector<float> input = {1.1, -1.1, 3.123, -5.432, 0.1234, -0.0312};
  std::vector<int> in_shape = {1, 2, 3};
  std::vector<float> correct_out = {1.0, -2.0, 3.0, -6.0, 0, -1.0};
  auto in_ptr = input.data();
  auto corr_out_ptr = correct_out.data();
  int size = 1 * 2 * 3;
  auto out = new float[size];
  std::vector<int> out_shape = {1, 2, 3};
  std::vector<int *> shapes(2, nullptr);
  shapes[0] = in_shape.data();
  shapes[1] = out_shape.data();

  tensor::Tensor input_tensor;
  input_tensor.SetData(input.data());
  input_tensor.set_shape(in_shape);
  std::vector<tensor::Tensor *> inputs_tensor(1);
  inputs_tensor[0] = &input_tensor;
  std::vector<tensor::Tensor *> outputs_tensor;
  tensor::Tensor output_tensor;
  outputs_tensor.push_back(&output_tensor);

  ArithmeticSelfParameter op_param;
  op_param.op_parameter_.type = schema::PrimitiveType_Floor;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Floor};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, nullptr, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output_tensor.shape();
  ASSERT_EQ(output_tensor_shape, out_shape);
  output_tensor.SetData(out);
  kernel->Run();

  CompareOutputData(out, corr_out_ptr, size, 0.00001);
  input_tensor.SetData(nullptr);
  output_tensor.SetData(nullptr);
  delete[] out;
}

}  // namespace mindspore