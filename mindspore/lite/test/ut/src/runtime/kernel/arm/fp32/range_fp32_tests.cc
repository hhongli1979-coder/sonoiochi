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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/range.h"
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

class TestRangeFp32 : public mindspore::Common {
 public:
  TestRangeFp32() {}
};

TEST_F(TestRangeFp32, RangeFp32) {
  int start = 23;
  int limit = 500;
  int delta = 7;
  int size = (int)ceil(float(limit - start) / delta);
  float *output = (float *)malloc(sizeof(float) * size);
  float *expect_output = (float *)malloc(sizeof(float) * size);

  int index = 0;
  for (int i = start; i < limit; i += delta) {
    expect_output[index++] = (float)i;
  }

  Range(output, start, limit, delta);
  CompareOutput(output, expect_output, size);

  free(output);
  free(expect_output);
}

TEST_F(TestRangeFp32, Range_test) {
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;

  RangeParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Range;
  op_param.start_ = 23;
  op_param.limit_ = 500;
  op_param.delta_ = 7;
  op_param.dType_ = kNumberTypeFloat32;

  int size = (int)ceil(float(op_param.limit_ - op_param.start_) / op_param.delta_);
  float output[size];

  lite::tensor::Tensor output0_tensor;
  std::vector<int> output_shape = {size};
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.SetData(output);

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Range};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, nullptr, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  //todo
  //ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  std::vector<float> expect_output = {
    23,  30,  37,  44,  51,  58,  65,  72,  79,  86,  93,  100, 107, 114, 121, 128, 135, 142, 149, 156, 163, 170, 177,
    184, 191, 198, 205, 212, 219, 226, 233, 240, 247, 254, 261, 268, 275, 282, 289, 296, 303, 310, 317, 324, 331, 338,
    345, 352, 359, 366, 373, 380, 387, 394, 401, 408, 415, 422, 429, 436, 443, 450, 457, 464, 471, 478, 485, 492, 499};
  CompareOutput(output, expect_output.data(), size);

  output0_tensor.SetData(nullptr);
}
}  // namespace mindspore
