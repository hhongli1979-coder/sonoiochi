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
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/arg_min_max.h"

namespace mindspore {

class TestArgMinMaxTestFp32 : public mindspore::Common {
 public:
  TestArgMinMaxTestFp32() = default;
};

void CompareArgMinMaxOutput(float *output_data, float *correct_data, int size) {
  std::cout << "CompareArgMinMaxOutput outout:\n";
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

TEST_F(TestArgMinMaxTestFp32, ArgMaxTest1) {
  std::vector<float> in = {10, 20, 30, 40, 90, 20, 11, 15, 1, 50, 30, 45, 25, 50, 30};
  std::vector<float> except_out = {2, 2, 0, 2, 0};
  std::vector<int> shape = {3, 5};
  float out[5];
  ArgMax(in.data(), shape.data(), shape.size(), 0, false, out);
  CompareArgMinMaxOutput(out, except_out.data(), except_out.size());
}

TEST_F(TestArgMinMaxTestFp32, ArgMaxTest2) {
  std::vector<float> in = {10, 20, 30, 40, 90,
                           20, 11, 15, 1,  50,
                           30, 45, 25, 50, 30};
  std::vector<float> except_out = {30, 45, 30, 50, 90};
  std::vector<int> shape = {3, 5};
  float out[5];
  ArgMax(in.data(), shape.data(), shape.size(), 0, true, out);
  CompareArgMinMaxOutput(out, except_out.data(), except_out.size());
}

TEST_F(TestArgMinMaxTestFp32, ArgMinTest2) {
  std::vector<float> in = {10, 20, 30, 40, 90,
                           20, 11, 15, 1,  50,
                           30, 45, 25, 50, 30};
  std::vector<float> except_out = {10, 11, 15, 1, 30};
  std::vector<int> shape = {3, 5};
  float out[5];
  ArgMin(in.data(), shape.data(), shape.size(), 0, true, out);
  CompareArgMinMaxOutput(out, except_out.data(), except_out.size());
}
}  // namespace mindspore
