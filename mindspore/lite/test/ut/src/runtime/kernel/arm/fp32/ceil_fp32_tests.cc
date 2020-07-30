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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/arithmetic_self.h"

namespace mindspore {
namespace {
void CompareOutput(float *output_data, float *correct_data, int size) {
  std::cout << "Compare ceil outout:\n";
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

class TestCeilFp32 : public mindspore::Common {
 public:
  TestCeilFp32() = default;
};

TEST_F(TestCeilFp32, CeilTest1) {
  std::vector<float> in = {9.2, 5.2, 4.3, 1.1, 17.8};
  std::vector<float> except_out = {10, 6, 5, 2, 18};
  float out[in.size()];
  ElementCeil(in.data() ,out, in.size());
  CompareOutput(out, except_out.data(), except_out.size());
}
}  // namespace mindspore
