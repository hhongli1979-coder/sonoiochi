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
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/stack.h"

namespace mindspore {

class StackTestFp32 : public mindspore::Common {
 public:
  StackTestFp32() {};
};

TEST_F(StackTestFp32, StackTest1) {
  float in1[12] = {1, 2, 10, 3, 4, 30, 11, 12, 110, 31, 41, 300};
  float in2[12] = {5, 6, 50, 7, 8, 70, 51, 61, 500, 71, 81, 700};
  float *inputs[2];
  inputs[0] = in1;
  inputs[1] = in2;
  int out_size = 24;
  float expect_out[24] = {1, 2, 10, 3, 4, 30, 5, 6, 50, 7, 8, 70,
                          11, 12, 110, 31, 41, 300, 51, 61, 500, 71, 81, 700};

  float output[out_size];
  int in_shape[3] = {2, 2, 3};
  DoStack((const float **)inputs, 2, in_shape, 3, 1, output);
  for (int i = 0; i < out_size; ++i) {
    std::cout << output[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(output, expect_out, out_size, 0.000001);
}

TEST_F(StackTestFp32, StackTest2) {
  float in1[3] = {1, 2, 3};
  float in2[3] = {4, 5, 6};
  float *inputs[2];
  inputs[0] = in1;
  inputs[1] = in2;
  int out_size = 6;
  float expect_out[6] = {1, 4, 2, 5, 3, 6};

  float output[out_size];
  int in_shape[1] = {3};
  DoStack((const float **)inputs, 2, in_shape, 1, 1, output);
  for (int i = 0; i < out_size; ++i) {
    std::cout << output[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(output, expect_out, out_size, 0.000001);
}
}  // namespace mindspore
