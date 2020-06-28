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
#include "kernel/cpu/arm/common/common_func.h"
#include "kernel/cpu/arm/fp32/fullconnection.h"

namespace mindspore {

class TestFcFp32 : public UT::Common {
 public:
  TestFcFp32(){};
};

void InitFcParam(mindspore::kernel::FullconnectionParam *fc_param) {
  fc_param->a_transpose_ = false;
  fc_param->b_transpose_ = false;
  fc_param->row_ = 2;
  fc_param->col_ = 2;
  fc_param->deep_ = 3;
}

void CompareFcOutput(float *output_data, int size) {
  printf("TestFcFp32::FcFp32 outout:\n");
  for (int i = 0; i < size; i++) {
    std::cout << output_data[i] << ", ";
  }
  std::cout << std::endl;

  std::vector<float> out = {10038, 20032, 10101, 20086};
  auto ground_truth = out.data();

  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= size;
  if (error > 0.0001) {
    printf("%f\n", error);
    EXPECT_EQ(0, 1);
  }
}

TEST_F(TestFcFp32, FcFp32) {
  // prepare stage
  auto fc_param = new mindspore::kernel::FullconnectionParam();
  InitFcParam(fc_param);

  std::vector<float> a = {1, 2, 3, 4, 5, 6};
  auto a_ptr = a.data();
  std::vector<float> b = {9, 8, 7, 6, 5, 4};
  auto b_ptr = b.data();
  std::vector<float> bias = {10000, 20000};
  auto bias_ptr = bias.data();

  size_t size = 4;
  auto out = new float[size];

  fc(a_ptr, b_ptr, bias_ptr, out, fc_param);

  CompareFcOutput(out, 4);

  // delete[] out;
  // delete fc_param;
}
}  // namespace mindspore
