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
#include "mindspore/lite/src/backend/arm/common/common_func.h"
#include "mindspore/lite/src/backend/arm/fp32/bias.h"

namespace mindspore {

class TestBiasFp32 : public UT::Common {
 public:
  TestBiasFp32(){};
};

void CompareBiasOutput(float *output_data, int size) {
  printf("CompareBiasOutput outout:\n");
  for (int i = 0; i < size && i < 30; i++) {
    std::cout << output_data[i] << ", ";
  }
  std::cout << std::endl;

  std::vector<float> out = {10001, 20002, 30003, 40004, 10005, 20006, 30007, 40008, 10009, 20010, 30011, 40012,
                            10013, 20014, 30015, 40016, 10017, 20018, 30019, 40020, 10021, 20022, 30023, 40024};
  auto ground_truth = out.data();

  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    error = (abs > 0.00001) ? (error + abs) : (error);
  }
  error /= size;
  if (error > 0.0001) {
    printf("%f\n", error);
    EXPECT_EQ(0, 1);
  }
}

TEST_F(TestBiasFp32, test1) {
  auto bias_param = new BiasParameter();

  std::vector<float> in = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                           13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}; /* 2x3x1x4 NHWC */
  auto in_ptr = in.data();
  std::vector<float> bias = {10000, 20000, 30000, 40000};
  auto bias_ptr = bias.data();

  size_t size = 24;
  auto out = new float[size];
  kernel::biasadd(in_ptr, bias_ptr, out, size, bias.size());
  CompareBiasOutput(out, size);

  delete[] out;
  delete bias_param;
}
}  // namespace mindspore
