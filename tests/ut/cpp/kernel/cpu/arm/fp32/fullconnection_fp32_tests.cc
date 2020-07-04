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
#include "mindspore/lite/src/backend/arm/fp32/fullconnection.h"

namespace mindspore {

class TestFcFp32 : public UT::Common {
 public:
  TestFcFp32(){};
};

void CompareFcOutput(float *output_data, int size) {
  printf("TestFcFp32::FcFp32 outout:\n");
  for (int i = 0; i < size && i < 20; i++) {
    std::cout << output_data[i] << ", ";
  }
  std::cout << std::endl;

  std::vector<float> out = {1.6157111, -0.98469573, 0.6098231, 1.1649342, -1.2334653, 0.404779};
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
  /*   input_nhwc      weight    bias   ->   output */
  /*     2x2x1x4        3x8       3     ->    2x3  */
  auto *fc_param = new FullconnectionParameter();

  fc_param->a_transpose_ = false;
  fc_param->b_transpose_ = true;
  fc_param->row_ = 2;
  fc_param->col_ = 3;
  fc_param->deep_ = 8;
  fc_param->row_8_ = 8;
  fc_param->col_8_ = 8;
  fc_param->minf_ = -FLT_MAX;
  fc_param->maxf_ = FLT_MAX;
  size_t out_size = 6;

  std::vector<float> a = {-3.2366564, -4.7733846, -7.8329225, 16.146885, 5.060793,  -6.1471,  -1.7680453, -6.5721383,
                          17.87506,   -5.1192183, 10.742863,  1.4536934, 19.693445, 19.45783, 5.063163,   0.5234792};
  auto a_ptr = a.data();
  std::vector<float> b = {-0.0024438887, 0.0006738146, -0.008169129, 0.0021510671,  -0.012470592,   -0.0053063435,
                          0.006050155,   0.008656233,  0.012911413,  -0.0028635843, -0.00034080597, -0.0010622552,
                          -0.012254699,  -0.01312836,  0.0025241964, -0.004706142,  0.002451482,    -0.009558459,
                          0.004481974,   0.0033251503, -0.011705584, -0.001720293,  -0.0039410214,  -0.0073637343};
  auto b_ptr = b.data();
  std::vector<float> bias = {1.6103756, -0.9872417, 0.546849};
  auto bias_ptr = bias.data();

  auto out = new float[out_size];

  auto bias_c = new float[fc_param->col_8_];
  memset(bias_c, 0, fc_param->col_8_ * sizeof(float));
  memcpy(bias_c, bias_ptr, fc_param->col_ * sizeof(float));

  auto a_c8_ptr_ = new float[fc_param->row_8_ * fc_param->deep_];
  auto b_r8_ptr_ = new float[fc_param->col_8_ * fc_param->deep_];
  auto c_c8x8_ptr_ = new float[fc_param->col_8_ * fc_param->row_8_];

  if (fc_param->a_transpose_) {
    RowMajor2Row8Major(a_ptr, a_c8_ptr_, fc_param->deep_, fc_param->row_);
  } else {
    RowMajor2Col8Major(a_ptr, a_c8_ptr_, fc_param->row_, fc_param->deep_);
  }

  if (fc_param->b_transpose_) {
    RowMajor2Col8Major(b_ptr, b_r8_ptr_, fc_param->col_, fc_param->deep_);
  } else {
    RowMajor2Row8Major(b_ptr, b_r8_ptr_, fc_param->deep_, fc_param->col_);
  }

  fc(a_c8_ptr_, b_r8_ptr_, bias_c, c_c8x8_ptr_, fc_param);
  RowCol8x8Major2RowMajor(c_c8x8_ptr_, out, fc_param->row_, fc_param->col_);

  CompareFcOutput(out, out_size);

  delete[] out;
  delete fc_param;
}  // namespace mindspore
}  // namespace mindspore
