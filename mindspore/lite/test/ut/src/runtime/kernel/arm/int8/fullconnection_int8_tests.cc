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
#include <sys/time.h>
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "src/runtime/kernel/arm/int8/fullconnection_int8.h"
#include "src/runtime/kernel/arm/opclib/int8/matmul.h"
#include "src/runtime/kernel/arm/opclib/common_func.h"

namespace mindspore {

class TestFcInt8 : public mindspore::Common {
 public:
  TestFcInt8(){};
};

void Quantize(float *input_data, int length, float scale, int zero_point, int8_t *output_data) {
  for (int i = 0; i < length; ++i) {
    int8_t q = static_cast<int8_t>(std::max<float>(
      std::numeric_limits<int8_t>::min(),
      std::min<float>(std::numeric_limits<int8_t>::max(), std::round(zero_point + (input_data[i] / scale)))));
    output_data[i] = q;
  }
}

TEST_F(TestFcInt8, fcint8_new) {
  /*   input_nhwc      weight    bias   ->   output */
  /*     2x2x1x4        3x8       3     ->    2x3  */
  auto *fc_param = new MatMulParameter();
  fc_param->a_transpose_ = false;
  fc_param->b_transpose_ = true;
  fc_param->row_ = 1;
  fc_param->col_ = 1;
  fc_param->deep_ = 8;
  fc_param->row_8_ = 8;
  fc_param->col_8_ = 8;
  fc_param->minf_ = -FLT_MAX;
  fc_param->maxf_ = FLT_MAX;
  size_t out_size = 1;

  float a_ptr[8] = {-3.2366564, -4.7733846, -7.8329225, 16.146885, 5.060793, -6.1471, -1.7680453, -6.5721383};
  float b_ptr[8] = {-0.24438887, 0.6738146, -0.8169129, 0.21510671, -0.12470592, -0.53063435, 0.6050155, 0.8656233};
  // float bias_ptr[] = {1.6103756, -0.9872417, 0.546849};
  int bias_ptr[1] = {0};

  float input_max = 20;
  float input_min = -20;
  float weight_max = 1;
  float weight_min = -1;
  float output_max = 10;
  float output_min = -10;

  FcQuantArg p;
  p.input.scale_ = (input_max - input_min) / (std::numeric_limits<int8_t>::max() - std::numeric_limits<int8_t>::min());
  p.input.zp_ = std::numeric_limits<int8_t>::max() - input_max / p.input.scale_;
  p.weight.scale_ =
    (weight_max - weight_min) / (std::numeric_limits<int8_t>::max() - std::numeric_limits<int8_t>::min());
  p.weight.zp_ = std::numeric_limits<int8_t>::max() - weight_max / p.weight.scale_;
  p.output.scale_ =
    (output_max - output_min) / (std::numeric_limits<int8_t>::max() - std::numeric_limits<int8_t>::min());
  p.output.zp_ = std::numeric_limits<int8_t>::max() - output_max / p.output.scale_;
  double real_multiplier = (double)p.input.scale_ * p.weight.scale_ / p.output.scale_;
  QuantizeMultiplier(real_multiplier, &p.quant_multiplier, &p.output_shift);
  CalculateActivationRangeQuantized(FLT_MAX, FLT_MIN, p.output.scale_, p.output.zp_, &p.out_act_max, &p.out_act_min);

  int8_t a_int8[8] = {0};
  int8_t b_int8[8] = {0};
  Quantize(a_ptr, 8, p.input.scale_, p.input.zp_, a_int8);
  Quantize(b_ptr, 8, p.weight.scale_, p.weight.zp_, b_int8);

  auto out = new int8_t[out_size];
  // auto bias_c = new float[fc_param->col_8_];
  // memset(bias_c, 0, fc_param->col_8_ * sizeof(float));
  // memcpy(bias_c, bias_ptr, fc_param->col_ * sizeof(float));
  auto a_c8_ptr_ = new int8_t[fc_param->row_8_ * fc_param->deep_];
  auto b_r8_ptr_ = new int8_t[fc_param->col_8_ * fc_param->deep_];
  auto c_r8x8_ptr_ = new int[fc_param->col_8_ * fc_param->row_8_];
  memset(a_c8_ptr_, 0, fc_param->row_8_ * fc_param->deep_ * sizeof(int8_t));
  memset(b_r8_ptr_, 0, fc_param->col_8_ * fc_param->deep_ * sizeof(int8_t));
  memset(c_r8x8_ptr_, 0, fc_param->col_8_ * fc_param->row_8_ * sizeof(int));
  RowMajor2Col8MajorInt8(a_int8, a_c8_ptr_, fc_param->row_, fc_param->deep_);
  RowMajor2Col8MajorInt8(b_int8, b_r8_ptr_, fc_param->col_, fc_param->deep_);
  MatMulInt8(a_c8_ptr_, b_r8_ptr_, c_r8x8_ptr_, fc_param->row_8_, fc_param->col_8_, fc_param->deep_, p.input.zp_,
             p.weight.zp_);
  PostFuncInt8(c_r8x8_ptr_, bias_ptr, out, fc_param->col_, fc_param->row_, fc_param->col_8_, fc_param->row_8_,
               p.quant_multiplier, p.output_shift, p.output.zp_, p.out_act_min, p.out_act_max);
  float r = p.output.scale_ * (out[0] - p.output.zp_);
  printf("%d %f\n", out[0], r);

  float correct[] = {3.31880602};

  delete[] out;
  delete fc_param;
}

TEST_F(TestFcInt8, fcint8) {
  /*   input_nhwc      weight    bias   ->   output */
  /*     2x2x1x4        3x8       3     ->    2x3  */
  auto *fc_param = new MatMulParameter();
  fc_param->a_transpose_ = false;
  fc_param->b_transpose_ = true;
  fc_param->row_ = 1;
  fc_param->col_ = 1;
  fc_param->deep_ = 8;
  fc_param->row_8_ = 8;
  fc_param->col_8_ = 8;
  fc_param->minf_ = -FLT_MAX;
  fc_param->maxf_ = FLT_MAX;
  size_t out_size = 1;

  float a_ptr[8] = {-3.2366564, -4.7733846, -7.8329225, 16.146885, 5.060793, -6.1471, -1.7680453, -6.5721383};
  float b_ptr[8] = {-0.24438887, 0.6738146, -0.8169129, 0.21510671, -0.12470592, -0.53063435, 0.6050155, 0.8656233};
  // float bias_ptr[] = {1.6103756, -0.9872417, 0.546849};
  int8_t bias_ptr[1] = {0};

  float input_max = 20;
  float input_min = -20;
  float weight_max = 1;
  float weight_min = -1;
  float output_max = 10;
  float output_min = -10;

  FcQuantArg p;
  p.input.scale_ = (input_max - input_min) / (std::numeric_limits<int8_t>::max() - std::numeric_limits<int8_t>::min());
  p.input.zp_ = std::numeric_limits<int8_t>::max() - input_max / p.input.scale_;
  p.weight.scale_ =
    (weight_max - weight_min) / (std::numeric_limits<int8_t>::max() - std::numeric_limits<int8_t>::min());
  p.weight.zp_ = std::numeric_limits<int8_t>::max() - weight_max / p.weight.scale_;
  p.output.scale_ =
    (output_max - output_min) / (std::numeric_limits<int8_t>::max() - std::numeric_limits<int8_t>::min());
  p.output.zp_ = std::numeric_limits<int8_t>::max() - output_max / p.output.scale_;
  double real_multiplier = (double)p.input.scale_ * p.weight.scale_ / p.output.scale_;
  QuantizeMultiplier(real_multiplier, &p.quant_multiplier, &p.output_shift);
  CalculateActivationRangeQuantized(FLT_MAX, FLT_MIN, p.output.scale_, p.output.zp_, &p.out_act_max, &p.out_act_min);

  int8_t a_int8[8] = {0};
  int8_t b_int8[8] = {0};
  Quantize(a_ptr, 8, p.input.scale_, p.input.zp_, a_int8);
  Quantize(b_ptr, 8, p.weight.scale_, p.weight.zp_, b_int8);

  auto out = new int8_t[out_size];
  // auto bias_c = new float[fc_param->col_8_];
  // memset(bias_c, 0, fc_param->col_8_ * sizeof(float));
  // memcpy(bias_c, bias_ptr, fc_param->col_ * sizeof(float));
  auto a_c8_ptr_ = new int8_t[fc_param->row_8_ * fc_param->deep_];
  auto b_r8_ptr_ = new int8_t[fc_param->col_8_ * fc_param->deep_];
  auto c_r8x8_ptr_ = new int8_t[fc_param->col_8_ * fc_param->row_8_];
  memset(a_c8_ptr_, 0, fc_param->row_8_ * fc_param->deep_ * sizeof(int8_t));
  memset(b_r8_ptr_, 0, fc_param->col_8_ * fc_param->deep_ * sizeof(int8_t));
  memset(c_r8x8_ptr_, 0, fc_param->col_8_ * fc_param->row_8_ * sizeof(int8_t));
  RowMajor2Col8MajorInt8(a_int8, a_c8_ptr_, fc_param->row_, fc_param->deep_);
  RowMajor2Col8MajorInt8(b_int8, b_r8_ptr_, fc_param->col_, fc_param->deep_);
  GemmInt8(a_c8_ptr_, b_r8_ptr_, bias_ptr, c_r8x8_ptr_, fc_param->row_8_, fc_param->col_8_, fc_param->deep_, &p);
  GemmRowCol8x8Major2RowMajorInt8(c_r8x8_ptr_, out, fc_param->row_, fc_param->col_);
  float r = p.output.scale_ * (out[0] - p.output.zp_);
  printf("%d %f\n", out[0], r);

  float correct[] = {3.31880602};

  delete[] out;
  delete fc_param;
}

}  // namespace mindspore
