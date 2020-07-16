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

#include "src/backend/arm/opclib/winograd_utils.h"
#include <cstdio>

#define MIN_UNIT 2
#define MAX_UNIT 8

static OutputTransformUnitFunc outputTransformUnit[] = {
  nullptr,  // 0
  nullptr,  // 1
  OutputTransform8x2Unit,
  OutputTransform8x3Unit,
  OutputTransform8x4Unit,
  OutputTransform8x5Unit,
  OutputTransform8x6Unit,
  OutputTransform8x7Unit,
};

void InputTransform4x4Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {
#ifdef ENABLE_ARM
  float32x4_t src_data_0 = vld1q_f32(src_data + 0 * src_step);
  float32x4_t src_data_1 = vld1q_f32(src_data + 1 * src_step);
  float32x4_t src_data_2 = vld1q_f32(src_data + 2 * src_step);
  float32x4_t src_data_3 = vld1q_f32(src_data + 3 * src_step);

  float32x4_t d0 = vdupq_n_f32(4);
  float32x4_t d1 = vdupq_n_f32(2);
  float32x4_t d2 = vdupq_n_f32(0.25);

  float32x4_t dst_0 = src_data_0 - src_data_2 * d0;
  float32x4_t dst_1 = src_data_1 + src_data_2 * d1;
  float32x4_t dst_2 = src_data_2 * d1 - src_data_1;
  float32x4_t dst_3 = src_data_3 - src_data_1 * d2;

  vst1q_f32(dst_data + 0 * dst_step, dst_0);
  vst1q_f32(dst_data + 1 * dst_step, dst_1);
  vst1q_f32(dst_data + 2 * dst_step, dst_2);
  vst1q_f32(dst_data + 3 * dst_step, dst_3);
#else
  printf("Only has implement on arm.");
#endif
}

void InputTransform8x8Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {
#ifdef ENABLE_ARM
  float32x4_t src_data_0 = vld1q_f32(src_data + 0 * src_step);
  float32x4_t src_data_1 = vld1q_f32(src_data + 1 * src_step);
  float32x4_t src_data_2 = vld1q_f32(src_data + 2 * src_step);
  float32x4_t src_data_3 = vld1q_f32(src_data + 3 * src_step);
  float32x4_t src_data_4 = vld1q_f32(src_data + 4 * src_step);
  float32x4_t src_data_5 = vld1q_f32(src_data + 5 * src_step);
  float32x4_t src_data_6 = vld1q_f32(src_data + 6 * src_step);
  float32x4_t src_data_7 = vld1q_f32(src_data + 7 * src_step);

  float32x4_t d0 = vdupq_n_f32(5.4444446563720703);
  float32x4_t d1 = vdupq_n_f32(6.222222328186);
  float32x4_t d2 = vdupq_n_f32(0.25);

  float32x4_t dst_0 = src_data_0 - src_data_2 * d0;
  float32x4_t dst_1 = src_data_1 + src_data_2 * d1;
  float32x4_t dst_2 = src_data_2 * d1 - src_data_1;
  float32x4_t dst_3 = src_data_3 - src_data_1 * d2;

  vst1q_f32(dst_data + 0 * dst_step, dst_0);
  vst1q_f32(dst_data + 1 * dst_step, dst_1);
  vst1q_f32(dst_data + 2 * dst_step, dst_2);
  vst1q_f32(dst_data + 3 * dst_step, dst_3);
#else
  printf("Only has implement on arm.");
#endif
}

void OutputTransform4x2Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {
#ifdef ENABLE_ARM
  float32x4_t src_data_0 = vld1q_f32(src_data + 0 * src_step);
  float32x4_t src_data_1 = vld1q_f32(src_data + 1 * src_step);
  float32x4_t src_data_2 = vld1q_f32(src_data + 2 * src_step);
  float32x4_t src_data_3 = vld1q_f32(src_data + 3 * src_step);

  float32x4_t d0 = vdupq_n_f32(0.5);
  float32x4_t dst_0 = src_data_0 + src_data_1 + src_data_2;
  float32x4_t dst_1 = (src_data_1 - src_data_2) * d0 + src_data_3;

  vst1q_f32(dst_data + 0 * dst_step, dst_0);
  vst1q_f32(dst_data + 1 * dst_step, dst_1);
#else
  printf("Only has implement on arm.");
#endif
}

void OutputTransform4x3Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform8x2Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform8x3Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform8x4Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform8x5Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform8x6Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform8x7Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

// Reference to the paper "Fast Algorithms for Convolutional Neural Networks"
// Utilize cost model to compute performance gain.
// If the gain is greater than got from Im2col, winograd algorithm will be chosen.
int SelectOutputUnit(ConvParameter *conv_param) {
  auto input_batch = conv_param->input_batch_;
  auto kernel_h = conv_param->kernel_h_;
  auto kernel_w = conv_param->kernel_w_;
  auto in_channel = conv_param->input_channel_;
  auto out_h = conv_param->output_h_;
  auto out_w = conv_param->output_w_;
  auto out_channel = conv_param->output_channel_;
  int out_plane = out_h * out_w;

  int max_unit = ::sqrt(static_cast<float>(out_plane));
  max_unit = max_unit > MIN_UNIT ? max_unit : MIN_UNIT;
  max_unit = max_unit < MAX_UNIT ? max_unit : MAX_UNIT;
  int output_unit = 1;
  float ratio = 0.0f;
  // cost of conventional convolution multiplications
  float ori_cost = out_plane * out_channel * in_channel * kernel_h * kernel_w;

  for (int u = MIN_UNIT; u < max_unit; u++) {
    auto input_unit = u + kernel_h - 1;
    if (input_unit != 4 && input_unit != 8) {
      continue;
    }
    // don't count filter transform cost, because it can be processed once offline.
    float input_trans_unit_cost = 2 * input_unit * input_unit * input_unit * in_channel;
    float gemm_unit_cost = input_unit * input_unit * in_channel * out_channel;
    float output_trans_unit_cost = input_unit * u * (u + input_unit) * out_channel;
    // equation (23) in papar
    float winograd_cost = (input_trans_unit_cost + gemm_unit_cost + output_trans_unit_cost) *
                          (UP_DIV(out_w, u) * (UP_DIV(out_h, u))) * input_batch;
    float reduce_rate = ori_cost / winograd_cost;
    if (reduce_rate > ratio && reduce_rate > 1) {
      ratio = reduce_rate;
      output_unit = u;
    }
  }
  // If output_unit is 1, then it is conventional convolution
  return output_unit;
}

InputTransformUnitFunc GetInputTransFunc(int input_unit) {
  if (input_unit == 4) {
    return InputTransform4x4Unit;
  } else if (input_unit == 8) {
    return InputTransform8x8Unit;
  } else {
    printf("Only support 4 or 8 for input unit.");
    return nullptr;
  }
}

OutputTransformUnitFunc GetOutputTransFunc(int input_unit, int output_unit) {
  if (input_unit == 4 && output_unit == 2) {
    return OutputTransform4x2Unit;
  } else if (input_unit == 4 && output_unit == 3) {
    return OutputTransform4x3Unit;
  } else if (input_unit == 8) {
    return outputTransformUnit[output_unit];
  } else {
   printf(".");
    return nullptr;
  }
}