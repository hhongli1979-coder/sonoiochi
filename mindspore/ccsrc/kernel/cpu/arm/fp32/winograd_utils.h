/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_WINOGRAD_UTILS_H_
#define MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_WINOGRAD_UTILS_H_

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "kernel/cpu/arm/fp32/matrix_table.h"

namespace mindspore::kernel {
using InputTransformUnitFunc = void (*)(const float *src_data, float *dst_data, int src_step, int dst_step);
using OutputTransformUnitFunc = void (*)(const float *src_data, float *dst_data, int src_step, int dst_step);

struct Matrix {
  void *data_;
  int m_;
  int k_;
  bool row_major_;
  ~Matrix() {
    if (data_ != nullptr) {
      free(data_);
      data_ = nullptr;
    }
  };
};

struct InputTransFucParam {
  int input_unit_;
  int in_channel_block_num_;
  int in_channel_;
  int pad_h_;
  int pad_w_;
  int input_h_;
  int input_w_;
  int output_unit_;
  int out_cal_num_;
  int out_w_block_num_;
  int out_z_step_;
  int src_per_compute_unit_offset_;
  int dst_per_compute_unit_offset_;
  int interval_x_s_;
  int interval_x_e_;
  int interval_y_s_;
  int interval_y_e_;
};

struct OutputTransFucParam {
  int input_unit_;
  int out_channel_block_num_;
  int out_channel_;
  int output_h_;
  int output_w_;
  int out_cal_num_;
  int output_unit_;
  int output_unit_num_;
  int interval_x_;
  int interval_y_;
  int input_z_step_;
  int out_z_step_;
  int src_per_compute_unit_offset_;
  int dst_per_compute_unit_offset_;
};

Matrix *TransformMatrixGenerator(int m, int k) {
  auto matrix = new Matrix;
  matrix->data_ = malloc(m * k * sizeof(float));
  matrix->m_ = m;
  matrix->k_ = k;
  matrix->row_major_ = true;
  return matrix;
}

void ChooseMatrixG(Matrix *matrix_g, Matrix *matrix_gt) {
  int m = matrix_g->m_;
  int k = matrix_g->k_;
  auto matrix_g_data = reinterpret_cast<float *>(matrix_g->data_);
  auto matrix_gt_data = reinterpret_cast<float *>(matrix_gt->data_);
  // m represents input unit, only 4 or 8 can be accepted for input unit.
  // k represents kernel unit, varies from 2 to 7.
  if (m == 4 && k == 2) {
    MatrixG4x2(matrix_g_data);
    MatrixGT2x4(matrix_gt_data);
  } else if (m == 8 && k == 2) {
    MatrixG8x2(matrix_g_data);
    MatrixGT2x8(matrix_gt_data);
  } else if (m == 8 && k == 3) {
    MatrixG8x3(matrix_g_data);
    MatrixGT3x8(matrix_gt_data);
  } else if (m == 8 && k == 4) {
    MatrixG8x4(matrix_g_data);
    MatrixGT4x8(matrix_gt_data);
  } else if (m == 8 && k == 5) {
    MatrixG8x5(matrix_g_data);
    MatrixGT5x8(matrix_gt_data);
  } else if (m == 8 && k == 6) {
    MatrixG8x6(matrix_g_data);
    MatrixGT6x8(matrix_gt_data);
  } else if (m == 8 && k == 7) {
    MatrixG8x7(matrix_g_data);
    MatrixGT7x8(matrix_gt_data);
  } else {
    MS_EXCEPTION(ValueError) << "Unsupported input unit or kernel unit.";
  }
}

void MatrixMultiply(const float *matrix_a, const float *matrix_b, float *matrix_c, int m, int k, int n, bool row) {
  MS_EXCEPTION_IF_NULL(matrix_a);
  MS_EXCEPTION_IF_NULL(matrix_b);
  MS_EXCEPTION_IF_NULL(matrix_c);

  // row-major implementation
  int count = 0;
  for (int h = 0; h < m; h++) {
    int h_offset = h * k;
    for (int w = 0; w < n; w++) {
      float res = 0;
      for (int i = 0; i < k; i++) {
        res += *(matrix_a + h_offset + i) * *(matrix_b + w + i * n);
      }
      *(matrix_c + count) = res;
      count++;
    }
  }
}

void InputTransform4x4Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {
  // todo
#ifdef MS_USE_NEON
  float32x4_t src_data_0 = vld1q_f32(src_data);
  float32x4_t src_data_1 = vld1q_f32(src_data + 4);
  float32x4_t src_data_2 = vld1q_f32(src_data + 8);
  float32x4_t src_data_3 = vld1q_f32(src_data + 12);
#else
  float src_data_0 = src_data[0];
  float src_data_1 = src_data[1];
  float src_data_2 = src_data[2];
  float src_data_3 = src_data[3];
#endif

#ifdef MS_USE_NEON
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
  *(dst_data + 0 * dst_step) = src_data_0 - src_data_2 * 4.f;
  *(dst_data + 1 * dst_step) = src_data_1 + src_data_2 * 2.f;
  *(dst_data + 2 * dst_step) = src_data_2 * 2.f - src_data_1;
  *(dst_data + 3 * dst_step) = src_data_3 - src_data_1 * 0.25f;
#endif
}

void InputTransform8x8Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform4x2Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

void OutputTransform4x3Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

int SelectOutputUnit(int channel_in, int channel_out, int kernel_h) {
  int output_unit = 1;
  // todo
  return output_unit;
}

InputTransformUnitFunc GetInputTransFunc(int input_unit) {
  if (input_unit == 4) {
    return InputTransform4x4Unit;
  } else if (input_unit == 8) {
    return InputTransform8x8Unit;
  } else {
    MS_EXCEPTION(ValueError) << "Only support 4 or 8 for input unit.";
    return nullptr;
  }
}

OutputTransformUnitFunc GetOutputTransFunc(int input_unit, int output_unit) {
  // todo
  if (input_unit == 4 && output_unit ==2) {
    return OutputTransform4x2Unit;
  } else if (input_unit == 4 && output_unit ==3) {
    return OutputTransform4x3Unit;
  } else {
    MS_EXCEPTION(ValueError) << ".";
    return nullptr;
  }
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_WINOGRAD_UTILS_H_
