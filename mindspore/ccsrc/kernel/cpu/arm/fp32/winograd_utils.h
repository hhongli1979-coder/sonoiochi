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

namespace mindspore::kernel {
using InputTransformUnitFunc = void (*)(const float *src_data, float *dst_data, int src_step, int dst_step);

struct Matrix {
  void *data_;
  int m_;
  int k_;
  bool row_major_;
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
  int in_channel_block_size_;
  int out_z_step_;
  int compute_unit_size_;
  int src_per_compute_unit_offset_;
  int dst_per_compute_unit_offset_;
};

inline int SelectOutputUnit(int channel_in, int channel_out, int kernel_h) {
  int output_unit = 1;
  // todo
  return output_unit;
}

inline Matrix *TransformMatrixGenerator(int m, int k) {
  auto matrix = new Matrix;
  matrix->data_ = malloc(m * k * sizeof(float));
  matrix->m_ = m;
  matrix->k_ = k;
  matrix->row_major_ = true;
  return matrix;
}

inline void MatrixMultiply(const float *matrix_a, const float *matrix_b, float *matrix_c, int m, int k, int n,
                           bool row) {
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

inline void MatrixG4x2(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 0.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 0.5f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = -0.5f;
  matrix_data[6] = 0.0f;
  matrix_data[7] = 1.0f;
}

inline void MatrixGT2x4(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 1.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 0.0f;
  matrix_data[4] = 0.0f;
  matrix_data[5] = 0.5f;
  matrix_data[6] = -0.5f;
  matrix_data[7] = 1.0f;
}

inline void MatrixG8x2(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 0.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 0.5f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = -0.5f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 1.0f;
  matrix_data[8] = 1.0f;
  matrix_data[9] = -1.0f;
  matrix_data[10] = 1.0f;
  matrix_data[11] = 1.5f;
  matrix_data[12] = 1.0f;
  matrix_data[13] = -1.5f;
  matrix_data[14] = 0.0f;
  matrix_data[15] = 1.0f;
}

inline void MatrixGT2x8(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 1.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 1.5f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = 1.0f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 0.0f;
  matrix_data[8] = 0.0f;
  matrix_data[9] = 0.5f;
  matrix_data[10] = -0.5f;
  matrix_data[11] = 1.0f;
  matrix_data[12] = -1.0f;
  matrix_data[13] = 1.5f;
  matrix_data[14] = -1.5f;
  matrix_data[15] = 1.0f;
}

inline void MatrixG8x3(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 0.0f;
  matrix_data[2] = 0.0f;
  matrix_data[3] = 1.0f;
  matrix_data[4] = 0.5f;
  matrix_data[5] = 0.25f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = -0.5f;
  matrix_data[8] = 0.25f;
  matrix_data[9] = 1.0f;
  matrix_data[10] = 1.0f;
  matrix_data[11] = 1.0f;
  matrix_data[12] = 1.0f;
  matrix_data[13] = -1.0f;
  matrix_data[14] = 1.0f;
  matrix_data[15] = 1.0f;
  matrix_data[16] = 1.5f;
  matrix_data[17] = 2.25f;
  matrix_data[18] = 1.0f;
  matrix_data[19] = -1.5f;
  matrix_data[20] = 2.25f;
  matrix_data[21] = 0.0f;
  matrix_data[22] = 0.0f;
  matrix_data[23] = 1.0f;
}

inline void MatrixGT3x8(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 1.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 1.0f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = 1.0f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 0.0f;
  matrix_data[8] = 0.0f;
  matrix_data[9] = 0.5f;
  matrix_data[10] = -0.5f;
  matrix_data[11] = 1.0f;
  matrix_data[12] = -1.0f;
  matrix_data[13] = 1.5f;
  matrix_data[14] = -1.5f;
  matrix_data[15] = 0.0f;
  matrix_data[16] = 0.0f;
  matrix_data[17] = 0.25f;
  matrix_data[18] = 0.25f;
  matrix_data[19] = 1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = 2.25f;
  matrix_data[22] = 2.25f;
  matrix_data[23] = 1.0f;
}

inline void MatrixG8x4(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 0.0f;
  matrix_data[2] = 0.0f;
  matrix_data[3] = 0.0f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = 0.5f;
  matrix_data[6] = 0.25f;
  matrix_data[7] = 0.125f;
  matrix_data[8] = 1.0f;
  matrix_data[9] = -0.5f;
  matrix_data[10] = 0.25f;
  matrix_data[11] = -0.125f;
  matrix_data[12] = 1.0f;
  matrix_data[13] = 1.0f;
  matrix_data[14] = 1.0f;
  matrix_data[15] = 1.0f;
  matrix_data[16] = 1.0f;
  matrix_data[17] = -1.0f;
  matrix_data[18] = 1.0f;
  matrix_data[19] = -1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = 1.5f;
  matrix_data[22] = 2.25f;
  matrix_data[23] = 3.375f;
  matrix_data[24] = 1.0f;
  matrix_data[25] = -1.5f;
  matrix_data[26] = 2.25f;
  matrix_data[27] = -3.375f;
  matrix_data[28] = 0.0f;
  matrix_data[29] = 0.0f;
  matrix_data[30] = 0.0f;
  matrix_data[31] = 1.0f;
}

inline void MatrixGT4x8(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 1.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 1.0f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = 1.0f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 0.0f;
  matrix_data[8] = 0.0f;
  matrix_data[9] = 0.5f;
  matrix_data[10] = -0.5f;
  matrix_data[11] = 1.0f;
  matrix_data[12] = -1.0f;
  matrix_data[13] = 1.5f;
  matrix_data[14] = -1.5f;
  matrix_data[15] = 0.0f;
  matrix_data[16] = 0.0f;
  matrix_data[17] = 0.25f;
  matrix_data[18] = 0.25f;
  matrix_data[19] = 1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = 2.25f;
  matrix_data[22] = 2.25f;
  matrix_data[23] = 0.0f;
  matrix_data[24] = 0.0f;
  matrix_data[25] = 0.125f;
  matrix_data[26] = -0.125f;
  matrix_data[27] = 1.0f;
  matrix_data[28] = -1.0f;
  matrix_data[29] = 3.375f;
  matrix_data[30] = -3.375f;
  matrix_data[31] = 1.0f;
}

inline void MatrixG8x5(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 0.0f;
  matrix_data[2] = 0.0f;
  matrix_data[3] = 0.0f;
  matrix_data[4] = 0.0f;
  matrix_data[5] = 1.0f;
  matrix_data[6] = 0.5f;
  matrix_data[7] = 0.25f;
  matrix_data[8] = 0.125f;
  matrix_data[9] = 0.0625f;
  matrix_data[10] = 1.0f;
  matrix_data[11] = -0.5f;
  matrix_data[12] = 0.25f;
  matrix_data[13] = -0.125f;
  matrix_data[14] = 0.0625f;
  matrix_data[15] = 1.0f;
  matrix_data[16] = 1.0f;
  matrix_data[17] = 1.0f;
  matrix_data[18] = 1.0f;
  matrix_data[19] = 1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = -1.0f;
  matrix_data[22] = 1.0f;
  matrix_data[23] = -1.0f;
  matrix_data[24] = 1.0f;
  matrix_data[25] = 1.0f;
  matrix_data[26] = 1.5f;
  matrix_data[27] = 2.25f;
  matrix_data[28] = 3.375f;
  matrix_data[29] = 5.0625f;
  matrix_data[30] = 1.0f;
  matrix_data[31] = -1.5f;
  matrix_data[32] = 2.25f;
  matrix_data[33] = -3.375f;
  matrix_data[34] = 5.0625f;
  matrix_data[35] = 0.0f;
  matrix_data[36] = 0.0f;
  matrix_data[37] = 0.0f;
  matrix_data[38] = 0.0f;
  matrix_data[39] = 1.0f;
}

inline void MatrixGT5x8(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 1.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 1.0f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = 1.0f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 0.0f;
  matrix_data[8] = 0.0f;
  matrix_data[9] = 0.5f;
  matrix_data[10] = -0.5f;
  matrix_data[11] = 1.0f;
  matrix_data[12] = -1.0f;
  matrix_data[13] = 1.5f;
  matrix_data[14] = -1.5f;
  matrix_data[15] = 0.0f;
  matrix_data[16] = 0.0f;
  matrix_data[17] = 0.25f;
  matrix_data[18] = 0.25f;
  matrix_data[19] = 1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = 2.25f;
  matrix_data[22] = 2.25f;
  matrix_data[23] = 0.0f;
  matrix_data[24] = 0.0f;
  matrix_data[25] = 0.125f;
  matrix_data[26] = -0.125f;
  matrix_data[27] = 1.0f;
  matrix_data[28] = -1.0f;
  matrix_data[29] = 3.375f;
  matrix_data[30] = -3.375f;
  matrix_data[31] = 0.0f;
  matrix_data[32] = 0.0f;
  matrix_data[33] = 0.0625f;
  matrix_data[34] = 0.0625f;
  matrix_data[35] = 1.0f;
  matrix_data[36] = 1.0f;
  matrix_data[37] = 5.0625f;
  matrix_data[38] = 5.0625f;
  matrix_data[39] = 1.0f;
}

inline void MatrixG8x6(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 0.0f;
  matrix_data[2] = 0.0f;
  matrix_data[3] = 0.0f;
  matrix_data[4] = 0.0f;
  matrix_data[5] = 0.0f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 0.5f;
  matrix_data[8] = 0.25f;
  matrix_data[9] = 0.125f;
  matrix_data[10] = 0.0625f;
  matrix_data[11] = 0.03125f;
  matrix_data[12] = 1.0f;
  matrix_data[13] = -0.5f;
  matrix_data[14] = 0.25f;
  matrix_data[15] = -0.125f;
  matrix_data[16] = 0.0625f;
  matrix_data[17] = -0.03125f;
  matrix_data[18] = 1.0f;
  matrix_data[19] = 1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = 1.0f;
  matrix_data[22] = 1.0f;
  matrix_data[23] = 1.0f;
  matrix_data[24] = 1.0f;
  matrix_data[25] = -1.0f;
  matrix_data[26] = 1.0f;
  matrix_data[27] = -1.0f;
  matrix_data[28] = 1.0f;
  matrix_data[29] = -1.0f;
  matrix_data[30] = 1.0f;
  matrix_data[31] = 1.5f;
  matrix_data[32] = 2.25f;
  matrix_data[33] = 3.375f;
  matrix_data[34] = 5.0625f;
  matrix_data[35] = 7.59375f;
  matrix_data[36] = 1.0f;
  matrix_data[37] = -1.5f;
  matrix_data[38] = 2.25f;
  matrix_data[39] = -3.375f;
  matrix_data[40] = 5.0625f;
  matrix_data[41] = -7.59375f;
  matrix_data[42] = 0.0f;
  matrix_data[43] = 0.0f;
  matrix_data[44] = 0.0f;
  matrix_data[45] = 0.0f;
  matrix_data[46] = 0.0f;
  matrix_data[47] = 1.0f;
}

inline void MatrixGT6x8(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 1.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 1.0f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = 1.0f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 0.0f;
  matrix_data[8] = 0.0f;
  matrix_data[9] = 0.5f;
  matrix_data[10] = -0.5f;
  matrix_data[11] = 1.0f;
  matrix_data[12] = -1.0f;
  matrix_data[13] = 1.5f;
  matrix_data[14] = -1.5f;
  matrix_data[15] = 0.0f;
  matrix_data[16] = 0.0f;
  matrix_data[17] = 0.25f;
  matrix_data[18] = 0.25f;
  matrix_data[19] = 1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = 2.25f;
  matrix_data[22] = 2.25f;
  matrix_data[23] = 0.0f;
  matrix_data[24] = 0.0f;
  matrix_data[25] = 0.125f;
  matrix_data[26] = -0.125f;
  matrix_data[27] = 1.0f;
  matrix_data[28] = -1.0f;
  matrix_data[29] = 3.375f;
  matrix_data[30] = -3.375f;
  matrix_data[31] = 0.0f;
  matrix_data[32] = 0.0f;
  matrix_data[33] = 0.0625f;
  matrix_data[34] = 0.0625f;
  matrix_data[35] = 1.0f;
  matrix_data[36] = 1.0f;
  matrix_data[37] = 5.0625f;
  matrix_data[38] = 5.0625f;
  matrix_data[39] = 0.0f;
  matrix_data[40] = 0.0;
  matrix_data[41] = 0.03125f;
  matrix_data[42] = -0.03125f;
  matrix_data[43] = 1.0f;
  matrix_data[44] = -1.0f;
  matrix_data[45] = 7.59375f;
  matrix_data[46] = -7.59375f;
  matrix_data[47] = 0.0f;
  matrix_data[48] = 1.0f;
}

inline void MatrixG8x7(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 0.0f;
  matrix_data[2] = 0.0f;
  matrix_data[3] = 0.0f;
  matrix_data[4] = 0.0f;
  matrix_data[5] = 0.0f;
  matrix_data[6] = 0.0f;
  matrix_data[7] = 1.0f;
  matrix_data[8] = 0.5f;
  matrix_data[9] = 0.25f;
  matrix_data[10] = 0.125f;
  matrix_data[11] = 0.0625f;
  matrix_data[12] = 0.03125f;
  matrix_data[13] = 0.015625f;
  matrix_data[14] = 1.0f;
  matrix_data[15] = -0.5f;
  matrix_data[16] = 0.25f;
  matrix_data[17] = -0.125f;
  matrix_data[18] = 0.0625f;
  matrix_data[19] = -0.03125f;
  matrix_data[20] = 0.015625f;
  matrix_data[21] = 1.0f;
  matrix_data[22] = 1.0f;
  matrix_data[23] = 1.0f;
  matrix_data[24] = 1.0f;
  matrix_data[25] = 1.0f;
  matrix_data[26] = 1.0f;
  matrix_data[27] = 1.0f;
  matrix_data[28] = 1.0f;
  matrix_data[29] = -1.0f;
  matrix_data[30] = 1.0f;
  matrix_data[31] = -1.0f;
  matrix_data[32] = 1.0f;
  matrix_data[33] = -1.0f;
  matrix_data[34] = 1.0f;
  matrix_data[35] = 1.0f;
  matrix_data[36] = 1.5f;
  matrix_data[37] = 2.25f;
  matrix_data[38] = 3.375f;
  matrix_data[39] = 5.0625f;
  matrix_data[40] = 7.59375f;
  matrix_data[41] = 11.390625f;
  matrix_data[42] = 1.0f;
  matrix_data[43] = -1.5f;
  matrix_data[44] = 2.25f;
  matrix_data[45] = -3.375f;
  matrix_data[46] = 5.0625f;
  matrix_data[47] = -7.59375f;
  matrix_data[48] = 11.390625f;
  matrix_data[49] = 0.0f;
  matrix_data[50] = 0.0f;
  matrix_data[51] = 0.0f;
  matrix_data[52] = 0.0f;
  matrix_data[53] = 0.0f;
  matrix_data[54] = 0.0f;
  matrix_data[55] = 1.0f;
}

inline void MatrixGT7x8(float *matrix_data) {
  matrix_data[0] = 1.0f;
  matrix_data[1] = 1.0f;
  matrix_data[2] = 1.0f;
  matrix_data[3] = 1.0f;
  matrix_data[4] = 1.0f;
  matrix_data[5] = 1.0f;
  matrix_data[6] = 1.0f;
  matrix_data[7] = 0.0f;
  matrix_data[8] = 0.0f;
  matrix_data[9] = 0.5f;
  matrix_data[10] = -0.5f;
  matrix_data[11] = 1.0f;
  matrix_data[12] = -1.0f;
  matrix_data[13] = 1.5f;
  matrix_data[14] = -1.5f;
  matrix_data[15] = 0.0f;
  matrix_data[16] = 0.0f;
  matrix_data[17] = 0.25f;
  matrix_data[18] = 0.25f;
  matrix_data[19] = 1.0f;
  matrix_data[20] = 1.0f;
  matrix_data[21] = 2.25f;
  matrix_data[22] = 2.25f;
  matrix_data[23] = 0.0f;
  matrix_data[24] = 0.0f;
  matrix_data[25] = 0.125f;
  matrix_data[26] = -0.125f;
  matrix_data[27] = 1.0f;
  matrix_data[28] = -1.0f;
  matrix_data[29] = 3.375f;
  matrix_data[30] = -3.375f;
  matrix_data[31] = 0.0f;
  matrix_data[32] = 0.0f;
  matrix_data[33] = 0.0625f;
  matrix_data[34] = 0.0625f;
  matrix_data[35] = 1.0f;
  matrix_data[36] = 1.0f;
  matrix_data[37] = 5.0625f;
  matrix_data[38] = 5.0625f;
  matrix_data[39] = 0.0f;
  matrix_data[40] = 0.0;
  matrix_data[41] = 0.03125f;
  matrix_data[42] = -0.03125f;
  matrix_data[43] = 1.0f;
  matrix_data[44] = -1.0f;
  matrix_data[45] = 7.59375f;
  matrix_data[46] = -7.59375f;
  matrix_data[47] = 0.0f;
  matrix_data[48] = 0.0f;
  matrix_data[49] = 0.015625f;
  matrix_data[50] = 0.015625f;
  matrix_data[51] = 1.0f;
  matrix_data[52] = 1.0f;
  matrix_data[53] = 11.390625f;
  matrix_data[54] = 11.390625f;
  matrix_data[55] = 1.0f;
}

inline void ChooseMatrixG(Matrix *matrix_g, Matrix *matrix_gt) {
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

inline void InputTransform4x4Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {
  //todo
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

inline void InputTransform8x8Unit(const float *src_data, float *dst_data, int src_step, int dst_step) {}

InputTransformUnitFunc GetInputTransFunc(int input_unit) {
  if (input_unit == 4) {
    return InputTransform4x4Unit;
  } else if (input_unit == 8) {
    return InputTransform8x8Unit;
  } else {
    MS_EXCEPTION(ValueError) << "Only support 4 or 8 for input unit.";
  }
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_WINOGRAD_UTILS_H_
