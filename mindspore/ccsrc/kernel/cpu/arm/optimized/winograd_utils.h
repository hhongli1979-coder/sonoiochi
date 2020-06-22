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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPTIMIZED_WINOGRAD_UTILS_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPTIMIZED_WINOGRAD_UTILS_H_

#ifdef ENABLE_ARM
#include <arm_neon.h>
#endif
#include "kernel/cpu/arm/optimized/matrix_table.h"
#include "kernel/cpu/cpu_kernel.h"
#include "kernel/cpu/arm/common/convolution_common.h"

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

Matrix *TransformMatrixGenerator(int m, int k);

// Chinese Remainder Theorem interp: 0.5
void ChooseMatrixG(Matrix *matrix_g, Matrix *matrix_gt);

void MatrixMultiply(const float *matrix_a, const float *matrix_b, float *matrix_c, int m, int k, int n, bool row);

void InputTransform4x4Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void InputTransform8x8Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform4x2Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform4x3Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform8x2Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform8x3Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform8x4Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform8x5Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform8x6Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

void OutputTransform8x7Unit(const float *src_data, float *dst_data, int src_step, int dst_step);

int SelectOutputUnit(ConvParameter *conv_param);

InputTransformUnitFunc GetInputTransFunc(int input_unit);

OutputTransformUnitFunc GetOutputTransFunc(int input_unit, int output_unit);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPTIMIZED_WINOGRAD_UTILS_H_
