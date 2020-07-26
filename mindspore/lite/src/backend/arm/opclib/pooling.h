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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_POOLING_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_POOLING_H_

#include "src/backend/arm/opclib/op_base.h"

struct PoolingParameter {
  OpParameter op_parameter_;
  bool global_;
  bool max_pooling_;
  bool avg_pooling_;
  bool round_ceil_;
  bool round_floor_;
  int window_w_;
  int window_h_;
  int input_w_;
  int input_h_;
  int input_batch_;
  int input_channel_;
  int output_w_;
  int output_h_;
  int output_batch_;
  int output_channel_;
  int pad_u_;
  int pad_d_;
  int pad_l_;
  int pad_r_;
  int stride_w_;
  int stride_h_;
};

void AvgPooling(const float *input_ptr, float *output_ptr, PoolingParameter *pooling_param);

void MaxPooling(const float *input_ptr, float *output_ptr, PoolingParameter *pooling_param, int* output_max_indices=NULL);

void AvgPoolingGrad(const float *input_ptr, float *output_ptr, PoolingParameter *pooling_param);
void MaxPoolingGrad(const float *dy, const int *indices_ptr, float *output_ptr, PoolingParameter *pooling_param);

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_POOLING_H_
