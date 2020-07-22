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

#include "src/backend/arm/opclib/concat.h"
#include <string.h>

void Concat(float **input, int input_num, int axis, int **inputs_output_shape, size_t shape_size, float *output) {
  int before_axis_size = 1;
  for (int i = 0; i < axis; ++i) {
    before_axis_size *= inputs_output_shape[0][i];
  }
  // sizeof float
  int after_axis_size = 4;
  for (size_t i = axis + 1; i < shape_size; ++i) {
    after_axis_size *= inputs_output_shape[0][i];
  }
  int axis_offset = 0;
  uint8_t *dst_base = (uint8_t *)output;
  long output_stride = after_axis_size * inputs_output_shape[input_num][axis];
  for (int i = 0; i < input_num; ++i) {
    uint8_t *src_base = (uint8_t *)(input[i]);
    long input_stride = after_axis_size * inputs_output_shape[i][axis];
    for (int j = 0; j < before_axis_size; ++j) {
      uint8_t *src = src_base + j * input_stride;
      uint8_t *dst = dst_base + j * output_stride + axis_offset * after_axis_size;
      memcpy(dst, src, input_stride);
    }
    axis_offset += inputs_output_shape[i][axis];
  }
}

void Concat(int8_t **inputs, int8_t *output_ptr, QuantConcatParam *quant_concat_parm, int axis) {
  float output_scale = quant_concat_parm->output_scale_;
  float output_inverse_scale = 1.f / output_scale;
  int input_num = quant_concat_parm->input_num_;
  int *output_shape = quant_concat_parm->output_shape_;
  int output_dim = quant_concat_parm->output_dim_;
  float *input_scale = quant_concat_parm->inputs_scale_;
  int *input_zp = quant_concat_parm->inputs_zp_;
  int output_zp = quant_concat_parm->output_zp_;

  int before_axis_size = 1;
  for (int i = 0; i < axis; i++) {
    before_axis_size *= output_shape[i];
  }

  int after_axis_size = 1;
  for (size_t i = axis + 1; i < output_dim; i++) {
    after_axis_size *= output_shape[i];
  }

  for (int k = 0; k < before_axis_size; k++) {
    for (int i = 0; i < input_num; i++) {
      int *input_shape = quant_concat_parm->input_shapes_[i];
      int copy_size = input_shape[axis] * after_axis_size;
      int8_t *input_ptr = inputs[i] + k * copy_size;
      if (input_scale[i] == output_scale && input_zp[i] == output_zp) {
        memcpy(output_ptr, input_ptr, copy_size);
      } else {
        float scale = input_scale[i] * output_inverse_scale;
        float bias = -input_zp[i] * scale;
        for (int j = 0; j < copy_size; j++) {
          int32_t output_tmp = round(input_ptr[j] * scale + bias) + output_zp;
          if (output_tmp > 127) {
            output_ptr[j] = 127;
          } else if (output_tmp < -128) {
            output_ptr[j] = -128;
          } else {
            output_ptr[j] = (int8_t)output_tmp;
          }
        }
      }
      output_ptr += copy_size;
    }
  }
}
