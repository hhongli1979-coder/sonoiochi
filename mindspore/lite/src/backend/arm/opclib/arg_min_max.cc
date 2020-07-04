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

#include <string.h>
#include <float.h>
#include "src/backend/arm/opclib/arg_min_max.h"

void GetCalcParameter(int *shape, int dims_number, int axis, int *pre_axis_count, int *axis_count,
                      int *after_axis_count) {
  *pre_axis_count = 1;
  for (int i = 0; i < axis; ++i) {
    *pre_axis_count = (*pre_axis_count) * shape[i];
  }

  *axis_count = shape[axis];

  *after_axis_count = 1;
  for (int i = axis + 1; i < dims_number; ++i) {
    *after_axis_count = (*after_axis_count) * shape[i];
  }
}

int GetAxis(int dims_size, int axis) {
  if (axis > dims_size || (axis + dims_size) < 0) {
    return -1;
  }
  axis = axis < 0 ? axis + dims_size : axis;
  return axis;
}

void ArgMax(float *input, float *output, int *shape, int dims_number, int axis, bool out_value) {
  int pre_axis_count = 1;
  int axis_count = 1;
  int after_axis_count = 1;
  GetCalcParameter(shape, dims_number, axis, &pre_axis_count, &axis_count, &after_axis_count);

  for (int i = 0; i < pre_axis_count; ++i) {
    long output_offset = i * after_axis_count; 
    long input_offset = output_offset * axis_count;

    for (int j = 0; j < after_axis_count; ++j) {
      float value = -FLT_MAX;
      float index = 0.0f;
      for (int k = 0; k < axis_count; ++k) {
        float value_tmp = input[input_offset + k * after_axis_count + j];
        if (value_tmp > value) {
          value = value_tmp;
          index = k;
        }
      }
      output[output_offset + j] = out_value ? value : index;
    }
  }
}

void ArgMin(float *input, float *output, int *shape, int dims_number, int axis, bool out_value) {
  int pre_axis_count = 1;
  int axis_count = 1;
  int after_axis_count = 1;
  GetCalcParameter(shape, dims_number, axis, &pre_axis_count, &axis_count, &after_axis_count);

  for (int i = 0; i < pre_axis_count; ++i) {
    long output_offset = i * after_axis_count; 
    long input_offset = output_offset * axis_count;

    for (int j = 0; j < after_axis_count; ++j) {
      float value = FLT_MAX;
      float index = 0.0f;
      for (int k = 0; k < axis_count; ++k) {
        float value_tmp = input[input_offset + k * after_axis_count + j];
        if (value_tmp < value) {
          value = value_tmp;
          index = k;
        }
      }
      output[output_offset + j] = out_value ? value : index;
    }
  }
}