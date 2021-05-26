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

#include "nnacl/fp32/softmax_fp32.h"
#include <math.h>
#include <float.h>
#include "nnacl/fp32/exp_fp32.h"

void SoftMaxSimple(const float *input_ptr, float *output_ptr, float *sum_data, int outter_size, int size) {
  for (int i = 0; i < outter_size; i++) {
    int outter_offset = i * size;
    int sum_outter_offset = i;
    int inner_offset = outter_offset;
    float max_data = input_ptr[inner_offset];
    for (int j = 0; j < size; j++) {
      int axis_offset = inner_offset + j;
      max_data = max_data > input_ptr[axis_offset] ? max_data : input_ptr[axis_offset];
    }
    for (int j = 0; j < size; j++) {
      int axis_offset = inner_offset + j;
      output_ptr[axis_offset] = exp(input_ptr[axis_offset] - max_data);
    }
    float _sum_data = 0;
    for (int j = 0; j < size; j++) {
      int axis_offset = inner_offset + j;
      _sum_data += output_ptr[axis_offset];
    }
    sum_data[sum_outter_offset] = _sum_data;
  }
  for (int i = 0; i < outter_size; i++) {
    int outter_offset = i * size;
    int sum_outter_offset = i;
    for (int j = 0; j < size; j++) {
      int axis_offset = outter_offset + j;
      int inner_offset = axis_offset;
      output_ptr[inner_offset] = output_ptr[inner_offset] / sum_data[sum_outter_offset];
    }
  }
}

// output = exp(input) / reduce_sum(exp(input), axis)
void SoftMaxP1(const float *input_ptr, float *output_ptr, float *sum_data, int start, int count, int length,
               int inner_size) {
  for (int i = start; i < start + count; i++) {
    int outter_offset = i * length * inner_size;
    int sum_outter_offset = i * inner_size;
    for (int k = 0; k < inner_size; k++) {
      int inner_offset = outter_offset + k;
      float max_data = input_ptr[inner_offset];
      for (int j = 0; j < length; j++) {
        int axis_offset = inner_offset + j * inner_size;
        max_data = max_data > input_ptr[axis_offset] ? max_data : input_ptr[axis_offset];
      }
      for (int j = 0; j < length; j++) {
        int axis_offset = inner_offset + j * inner_size;
        output_ptr[axis_offset] = exp(input_ptr[axis_offset] - max_data);
      }
      float _sum_data = 0;
      for (int j = 0; j < length; j++) {
        int axis_offset = inner_offset + j * inner_size;
        _sum_data += output_ptr[axis_offset];
      }
      sum_data[k + sum_outter_offset] = _sum_data;
    }
  }
}

void SoftMaxP2(const float *input_ptr, float *output_ptr, float *sum_data, int start, int count, int length,
               int inner_size) {
  for (int i = start; i < start + count; i++) {
    int outter_offset = i * length * inner_size;
    int sum_outter_offset = i * inner_size;
    for (int j = 0; j < length; j++) {
      int axis_offset = outter_offset + j * inner_size;
      for (int k = 0; k < inner_size; k++) {
        int inner_offset = axis_offset + k;
        output_ptr[inner_offset] = output_ptr[inner_offset] / sum_data[k + sum_outter_offset];
      }
    }
  }
}
