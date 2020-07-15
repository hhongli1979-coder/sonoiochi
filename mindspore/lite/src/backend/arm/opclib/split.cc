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

#include "src/backend/arm/opclib/opclib.h"

int DoSplit(float *in_data, float **out_data, int *input_shape, SplitParameter *split_param) {
  if (in_data == nullptr || out_data == nullptr) {
    return -1;
  }
  int num_split = split_param->num_split_;
  int *split_sizes = split_param->split_sizes_;
  int *strides = split_param->strides_;
  int split_dim = split_param->split_dim_;
  int n_dims = split_param->n_dims_;
  int in_stride = strides[split_dim];

  int *output_strides = new (std::nothrow) int[num_split];
  if (output_strides == nullptr) {
    return -1;
  }
  int *output_strides_byte = new (std::nothrow) int[num_split];
  if (output_strides_byte == nullptr) {
    return -1;
  }
  int size_float = (int)sizeof(float);
  for (int i = 0; i < num_split; i++) {
    output_strides[i] = split_sizes[i] * in_stride;
    output_strides_byte[i] = output_strides[i] * size_float;
  }
  int split_count = strides[0] * input_shape[0] / (input_shape[split_dim] * strides[split_dim]);

  float *src = in_data;
  float *dst = nullptr;
  for (int i = 0; i < split_count; i++) {
    for (int j = 0; j < num_split; j++) {
      dst = out_data[j] + output_strides[j] * i;
      memcpy(dst, src, output_strides_byte[j]);
      src += output_strides[j];
    }
  }
  delete[] output_strides;
  delete[] output_strides_byte;
  return 0;
}