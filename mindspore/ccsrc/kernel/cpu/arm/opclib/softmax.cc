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

#include "kernel/cpu/arm/opclib/opclib.h"
#include <cmath>

namespace mindspore::kernel {
// output = exp(input) / reduce_sum(exp(input), axis)
void Softmax(float *input_ptr, float *output_ptr, SoftmaxParameter *parameter) {
  int32_t axis = parameter->axis_;
  int n_dim = parameter->n_dim_;
  int ele_size = parameter->element_size_;
  int *input_shape = parameter->input_shape_;

  float *exp_data = (float *)malloc(ele_size * sizeof(float));
  for (int i = 0; i < ele_size; i++) {
    exp_data[i] = exp(input_ptr[i]);
  }
  int inner_size = 1, outter_size = 1;
  for (int i = 0; i < axis; i++) {
    outter_size *= input_shape[i];
  }
  for (int i = axis + 1; i < n_dim; i++) {
    inner_size *= input_shape[i];
  }

  for (int i = 0; i < outter_size; i++) {
    int in_outter_offset = i * inner_size * input_shape[axis];
    for (int j = 0; j < inner_size; j++) {
      int in_inner_offset = in_outter_offset + j;
      float reduce_sum = 0;
      for (int k = 0; k < input_shape[axis]; k++) {
        int in_reduce_axis_offset = in_inner_offset + k * inner_size;
        reduce_sum += *(input_ptr + in_reduce_axis_offset);
      }
      for (int k = 0; k < input_shape[axis]; k++) {
        int out_reduce_axis_offset = in_inner_offset + k * inner_size;
        *(output_ptr + out_reduce_axis_offset) = reduce_sum;
      }
    }
  }

  for (int i = 0; i < ele_size; i++) {
    output_ptr[i] /= exp_data[i];
  }

  free(exp_data);
}
}  // namespace mindspore::kernel