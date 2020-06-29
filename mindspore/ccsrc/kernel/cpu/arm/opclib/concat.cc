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

namespace mindspore::kernel {
void Concat(float **inputs, float *output_ptr, int input_num, int **input_shapes, int axis, const int *out_shape) {
  int out_concat_shape = out_shape[axis];
  int outter_size = 1, inner_size = 1;
  int output_dims = sizeof(*out_shape) / sizeof(int);
  for (int i = 0; i < axis; i++) {
    outter_size *= out_shape[i];
  }
  for (int j = axis + 1; j < output_dims; j++) {
    inner_size *= out_shape[j];
  }

  for (int j = 0; j < input_num; j++) {
    int in_concat_shape = input_shapes[j][axis];
    int in_copy_size = in_concat_shape * inner_size;
    int dst_num_offset = j * in_copy_size;
    for (int i = 0; i < outter_size; i++) {
      int dst_outter_offset = i * out_concat_shape * inner_size;
      int src_outter_offset = i * in_copy_size;
      float *src = inputs[j] + src_outter_offset;
      float *dst = output_ptr + dst_outter_offset + dst_num_offset;
      memcpy(dst, src, in_copy_size * sizeof(float));
    }
  }
}

void Concat(uint8_t **inputs, uint8_t *output_ptr, QuantConcatParam *quant_concat_parm) {
  float output_inverse_scale = 1.f / quant_concat_parm->output_scale_;
  int input_num = quant_concat_parm->input_num_;
  for (int i = 0; i < input_num; i++) {
  }
}
}  // namespace mindspore::kernel