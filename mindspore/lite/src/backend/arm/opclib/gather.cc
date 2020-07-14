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

#include "src/backend/arm/opclib/gather.h"
#include <string.h>

inline int Stride(int *shape, int rank, int index) {
  int i, stride = 1;
  for (i = index + 1; i < rank; ++i) {
    stride *= shape[i];
  }
  return stride;
}

void GatherAxis0(float *input, int *in_shape, int in_rank, int *indices, int indices_element_size, float *output,
                 int axis, int inner_stride) {
  int i;
  int first_dim_stride = Stride(in_shape, in_rank, 0);
  for (i = 0; i < indices_element_size; ++i) {
    int input_stride = indices[i] * first_dim_stride;
    int out_stride = i * inner_stride;
    memcpy(output + out_stride, input + input_stride, inner_stride * sizeof(float));
  }
}

void GatherAxis1(float *input, int *in_shape, int in_rank, int *indices, int indices_element_size, float *output,
                 int axis, int inner_stride) {
  int i, j;
  int first_dim_stride = Stride(in_shape, in_rank, 0);
  int second_dim_stride = Stride(in_shape, in_rank, 1);
  int out_num = 0;
  for (i = 0; i < in_shape[0]; ++i) {
    for (j = 0; j < indices_element_size; ++j) {
      int input_stride = i * first_dim_stride + indices[j] * second_dim_stride;
      memcpy(output + out_num * inner_stride, input + input_stride, inner_stride * sizeof(float));
      out_num++;
    }
  }
}

void GatherAxis2(float *input, int *in_shape, int in_rank, int *indices, int indices_element_size, float *output,
                 int axis, int inner_stride) {
  int i, j, k;
  int first_dim_stride = Stride(in_shape, in_rank, 0);
  int second_dim_stride = Stride(in_shape, in_rank, 1);
  int out_num = 0;
  for (i = 0; i < in_shape[0]; ++i) {
    for (j = 0; j < in_shape[1]; ++j) {
      for (k = 0; k < indices_element_size; ++k) {
        int input_stride = i * first_dim_stride + j * second_dim_stride + indices[k] * inner_stride;
        memcpy(output + out_num * inner_stride, input + input_stride, inner_stride * sizeof(float));
        out_num++;
      }
    }
  }
}

void GatherAxis3(float *input, int *in_shape, int in_rank, int *indices, int indices_element_size, float *output,
                 int axis, int inner_stride) {
  int i, j, k, m;
  int first_dim_stride = Stride(in_shape, in_rank, 0);
  int second_dim_stride = Stride(in_shape, in_rank, 1);
  int third_dim_stride = Stride(in_shape, in_rank, 2);
  int out_num = 0;
  for (i = 0; i < in_shape[0]; ++i) {
    for (j = 0; j < in_shape[1]; ++j) {
      for (k = 0; k < in_shape[2]; ++k) {
        for (m = 0; m < indices_element_size; ++m) {
          int input_stride =
            i * first_dim_stride + j * second_dim_stride + k * third_dim_stride + indices[m] * inner_stride;
          memcpy(output + out_num * inner_stride, input + input_stride, inner_stride * sizeof(float));
          out_num++;
        }
      }
    }
  }
}
int Gather(float *input, int *in_shape, int in_rank, int *indices, int indices_element_size, float *output, int axis) {
  int i;
  int inner_stride = 1;
  for (i = axis + 1; i < in_rank; ++i) {
    inner_stride *= in_shape[i];
  }

  switch (axis) {
    case 0:
      GatherAxis0(input,in_shape,in_rank,indices,indices_element_size,output,axis,inner_stride);
      break;
    case 1:
      GatherAxis1(input,in_shape,in_rank,indices,indices_element_size,output,axis,inner_stride);
      break;
    case 2:
      GatherAxis2(input,in_shape,in_rank,indices,indices_element_size,output,axis,inner_stride);
      break;
    case 3:
      GatherAxis3(input,in_shape,in_rank,indices,indices_element_size,output,axis,inner_stride);
      break;
    default:
      return -1;
      break;
  }
  return 0;
}
