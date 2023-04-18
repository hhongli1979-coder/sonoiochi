/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "nnacl/int8/dynamic_quant_int8.h"
void CalculateMinMaxFp32(const float *data, int count, float *real_min, float *real_max) {
#ifndef ENABLE_ARM64
  GetMinMaxValue(data, count, real_min, real_max);
#else
  // avoid to compile optimize.
  volatile int count_4 = DOWN_ROUND(count, C4NUM);
  asm volatile(
    "mov x4, %[data]\n"          // reload data
    "mov w5, %w[count_4]\n"      // reload count
    "ld1 {v31.4s}, [x4]\n"       // min
    "ld1 {v30.4s}, [x4], #16\n"  // max
    "subs w5, w5, #4\n"
    "ble 1f\n"

    "0:\n"
    "ld1 {v0.4s}, [x4], #16\n"
    "fmin v31.4s, v31.4s, v0.4s\n"
    "fmax v30.4s, v30.4s, v0.4s\n"
    "subs w5, w5, #4\n"
    "bgt 0b\n"

    "1:\n"
    "fminv s6, v31.4s\n"
    "fmaxv s7, v30.4s\n"

    "str s6, [%[real_min]]\n"
    "str s7, [%[real_max]]\n"

    :
    : [ data ] "r"(data), [ count_4 ] "r"(count_4), [ real_min ] "r"(real_min), [ real_max ] "r"(real_max)
    : "x4", "w5", "s6", "s7", "v0", "v30", "v31");
  for (int i = count_4; i < count; ++i) {
    if (data[i] < *real_min) {
      *real_min = data[i];
    }
    if (data[i] > *real_max) {
      *real_max = data[i];
    }
  }
#endif
}

void CalculateAllChannelMinMax(const float *data, int count, float *real_min[], float *real_max[], int channel_num,
                               int prefer_axis, int dims[], int dim_size) {
  if (prefer_axis == 0) {
    int bucket_size = count / dims[prefer_axis];
    for (int i = 0; i < dims[prefer_axis]; ++i) {
      float real_min_value = 0.0f;
      float real_max_value = 0.0f;
      GetMinMaxValue(data + i * bucket_size, bucket_size, &real_min_value, &real_max_value);
      if (i < channel_num) {
        *real_min[i] = real_min_value;
        *real_max[i] = real_max_value;
      }
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      int bucket_index = GetBucketIndex(dims, dim_size, prefer_axis, i);
      if (bucket_index < channel_num) {
        *real_min[bucket_index] = (*real_min[bucket_index] < data[i]) ? *real_min[bucket_index] : data[i];
        *real_max[bucket_index] = (*real_max[bucket_index] < data[i]) ? *real_max[bucket_index] : data[i];
      }
    }
  }
}

void GetMinMaxValue(const float *data, int data_size, float *real_min, float *real_max) {
  if (data_size == 0) {
    return;
  }
  *real_min = data[0];
  *real_max = data[0];
  for (int i = 0; i < data_size; ++i) {
    if (data[i] < *real_min) {
      *real_min = data[i];
    }
    if (data[i] > *real_max) {
      *real_max = data[i];
    }
  }
}

int GetBucketIndex(int dims[], int dim_size, int prefer_axis, int data_index) {
  int stride = 1;
  int bucket_count = dims[prefer_axis];
  for (int i = prefer_axis + 1; i < dim_size; i++) {
    stride *= dims[i];
  }
  if (stride == 0 || bucket_count == 0) {
    return 0;
  }
  return (data_index / stride) % bucket_count;
}
