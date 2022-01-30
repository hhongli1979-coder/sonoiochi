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

#include <float.h>
#include "nnacl/fp16/reduce_fp16.h"
#include "nnacl/errorcode.h"
#include "nnacl/intrinsics/ms_simd_instructions_fp16.h"

#define SIMD_ELEMENTT_NUM 8
int ReduceMeanCalcFp16(const int inner_size, const int axis_size, const float16_t *src_data, float16_t *dst_data,
                       int count) {
  if (src_data == NULL || dst_data == NULL || axis_size == 0) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  float16x8_t axis_dim = vdupq_n_f16(axis_size);
  int c64 = (count / C64NUM) * C64NUM;
  for (; i < c64; i += C64NUM) {
    float16_t *outer_dst = dst_data + i;
    MS_SET1_128X8_F16(sum, 0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float16_t *in_ptr = src_data + j * inner_size + i;
      MS_LOAD128X8_F16(in, in_ptr, SIMD_ELEMENTT_NUM);
      MS_ADD128X8_F16(sum, in, sum);
    }
    MS_DIV_S128X8_F16(sum, axis_dim, sum);
    STORE128X8_F16(outer_dst, SIMD_ELEMENTT_NUM, sum);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float16_t sum = 0.f;
    for (int j = 0; j < axis_size; ++j) {
      sum += src_data[j * inner_size + i];
    }
    dst_data[i] = (sum / axis_size);
  }

  return NNACL_OK;
}

int ReduceMeanFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                   int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (axis_size == 0) {
    return NNACL_ERR;
  }

  /*
  if (outer_size == 1) {
    int stride = UP_DIV(inner_size, thread_num);
    int count = MSMIN(stride, inner_size - stride * tid);
    const float16_t *outer_src = src_data + tid * stride;
    float16_t *outer_dst = dst_data + tid * stride;
    return ReduceMeanCalcFp16(inner_size, axis_size, outer_src, outer_dst, count);
  }

  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float tmp = 0.0;
      for (i = 0; i < axis_size; i++) {
        tmp += inner_src[i * inner_size];
      }
      *inner_dst = (float16_t)(tmp / axis_size);
    }
  }*/
  int inter = outer_size / thread_num;
  for (int i = tid * inter; i < (tid + 1) * inter; ++i) {
    const float16_t *outer_src = src_data + i * axis_size * inner_size;
    float16_t *outer_dst = dst_data + i * inner_size;

    ReduceMeanCalcFp16(inner_size, axis_size, outer_src, outer_dst, inner_size);

    //    int j = 0;
    //    for (; j < inner_size; ++j) {
    //      const float16_t *inner_src = outer_src + k;
    //      float16_t *inner_dst = outer_dst + k;
    //      float tmp = 0.0;
    //      for (int k = 0; k < axis_size; k++) {
    //        tmp += inner_src[k * inner_size];
    //      }
    //      *inner_dst = (float16_t)(tmp / axis_size);
    //    }
  }

  // opt outer_size == 1
  int stride = UP_DIV(inner_size, thread_num);
  int count = MSMIN(stride, inner_size - stride * tid);
  for (int i = inter * thread_num; i < outer_size; ++i) {
    const float16_t *outer_src = src_data + i * axis_size * inner_size + tid * stride;
    float16_t *outer_dst = dst_data + i * inner_size + tid * stride;

    ReduceMeanCalcFp16(inner_size, axis_size, outer_src, outer_dst, count);

    //    int j = 0;
    //    for (; j < count; ++j) {
    //      const float16_t *inner_src = outer_src + k;
    //      float16_t *inner_dst = outer_dst + k;
    //      float tmp = 0.0;
    //      for (int k = 0; k < axis_size; k++) {
    //        tmp += inner_src[k * inner_size];
    //      }
    //      *inner_dst = (float16_t)(tmp / axis_size);
    //    }
  }
  return NNACL_OK;
}

int ReduceMaxFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                  int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float tmp = -FLT_MAX;
      for (i = 0; i < axis_size; i++) {
        tmp = tmp > inner_src[i * inner_size] ? tmp : inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int ReduceMinFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                  int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (thread_num == 0) {
    return NNACL_PARAM_INVALID;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float16_t tmp = 65504;  // fp16 max value
      for (i = 0; i < axis_size; i++) {
        tmp = tmp < inner_src[i * inner_size] ? tmp : inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int ReduceProdFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                   int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (thread_num == 0) {
    return NNACL_PARAM_INVALID;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float16_t tmp = 1.0f;
      for (i = 0; i < axis_size; i++) {
        tmp *= inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int ReduceSumFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                  int tid, int thread_num) {
  int stride = UP_DIV(outer_size, thread_num);
  int start = stride * tid;
  int end = MSMIN(outer_size, start + stride);
  int num = end - start;
#ifdef ENABLE_NEON
  int block_c8 = inner_size - inner_size % C8NUM;
#endif

  int src_stride = axis_size * inner_size;
  src_data += start * src_stride;
  dst_data += start * inner_size;

  for (int i = 0; i < num; i++, src_data += src_stride, dst_data += inner_size) {
    int j = 0;
#ifdef ENABLE_NEON
    for (; j < block_c8; j += C8NUM) {
      const float16_t *inner_src = src_data + j;
      float16_t *inner_dst = dst_data + j;
      float16x8_t tmp = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int k = 0; k < axis_size; k++) {
        tmp = vaddq_f16(tmp, vld1q_f16(inner_src + k * inner_size));
      }
      vst1q_f16(inner_dst, tmp);
    }
#endif
    for (; j < inner_size; j++) {
      const float16_t *inner_src = src_data + j;
      float16_t *inner_dst = dst_data + j;
      float tmp = 0.0f;
      for (int k = 0; k < axis_size; k++) {
        tmp += inner_src[k * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}
