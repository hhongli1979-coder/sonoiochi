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

#include "nnacl/fp32/reduce_fp32.h"
#include <float.h>
#include "nnacl/errorcode.h"
#include "nnacl/common_func.h"

#ifdef ENABLE_NNACL_INFER_SHAPE
#include "nnacl/reduce_parameter.h"
#endif

// 32 bits, block_size : (512/256/128/32), block_num : (16/8/4/1)
#define ReduceCoreCalc(block_size, block_num, op_name, op_type, outer_src, outer_dst, k)      \
  for (int block_max_size = inner_size - block_num + 1; k < block_max_size; k += block_num) { \
    const op_type *inner_src = outer_src + k;                                                 \
    op_type *inner_dst = outer_dst + k;                                                       \
    op_name##PreDeal(block_size, block_num);                                                  \
    for (int i = 0; i < axis_size; i++) {                                                     \
      op_name##MidCalc(block_size, block_num);                                                \
    }                                                                                         \
    op_name##PostDeal(block_size, block_num);                                                 \
  }

#define RegReduceOp(op_name, op_type)                                                                             \
  int op_name(int outer_size, int inner_size, int axis_size, const op_type *src_data, op_type *dst_data, int tid, \
              int thread_num) {                                                                                   \
    MS_CHECK_TRUE_RET(src_data != NULL && dst_data != NULL, NNACL_NULL_PTR);                                      \
    MS_CHECK_TRUE_RET(thread_num > 0, NNACL_PARAM_INVALID);                                                       \
    for (int j = tid; j < outer_size; j += thread_num) {                                                          \
      const op_type *outer_src = src_data + j * axis_size * inner_size;                                           \
      op_type *outer_dst = dst_data + j * inner_size;                                                             \
      int k = 0;                                                                                                  \
      MS_SIMD_RUN(ReduceCoreCalc, op_name, op_type, outer_src, outer_dst, k);                                     \
    }                                                                                                             \
    return NNACL_OK;                                                                                              \
  }

// ReduceSum
// (c style) ReduceSumPreDeal : float tmp = 0;
#define ReduceSumPreDeal(block_size, block_num) MS_FLOAT_32xN(block_num) tmp = MS_MOVN_F32(block_size, 0);
// (c style) ReduceSumMidCalc : tmp = tmp + *(inner_src + i * inner_size);
#define ReduceSumMidCalc(block_size, block_num) \
  tmp = MS_ADD_F32(block_size, tmp, MS_LD_F32(block_size, inner_src + i * inner_size));
// (c style) ReduceSumPostDeal : *inner_dst = tmp;
#define ReduceSumPostDeal(block_size, block_num) MS_ST_F32(block_size, inner_dst, tmp);
RegReduceOp(ReduceSum, float);

// ReduceMean
// (c style) ReduceMeanPreDeal : int tmp = 0;
#define ReduceMeanPreDeal(block_size, block_num) MS_FLOAT_32xN(block_num) tmp = MS_MOVN_F32(block_size, 0);
// (c style) ReduceMeanMidCalc : tmp = tmp + *(inner_src + i * inner_size);
#define ReduceMeanMidCalc(block_size, block_num) \
  tmp = MS_ADD_F32(block_size, tmp, MS_LD_F32(block_size, inner_src + i * inner_size));
// (c style) ReduceMeanPostDeal : *inner_dst = tmp / axis_size;
#define ReduceMeanPostDeal(block_size, block_num) \
  MS_ST_F32(block_size, inner_dst, MS_DIV_N_F32(block_size, tmp, axis_size));
RegReduceOp(ReduceMean, float);

// ReduceMin
// (c style) ReduceMinPreDeal : float tmp = FLT_MAX;
#define ReduceMinPreDeal(block_size, block_num) MS_FLOAT_32xN(block_num) tmp = MS_MOVN_F32(block_size, FLT_MAX);
// (c style) ReduceMinMidCalc : tmp = fminf(tmp, *(inner_src + i * inner_size));
#define ReduceMinMidCalc(block_size, block_num) \
  tmp = MS_MIN_F32(block_size, tmp, MS_LD_F32(block_size, inner_src + i * inner_size));
// (c style) ReduceMinPostDeal : *inner_dst = tmp;
#define ReduceMinPostDeal(block_size, block_num) MS_ST_F32(block_size, inner_dst, tmp);
RegReduceOp(ReduceMin, float);

// ReduceMax
// (c style) ReduceMaxPreDeal : float tmp = FLT_MIN;
#define ReduceMaxPreDeal(block_size, block_num) MS_FLOAT_32xN(block_num) tmp = MS_MOVN_F32(block_size, FLT_MIN);
// (c style) ReduceMaxMidCalc : tmp = fmaxf(tmp, *(inner_src + i * inner_size));
#define ReduceMaxMidCalc(block_size, block_num) \
  tmp = MS_MAX_F32(block_size, tmp, MS_LD_F32(block_size, inner_src + i * inner_size));
// (c style) ReduceMaxPostDeal : *inner_dst = tmp;
#define ReduceMaxPostDeal(block_size, block_num) MS_ST_F32(block_size, inner_dst, tmp);
RegReduceOp(ReduceMax, float);

// ReduceProd
// (c style) ReduceProdPreDeal : float tmp = 1.0f;
#define ReduceProdPreDeal(block_size, block_num) MS_FLOAT_32xN(block_num) tmp = MS_MOVN_F32(block_size, 1.0f);
// (c style) ReduceProdMidCalc : tmp = tmp * (*(inner_src + i * inner_size));
#define ReduceProdMidCalc(block_size, block_num) \
  tmp = MS_MUL_F32(block_size, tmp, MS_LD_F32(block_size, inner_src + i * inner_size));
// (c style) ReduceProdPostDeal : *inner_dst = tmp;
#define ReduceProdPostDeal(block_size, block_num) MS_ST_F32(block_size, inner_dst, tmp);
RegReduceOp(ReduceProd, float);

// ReduceSumSquare
// (c style) ReduceSumSquarePreDeal : float tmp = 0;
#define ReduceSumSquarePreDeal(block_size, block_num) MS_FLOAT_32xN(block_num) tmp = MS_MOVN_F32(block_size, 0);
// (c style) ReduceSumSquareMidCalc : float val = *(inner_src + i * inner_size); tmp = tmp + val * val;
#define ReduceSumSquareMidCalc(block_size, block_num) \
  tmp = MS_ADD_F32(block_size, tmp, MS_MUL_SQUARE_F32(block_size, MS_LD_F32(block_size, inner_src + i * inner_size)));
// (c style) ReduceSumSquarePostDeal : *inner_dst = tmp;
#define ReduceSumSquarePostDeal(block_size, block_num) MS_ST_F32(block_size, inner_dst, tmp);
RegReduceOp(ReduceSumSquare, float);

// IntReduceSum
// (c style) IntReduceSumPreDeal : int tmp = 0;
#define IntReduceSumPreDeal(block_size, block_num) MS_INT_32xN(block_num) tmp = MS_MOVN_EPI32(block_size, 0);
// (c style) IntReduceSumMidCalc : tmp = tmp + *(inner_src + i * inner_size);
#define IntReduceSumMidCalc(block_size, block_num) \
  tmp = MS_ADD_EPI32(block_size, tmp, MS_LD_EPI32(block_size, inner_src + i * inner_size));
// (c style) IntReduceSumPostDeal : *inner_dst = tmp;
#define IntReduceSumPostDeal(block_size, block_num) MS_ST_EPI32(block_size, inner_dst, tmp);
RegReduceOp(IntReduceSum, int);

// IntReduceMean
// (c style) IntReduceSumPreDeal : int tmp = 0;
#define IntReduceMeanPreDeal(block_size, block_num) MS_INT_32xN(block_num) tmp = MS_MOVN_EPI32(block_size, 0);
// (c style) IntReduceSumMidCalc : tmp = tmp + *(inner_src + i * inner_size);
#define IntReduceMeanMidCalc(block_size, block_num) \
  tmp = MS_ADD_EPI32(block_size, tmp, MS_LD_EPI32(block_size, inner_src + i * inner_size));
// (c style) IntReduceSumPostDeal : *inner_dst = tmp / axis_size;
#define IntReduceMeanPostDeal(block_size, block_num) \
  MS_ST_EPI32(block_size, inner_dst, MS_DIV_N_EPI32(block_size, tmp, axis_size));
RegReduceOp(IntReduceMean, int);

// IntReduceMin
// (c style) IntReduceMinPreDeal : int tmp = INT32_MAX;
#define IntReduceMinPreDeal(block_size, block_num) MS_INT_32xN(block_num) tmp = MS_MOVN_EPI32(block_size, INT32_MAX);
// (c style) IntReduceMinMidCalc : tmp = fminf(tmp, *(inner_src + i * inner_size));
#define IntReduceMinMidCalc(block_size, block_num) \
  tmp = MS_MIN_EPI32(block_size, tmp, MS_LD_EPI32(block_size, inner_src + i * inner_size));
// (c style) IntReduceMinPostDeal : *inner_dst = tmp;
#define IntReduceMinPostDeal(block_size, block_num) MS_ST_EPI32(block_size, inner_dst, tmp);
RegReduceOp(IntReduceMin, int);

// IntReduceMax
// (c style) IntReduceMinPreDeal : int tmp = INT32_MIN;
#define IntReduceMaxPreDeal(block_size, block_num) MS_INT_32xN(block_num) tmp = MS_MOVN_EPI32(block_size, INT32_MIN);
// (c style) IntReduceMinMidCalc : tmp = fmax+f(tmp, *(inner_src + i * inner_size));
#define IntReduceMaxMidCalc(block_size, block_num) \
  tmp = MS_MAX_EPI32(block_size, tmp, MS_LD_EPI32(block_size, inner_src + i * inner_size));
// (c style) IntReduceMinPostDeal : *inner_dst = tmp;
#define IntReduceMaxPostDeal(block_size, block_num) MS_ST_EPI32(block_size, inner_dst, tmp);
RegReduceOp(IntReduceMax, int);

int ReduceAll(int outer_size, int inner_size, int axis_size, const bool *src_data, bool *dst_data, int tid,
              int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (thread_num == 0) {
    return NNACL_PARAM_INVALID;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const bool *outer_src = src_data + j * axis_size * inner_size;
    bool *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const bool *inner_src = outer_src + k;
      bool *inner_dst = outer_dst + k;
      bool tmp = true;
      for (i = 0; i < axis_size; i++) {
        tmp = tmp && inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int IntReduceProd(int outer_size, int inner_size, int axis_size, const int *src_data, int *dst_data, int tid,
                  int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (thread_num == 0) {
    return NNACL_PARAM_INVALID;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const int *outer_src = src_data + j * axis_size * inner_size;
    int *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const int *inner_src = outer_src + k;
      int *inner_dst = outer_dst + k;
      int tmp = 1;
      for (i = 0; i < axis_size; i++) {
        if (isMulOverflow(tmp, inner_src[i * inner_size])) {
          return NNACL_ERRCODE_MUL_OVERFLOW;
        }
        tmp *= inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

#ifdef ENABLE_NNACL_INFER_SHAPE
int ReduceInferShape(int **in_shape, size_t *dim_size, int *out_shape, int *in_format, int *out_format,
                     int *in_datatype, int *out_datatype, OpParameter *param) {
  *out_format = in_format[0];
  *out_datatype = in_datatype[0];
  ReduceParameter *reduce_parameter = (ReduceParameter *)param;
  bool keep_dims = reduce_parameter->keep_dims_;
  int num_axes = reduce_parameter->num_axes_;
  int *in_shape0 = in_shape[0];
  int rank = dim_size[0];
  MS_CHECK_TRUE_RET(rank > 0 && rank <= REDUCE_MAX_AXES_NUM, NNACL_PARAM_INVALID);
  int axes[REDUCE_MAX_AXES_NUM];
  int actual_axes_num = num_axes;
  for (int i = 0; i < num_axes; ++i) {
    MS_CHECK_TRUE_RET(reduce_parameter->axes_[i] >= -rank && reduce_parameter->axes_[i] < rank, NNACL_PARAM_INVALID);
    if (reduce_parameter->axes_[i] < 0) {
      axes[i] = reduce_parameter->axes_[i] + rank;
    } else {
      axes[i] = reduce_parameter->axes_[i];
    }
  }
  if (reduce_parameter->reduce_to_end_) {
    MS_CHECK_TRUE_RET(num_axes == 1, NNACL_PARAM_INVALID);
    int begin_axis = axes[0];
    num_axes = rank - begin_axis;
    for (int i = begin_axis + 1; i < rank; ++i) {
      axes[actual_axes_num++] = i;
    }
  }
  if (num_axes == 0) {
    int j = 0;
    for (int i = 0; i < rank; ++i) {
      axes[i] = i;
      if (keep_dims) {
        out_shape[j++] = 1;
      }
    }
    reduce_parameter->num_axes_ = rank;
    for (int i = 0; i < rank; ++i) {
      reduce_parameter->axes_[i] = axes[i];
    }
    return NNACL_OK;
  }
  // reduce on selected axes
  int j = 0;
  for (int i = 0; i < rank; ++i) {
    bool reduce_axis = false;
    for (int idx = 0; idx < num_axes; ++idx) {
      if (axes[idx] == i) {
        reduce_axis = true;
        break;
      }
    }
    if (reduce_axis) {
      if (keep_dims) {
        out_shape[j++] = 1;
      }
    } else {
      out_shape[j++] = in_shape0[i];
    }
  }
  reduce_parameter->num_axes_ = num_axes;
  for (int i = 0; i < num_axes; ++i) {
    reduce_parameter->axes_[i] = axes[i];
  }
  return NNACL_OK;
}
#endif

// [A, B] -> [B]
// col_size : start -> end for parallel
int ReduceSumDim2Axis0(size_t col_size, size_t col_len, size_t row_len, const float *src_data, float *dst_data) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
#ifdef ENABLE_AVX
  size_t block_mod = col_size % C8NUM;
  size_t block_c8 = col_size - block_mod;
#endif
  size_t k = 0;
#ifdef ENABLE_AVX
  for (; k < block_c8; k += C8NUM) {
    MS_FLOAT32X8 tmp = {0, 0, 0, 0, 0, 0, 0, 0};
    const float *inner_src = src_data + k;
    float *inner_dst = dst_data + k;
    for (size_t i = 0; i < row_len; ++i) {
      tmp = MS_ADD256_F32(tmp, MS_LD256_F32(inner_src + i * col_len));
    }
    MS_ST256_F32(inner_dst, tmp);
  }
#endif
  for (; k < col_size; k++) {
    const float *inner_src = src_data + k;
    float *inner_dst = dst_data + k;
    float tmp = 0.0f;
    for (size_t i = 0; i < row_len; i++) {
      tmp += inner_src[i * col_len];
    }
    *inner_dst = tmp;
  }
  return NNACL_OK;
}

// [A, B] -> [A]
int ReduceSumDim2Axis1(size_t col_len, const float *src_data, float *dst_data) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  size_t k = 0;
  float tmp = 0;
#ifdef ENABLE_AVX
  size_t block_mod = col_len % C8NUM;
  size_t block_c8 = col_len - block_mod;
  float tmp_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  MS_FLOAT32X8 tmp_arr_8 = MS_MOV256_F32(tmp_arr[0]);
  for (; k < block_c8; k += C8NUM) {
    MS_FLOAT32X8 src_in = MS_LD256_F32(src_data + k);
    tmp_arr_8 = MS_ADD256_F32(tmp_arr_8, src_in);
  }
  MS_ST256_F32(tmp_arr, tmp_arr_8);
  for (size_t i = 0; i < 8; ++i) {
    tmp += tmp_arr[i];
  }
#endif
  for (; k < col_len; k++) {
    tmp += src_data[k];
  }
  dst_data[0] = tmp;
  return NNACL_OK;
}

int ReduceMeanCalcFp32(const int inner_size, const int axis_size, const float *src_data, float *dst_data,
                       size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  float32x4_t axis_dim = vdupq_n_f32(axis_size);
  size_t c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float *outer_dst = dst_data + i;
    float32x4_t sum0 = vdupq_n_f32(0.f);
    float32x4_t sum1 = vdupq_n_f32(0.f);
    float32x4_t sum2 = vdupq_n_f32(0.f);
    float32x4_t sum3 = vdupq_n_f32(0.f);
    float32x4_t sum4 = vdupq_n_f32(0.f);
    float32x4_t sum5 = vdupq_n_f32(0.f);
    float32x4_t sum6 = vdupq_n_f32(0.f);
    float32x4_t sum7 = vdupq_n_f32(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float *in_ptr = src_data + j * inner_size + i;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);
      float32x4_t in4 = vld1q_f32(in_ptr + 16);
      float32x4_t in5 = vld1q_f32(in_ptr + 20);
      float32x4_t in6 = vld1q_f32(in_ptr + 24);
      float32x4_t in7 = vld1q_f32(in_ptr + 28);

      sum0 = vaddq_f32(in0, sum0);
      sum1 = vaddq_f32(in1, sum1);
      sum2 = vaddq_f32(in2, sum2);
      sum3 = vaddq_f32(in3, sum3);
      sum4 = vaddq_f32(in4, sum4);
      sum5 = vaddq_f32(in5, sum5);
      sum6 = vaddq_f32(in6, sum6);
      sum7 = vaddq_f32(in7, sum7);
    }
    sum0 = vdivq_f32(sum0, axis_dim);
    sum1 = vdivq_f32(sum1, axis_dim);
    sum2 = vdivq_f32(sum2, axis_dim);
    sum3 = vdivq_f32(sum3, axis_dim);
    sum4 = vdivq_f32(sum4, axis_dim);
    sum5 = vdivq_f32(sum5, axis_dim);
    sum6 = vdivq_f32(sum6, axis_dim);
    sum7 = vdivq_f32(sum7, axis_dim);
    vst1q_f32(outer_dst, sum0);
    vst1q_f32(outer_dst + 4, sum1);
    vst1q_f32(outer_dst + 8, sum2);
    vst1q_f32(outer_dst + 12, sum3);
    vst1q_f32(outer_dst + 16, sum4);
    vst1q_f32(outer_dst + 20, sum5);
    vst1q_f32(outer_dst + 24, sum6);
    vst1q_f32(outer_dst + 28, sum7);
  }

  size_t c16 = (count / C16NUM) * C16NUM;
  for (; i < c16; i += C16NUM) {
    float *outer_dst = dst_data + i;
    float32x4_t sum0 = vdupq_n_f32(0.f);
    float32x4_t sum1 = vdupq_n_f32(0.f);
    float32x4_t sum2 = vdupq_n_f32(0.f);
    float32x4_t sum3 = vdupq_n_f32(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float *in_ptr = src_data + j * inner_size + i;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);

      sum0 = vaddq_f32(in0, sum0);
      sum1 = vaddq_f32(in1, sum1);
      sum2 = vaddq_f32(in2, sum2);
      sum3 = vaddq_f32(in3, sum3);
    }
    sum0 = vdivq_f32(sum0, axis_dim);
    sum1 = vdivq_f32(sum1, axis_dim);
    sum2 = vdivq_f32(sum2, axis_dim);
    sum3 = vdivq_f32(sum3, axis_dim);
    vst1q_f32(outer_dst, sum0);
    vst1q_f32(outer_dst + 4, sum1);
    vst1q_f32(outer_dst + 8, sum2);
    vst1q_f32(outer_dst + 12, sum3);
  }
#endif
  // remaining
  for (; i < count; ++i) {
    float sum = 0.f;
    for (int j = 0; j < axis_size; ++j) {
      sum += src_data[j * inner_size + i];
    }
    dst_data[i] = (sum / axis_size);
  }

  return NNACL_OK;
}

int ReduceMeanCalcInt32(const int inner_size, const int axis_size, const int *src_data, int *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
  // remaining
  for (; i < count; ++i) {
    int sum = 0.f;
    for (int j = 0; j < axis_size; ++j) {
      sum += src_data[j * inner_size + i];
    }
    dst_data[i] = (sum / axis_size);
  }

  return NNACL_OK;
}

int ReduceMaxCalcFp32(const int inner_size, const int axis_size, const float *src_data, float *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float *outer_dst = dst_data + i;
    const float *inner_ptr = src_data + i;
    float32x4_t max0 = vld1q_f32(inner_ptr);
    float32x4_t max1 = vld1q_f32(inner_ptr + 4);
    float32x4_t max2 = vld1q_f32(inner_ptr + 8);
    float32x4_t max3 = vld1q_f32(inner_ptr + 12);
    float32x4_t max4 = vld1q_f32(inner_ptr + 16);
    float32x4_t max5 = vld1q_f32(inner_ptr + 20);
    float32x4_t max6 = vld1q_f32(inner_ptr + 24);
    float32x4_t max7 = vld1q_f32(inner_ptr + 28);

    for (int j = 1; j < axis_size; ++j) {
      const float *in_ptr = inner_ptr + j * inner_size;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);
      float32x4_t in4 = vld1q_f32(in_ptr + 16);
      float32x4_t in5 = vld1q_f32(in_ptr + 20);
      float32x4_t in6 = vld1q_f32(in_ptr + 24);
      float32x4_t in7 = vld1q_f32(in_ptr + 28);

      max0 = vbslq_f32(vcgtq_f32(max0, in0), max0, in0);
      max1 = vbslq_f32(vcgtq_f32(max1, in1), max1, in1);
      max2 = vbslq_f32(vcgtq_f32(max2, in2), max2, in2);
      max3 = vbslq_f32(vcgtq_f32(max3, in3), max3, in3);
      max4 = vbslq_f32(vcgtq_f32(max4, in4), max4, in4);
      max5 = vbslq_f32(vcgtq_f32(max5, in5), max5, in5);
      max6 = vbslq_f32(vcgtq_f32(max6, in6), max6, in6);
      max7 = vbslq_f32(vcgtq_f32(max7, in7), max7, in7);
    }

    vst1q_f32(outer_dst, max0);
    vst1q_f32(outer_dst + 4, max1);
    vst1q_f32(outer_dst + 8, max2);
    vst1q_f32(outer_dst + 12, max3);
    vst1q_f32(outer_dst + 16, max4);
    vst1q_f32(outer_dst + 20, max5);
    vst1q_f32(outer_dst + 24, max6);
    vst1q_f32(outer_dst + 28, max7);
  }

  int c16 = (count / C16NUM) * C16NUM;
  for (; i < c16; i += C16NUM) {
    float *outer_dst = dst_data + i;
    const float *inner_ptr = src_data + i;
    float32x4_t max0 = vld1q_f32(inner_ptr);
    float32x4_t max1 = vld1q_f32(inner_ptr + 4);
    float32x4_t max2 = vld1q_f32(inner_ptr + 8);
    float32x4_t max3 = vld1q_f32(inner_ptr + 12);

    for (int j = 1; j < axis_size; ++j) {
      const float *in_ptr = inner_ptr + j * inner_size;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);

      max0 = vbslq_f32(vcgtq_f32(max0, in0), max0, in0);
      max1 = vbslq_f32(vcgtq_f32(max1, in1), max1, in1);
      max2 = vbslq_f32(vcgtq_f32(max2, in2), max2, in2);
      max3 = vbslq_f32(vcgtq_f32(max3, in3), max3, in3);
    }

    vst1q_f32(outer_dst, max0);
    vst1q_f32(outer_dst + 4, max1);
    vst1q_f32(outer_dst + 8, max2);
    vst1q_f32(outer_dst + 12, max3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float max = src_data[i];
    for (int j = 1; j < axis_size; ++j) {
      max = max < src_data[j * inner_size + i] ? src_data[j * inner_size + i] : max;
    }
    dst_data[i] = max;
  }

  return NNACL_OK;
}

int ReduceMaxCalcInt32(const int inner_size, const int axis_size, const int *src_data, int *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;

  // remaining
  for (; i < count; ++i) {
    int max = src_data[i];
    for (int j = 1; j < axis_size; ++j) {
      max = max < src_data[j * inner_size + i] ? src_data[j * inner_size + i] : max;
    }
    dst_data[i] = max;
  }
  return NNACL_OK;
}

int ReduceMinCalcFp32(const int inner_size, const int axis_size, const float *src_data, float *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  int c64 = (count / C64NUM) * C64NUM;
  for (; i < c64; i += C64NUM) {
    float *outer_dst = dst_data + i;
    const float *inner_ptr = src_data + i;
    float32x4_t min0 = vld1q_f32(inner_ptr);
    float32x4_t min1 = vld1q_f32(inner_ptr + 8);
    float32x4_t min2 = vld1q_f32(inner_ptr + 16);
    float32x4_t min3 = vld1q_f32(inner_ptr + 24);
    float32x4_t min4 = vld1q_f32(inner_ptr + 32);
    float32x4_t min5 = vld1q_f32(inner_ptr + 40);
    float32x4_t min6 = vld1q_f32(inner_ptr + 48);
    float32x4_t min7 = vld1q_f32(inner_ptr + 56);

    for (int j = 1; j < axis_size; ++j) {
      const float *in_ptr = inner_ptr + j * inner_size;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 8);
      float32x4_t in2 = vld1q_f32(in_ptr + 16);
      float32x4_t in3 = vld1q_f32(in_ptr + 24);
      float32x4_t in4 = vld1q_f32(in_ptr + 32);
      float32x4_t in5 = vld1q_f32(in_ptr + 40);
      float32x4_t in6 = vld1q_f32(in_ptr + 48);
      float32x4_t in7 = vld1q_f32(in_ptr + 56);

      min0 = vbslq_f32(vcltq_f32(min0, in0), min0, in0);
      min1 = vbslq_f32(vcltq_f32(min1, in1), min1, in1);
      min2 = vbslq_f32(vcltq_f32(min2, in2), min2, in2);
      min3 = vbslq_f32(vcltq_f32(min3, in3), min3, in3);
      min4 = vbslq_f32(vcltq_f32(min4, in4), min4, in4);
      min5 = vbslq_f32(vcltq_f32(min5, in5), min5, in5);
      min6 = vbslq_f32(vcltq_f32(min6, in6), min6, in6);
      min7 = vbslq_f32(vcltq_f32(min7, in7), min7, in7);
    }

    vst1q_f32(outer_dst, min0);
    vst1q_f32(outer_dst + 8, min1);
    vst1q_f32(outer_dst + 16, min2);
    vst1q_f32(outer_dst + 24, min3);
    vst1q_f32(outer_dst + 32, min4);
    vst1q_f32(outer_dst + 40, min5);
    vst1q_f32(outer_dst + 48, min6);
    vst1q_f32(outer_dst + 56, min7);
  }

  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float *outer_dst = dst_data + i;
    const float *inner_ptr = src_data + i;
    float32x4_t min0 = vld1q_f32(inner_ptr);
    float32x4_t min1 = vld1q_f32(inner_ptr + 8);
    float32x4_t min2 = vld1q_f32(inner_ptr + 16);
    float32x4_t min3 = vld1q_f32(inner_ptr + 24);

    for (int j = 1; j < axis_size; ++j) {
      const float *in_ptr = src_data + j * inner_size;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 8);
      float32x4_t in2 = vld1q_f32(in_ptr + 16);
      float32x4_t in3 = vld1q_f32(in_ptr + 24);

      min0 = vbslq_f32(vcltq_f32(min0, in0), min0, in0);
      min1 = vbslq_f32(vcltq_f32(min1, in1), min1, in1);
      min2 = vbslq_f32(vcltq_f32(min2, in2), min2, in2);
      min3 = vbslq_f32(vcltq_f32(min3, in3), min3, in3);
    }

    vst1q_f32(outer_dst, min0);
    vst1q_f32(outer_dst + 8, min1);
    vst1q_f32(outer_dst + 16, min2);
    vst1q_f32(outer_dst + 24, min3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float min = src_data[i];
    for (int j = 1; j < axis_size; ++j) {
      min = min > src_data[j * inner_size + i] ? src_data[j * inner_size + i] : min;
    }
    dst_data[i] = min;
  }

  return NNACL_OK;
}

int ReduceMinCalcInt32(const int inner_size, const int axis_size, const int *src_data, int *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;

  // remaining
  for (; i < count; ++i) {
    int min = src_data[i];
    for (int j = 1; j < axis_size; ++j) {
      min = min > src_data[j * inner_size + i] ? src_data[j * inner_size + i] : min;
    }
    dst_data[i] = min;
  }

  return NNACL_OK;
}

int ReduceProdCalcFp32(const int inner_size, const int axis_size, const float *src_data, float *dst_data,
                       size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  size_t c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float *outer_dst = dst_data + i;
    float32x4_t sum0 = vdupq_n_f32(1.f);
    float32x4_t sum1 = vdupq_n_f32(1.f);
    float32x4_t sum2 = vdupq_n_f32(1.f);
    float32x4_t sum3 = vdupq_n_f32(1.f);
    float32x4_t sum4 = vdupq_n_f32(1.f);
    float32x4_t sum5 = vdupq_n_f32(1.f);
    float32x4_t sum6 = vdupq_n_f32(1.f);
    float32x4_t sum7 = vdupq_n_f32(1.f);

    for (int j = 0; j < axis_size; ++j) {
      const float *in_ptr = src_data + j * inner_size + i;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);
      float32x4_t in4 = vld1q_f32(in_ptr + 16);
      float32x4_t in5 = vld1q_f32(in_ptr + 20);
      float32x4_t in6 = vld1q_f32(in_ptr + 24);
      float32x4_t in7 = vld1q_f32(in_ptr + 28);

      sum0 = vmulq_f32(in0, sum0);
      sum1 = vmulq_f32(in1, sum1);
      sum2 = vmulq_f32(in2, sum2);
      sum3 = vmulq_f32(in3, sum3);
      sum4 = vmulq_f32(in4, sum4);
      sum5 = vmulq_f32(in5, sum5);
      sum6 = vmulq_f32(in6, sum6);
      sum7 = vmulq_f32(in7, sum7);
    }

    vst1q_f32(outer_dst, sum0);
    vst1q_f32(outer_dst + 4, sum1);
    vst1q_f32(outer_dst + 8, sum2);
    vst1q_f32(outer_dst + 12, sum3);
    vst1q_f32(outer_dst + 16, sum4);
    vst1q_f32(outer_dst + 20, sum5);
    vst1q_f32(outer_dst + 24, sum6);
    vst1q_f32(outer_dst + 28, sum7);
  }

  size_t c16 = (count / C16NUM) * C16NUM;
  for (; i < c16; i += C16NUM) {
    float *outer_dst = dst_data + i;
    float32x4_t sum0 = vdupq_n_f32(1.f);
    float32x4_t sum1 = vdupq_n_f32(1.f);
    float32x4_t sum2 = vdupq_n_f32(1.f);
    float32x4_t sum3 = vdupq_n_f32(1.f);

    for (int j = 0; j < axis_size; ++j) {
      const float *in_ptr = src_data + j * inner_size + i;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);

      sum0 = vmulq_f32(in0, sum0);
      sum1 = vmulq_f32(in1, sum1);
      sum2 = vmulq_f32(in2, sum2);
      sum3 = vmulq_f32(in3, sum3);
    }

    vst1q_f32(outer_dst, sum0);
    vst1q_f32(outer_dst + 4, sum1);
    vst1q_f32(outer_dst + 8, sum2);
    vst1q_f32(outer_dst + 12, sum3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float sum = 1.f;
    for (int j = 0; j < axis_size; ++j) {
      sum *= src_data[j * inner_size + i];
    }
    dst_data[i] = sum;
  }

  return NNACL_OK;
}

int ReduceProdCalcInt32(const int inner_size, const int axis_size, const int *src_data, int *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;

  // remaining
  for (; i < count; ++i) {
    int sum = 1;
    for (int j = 0; j < axis_size; ++j) {
      sum *= src_data[j * inner_size + i];
    }
    dst_data[i] = sum;
  }

  return NNACL_OK;
}

int ReduceSumCalcFp32(const int inner_size, const int axis_size, const float *src_data, float *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float *outer_dst = dst_data + i;
    float32x4_t sum0 = vdupq_n_f32(0.f);
    float32x4_t sum1 = vdupq_n_f32(0.f);
    float32x4_t sum2 = vdupq_n_f32(0.f);
    float32x4_t sum3 = vdupq_n_f32(0.f);
    float32x4_t sum4 = vdupq_n_f32(0.f);
    float32x4_t sum5 = vdupq_n_f32(0.f);
    float32x4_t sum6 = vdupq_n_f32(0.f);
    float32x4_t sum7 = vdupq_n_f32(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float *in_ptr = src_data + j * inner_size + i;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);
      float32x4_t in4 = vld1q_f32(in_ptr + 16);
      float32x4_t in5 = vld1q_f32(in_ptr + 20);
      float32x4_t in6 = vld1q_f32(in_ptr + 24);
      float32x4_t in7 = vld1q_f32(in_ptr + 28);

      sum0 = vaddq_f32(in0, sum0);
      sum1 = vaddq_f32(in1, sum1);
      sum2 = vaddq_f32(in2, sum2);
      sum3 = vaddq_f32(in3, sum3);
      sum4 = vaddq_f32(in4, sum4);
      sum5 = vaddq_f32(in5, sum5);
      sum6 = vaddq_f32(in6, sum6);
      sum7 = vaddq_f32(in7, sum7);
    }

    vst1q_f32(outer_dst, sum0);
    vst1q_f32(outer_dst + 4, sum1);
    vst1q_f32(outer_dst + 8, sum2);
    vst1q_f32(outer_dst + 12, sum3);
    vst1q_f32(outer_dst + 16, sum4);
    vst1q_f32(outer_dst + 20, sum5);
    vst1q_f32(outer_dst + 24, sum6);
    vst1q_f32(outer_dst + 28, sum7);
  }

  int c16 = (count / C16NUM) * C16NUM;
  for (; i < c16; i += C16NUM) {
    float *outer_dst = dst_data + i;
    float32x4_t sum0 = vdupq_n_f32(0.f);
    float32x4_t sum1 = vdupq_n_f32(0.f);
    float32x4_t sum2 = vdupq_n_f32(0.f);
    float32x4_t sum3 = vdupq_n_f32(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float *in_ptr = src_data + j * inner_size + i;
      float32x4_t in0 = vld1q_f32(in_ptr);
      float32x4_t in1 = vld1q_f32(in_ptr + 4);
      float32x4_t in2 = vld1q_f32(in_ptr + 8);
      float32x4_t in3 = vld1q_f32(in_ptr + 12);

      sum0 = vaddq_f32(in0, sum0);
      sum1 = vaddq_f32(in1, sum1);
      sum2 = vaddq_f32(in2, sum2);
      sum3 = vaddq_f32(in3, sum3);
    }

    vst1q_f32(outer_dst, sum0);
    vst1q_f32(outer_dst + 4, sum1);
    vst1q_f32(outer_dst + 8, sum2);
    vst1q_f32(outer_dst + 12, sum3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float sum = 0.f;
    for (int j = 0; j < axis_size; ++j) {
      sum += src_data[j * inner_size + i];
    }
    dst_data[i] = sum;
  }

  return NNACL_OK;
}

int ReduceSumCalcInt32(const int inner_size, const int axis_size, const int *src_data, int *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;

  // remaining
  for (; i < count; ++i) {
    int sum = 0.f;
    for (int j = 0; j < axis_size; ++j) {
      sum += src_data[j * inner_size + i];
    }
    dst_data[i] = sum;
  }

  return NNACL_OK;
}

int ReduceSumSquareCalcFp32(const int inner_size, const int axis_size, const int *src_data, int *dst_data,
                            size_t count) {
  return NNACL_OK;
}

int ReduceAllCalcBool(const int inner_size, const int axis_size, const bool *src_data, bool *dst_data, size_t count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }

  int i = 0;

  // remaining
  for (; i < count; ++i) {
    bool tmp = true;
    for (i = 0; i < axis_size; i++) {
      tmp = tmp && src_data[i * inner_size];
    }
    dst_data[i] = tmp;
  }
  return NNACL_OK;
}
