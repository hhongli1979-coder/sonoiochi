/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifdef ENABLE_AVX512
#include "nnacl/fp32/matmul_avx512_fp32.h"
#include "nnacl/op_base.h"

void GemmRowxColKernelFp32(float *dst, const float *src, const float *weight, const float *bias, const size_t act_flag,
                           const size_t row_block, const size_t col_block, const size_t depth, const size_t src_stride,
                           const size_t dst_stride, const size_t inc_flag) {
  __m512 dst_data[27];
  const float *src_sw[20];
  __m512 weight_data[6];
  for (int i = 0; i < C6NUM; ++i) {
    weight_data[i] = _mm512_set1_ps(0.0f);
  }
  for (int i = 0; i < row_block; ++i) {
    if (inc_flag & 0x01) {
      for (int j = 0; j < col_block; ++j) {
        dst_data[i * col_block + j] = _mm512_loadu_ps(dst + i * dst_stride + j * C16NUM);
      }
    } else if (bias != NULL) {
      for (int j = 0; j < col_block; ++j) {
        dst_data[i * col_block + j] = _mm512_loadu_ps(bias + j * C16NUM);
      }
    } else {
      for (int j = 0; j < col_block; ++j) {
        dst_data[i * col_block + j] = _mm512_set1_ps(0.0f);
      }
    }
    src_sw[i] = src + i * src_stride;
  }
  const float *weight_kernel = weight;
  for (int k = 0; k < depth; ++k) {
    for (int j = 0; j < col_block; ++j) {
      weight_data[j] = _mm512_loadu_ps(weight_kernel + j * C16NUM);
    }
    for (int i = 0; i < row_block; ++i) {
      for (int j = 0; j < col_block; ++j) {
        dst_data[i * col_block + j] =
          _mm512_fmadd_ps(_mm512_set1_ps(src_sw[i][k]), weight_data[j], dst_data[i * col_block + j]);
      }
    }
    weight_kernel += C16NUM * col_block;
  }  // k loop
  // add bias and relu
  for (int i = 0; i < row_block; ++i) {
    for (int j = 0; j < col_block; ++j) {
      if (inc_flag & 0x02) {
        if (0x1 & act_flag) {  // relu6
          dst_data[i * col_block + j] = _mm512_min_ps(dst_data[i * col_block + j], _mm512_set1_ps(6.0f));
        }
        if (0x2 & act_flag) {  // relu
          dst_data[i * col_block + j] = _mm512_max_ps(dst_data[i * col_block + j], _mm512_set1_ps(0.0f));
        }
      }
      _mm512_storeu_ps(dst + i * dst_stride + j * C16NUM, dst_data[i * col_block + j]);
    }
  }
}

void MatMulAvx512Fp32(const float *a, const float *b, float *c, const float *bias, const int act_type, const int depth,
                      const int cur_col, const int col_align, const int row) {
  int k_block = C1500NUM;
  int act_flag = 0;
  if (act_type == ActType_Relu6) {
    act_flag += 1;
  }
  if (act_type == ActType_Relu || act_type == ActType_Relu6) {
    act_flag += C2NUM;
  }
  GemmAvx512Kernel kernel[C4NUM][C21NUM];
  int max_shape[C4NUM] = {C20NUM, C12NUM, C8NUM, C6NUM};
  for (int i = 0; i < C4NUM; ++i) {
    for (int j = 1; j < C21NUM; ++j) {
      if (j <= max_shape[i]) {
        kernel[i][j] = GemmRowxColKernelFp32;
      } else {
        kernel[i][j] = NULL;
      }
    }
  }
  kernel[C3NUM][C2NUM] = nnacl_gemm_avx512_2x64_kernel_nhwc_fp32;
  kernel[C3NUM][C3NUM] = nnacl_gemm_avx512_3x64_kernel_nhwc_fp32;
  kernel[C3NUM][C4NUM] = nnacl_gemm_avx512_4x64_kernel_nhwc_fp32;
  kernel[C3NUM][C5NUM] = nnacl_gemm_avx512_5x64_kernel_nhwc_fp32;
  kernel[C3NUM][C6NUM] = nnacl_gemm_avx512_6x64_kernel_nhwc_fp32;
  int inc_flag;
  for (int k = 0; k < depth; k += k_block) {
    if (depth - k <= k_block) {
      k_block = depth - k;
      inc_flag = C3NUM - (k == 0);
    } else {
      inc_flag = 1 - (k == 0);
    }
    const float *bias_data = bias;
    // one time process 64 out_channel
    int col_block = C64NUM;
    for (int col_index = 0; col_index < cur_col; col_index += col_block) {
      col_block = MSMIN(col_block, cur_col - col_index);
      int row_block = max_shape[(col_block >> C4NUM) - 1];
      for (int m = 0; m < row; m += row_block) {
        row_block = MSMIN(row_block, row - m);
        kernel[(col_block >> C4NUM) - 1][row_block](c + col_index + m * col_align, a + m * depth + k,
                                                    b + col_index * depth + k * col_block, bias_data, act_flag,
                                                    row_block, col_block >> C4NUM, k_block, depth, col_align, inc_flag);
      }
      if (bias_data != NULL) {
        bias_data += col_block;
      }
    }
  }
}

void MatVecMulAvx512Fp32(const float *a, const float *b, float *c, const float *bias, const int act_type,
                         const int depth, const int cur_col, const int col_align) {
  // one time process 64 out_channel
  int k_block = C128NUM;
  int act_flag = 0;
  if (act_type == ActType_Relu6) {
    act_flag += 1;
  }
  if (act_type == ActType_Relu || act_type == ActType_Relu6) {
    act_flag += C2NUM;
  }
  GemmAvx512Kernel kernel[C4NUM] = {GemmRowxColKernelFp32, GemmRowxColKernelFp32, GemmRowxColKernelFp32,
                                    GemmRowxColKernelFp32};
  int inc_flag;
  for (int k = 0; k < depth; k += k_block) {
    if (depth - k <= k_block) {
      k_block = depth - k;
      inc_flag = C3NUM - (k == 0);
    } else {
      inc_flag = 1 - (k == 0);
    }
    const float *bias_data = bias;
    int col_block = C64NUM;
    for (int col_index = 0; col_index < cur_col; col_index += col_block) {
      col_block = MSMIN(col_block, cur_col - col_index);
      kernel[(col_block >> C4NUM) - 1](c + col_index, a + k, b + col_index * depth + k * col_block, bias_data, act_flag,
                                       1, col_block >> C4NUM, k_block, depth, col_align, inc_flag);
      if (bias_data != NULL) {
        bias_data += col_block;
      }
    }
  }
}
#endif
