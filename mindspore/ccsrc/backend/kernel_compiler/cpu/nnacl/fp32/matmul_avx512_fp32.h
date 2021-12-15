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
#ifndef MINDSPORE_NNACL_FP32_MATMUL_AVX512_H_
#define MINDSPORE_NNACL_FP32_MATMUL_AVX512_H_
#ifdef ENABLE_AVX512
#include <x86intrin.h>
typedef void (*GemmAvx512Kernel)(float *dst, const float *src, const float *weight, const float *bias,
                                 const size_t act_flag, const size_t row_block, const size_t col_block,
                                 const size_t deep, const size_t src_stride, const size_t dst_stride,
                                 const size_t inc_flag);
#ifdef __cplusplus
extern "C" {
#endif
void MatVecMulAvx512Fp32(const float *a, const float *b, float *c, const float *bias, int act_type, int depth,
                         int cur_col, int col_align);

void MatMulAvx512Fp32(const float *a, const float *b, float *c, const float *bias, int act_type, int depth, int cur_col,
                      int col_align, int row);
#ifdef __cplusplus
}
#endif

#endif
#endif  // MINDSPORE_NNACL_FP32_MATMUL_AVX512_H_
