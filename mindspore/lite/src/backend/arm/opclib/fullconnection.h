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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_FULLCONNECTION_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_FULLCONNECTION_H_

#include "src/backend/arm/opclib/op_base.h"

struct FullconnectionParameter {
  OpParameter op_parameter_;
  int row_;
  int col_;
  int row_8_;
  int col_8_;
  int deep_;
  int axis_;
  float minf_;
  float maxf_;
  bool has_bias_;
  bool a_transpose_; /* false :  row-major  */
  bool b_transpose_; /* true  :  col-major  */
};

#ifdef __cplusplus
extern "C" {
#endif
void MatMulFloatNeon64(const float *a, const float *b, float *c, const float *bias, float maxf, float minf, int depth,
                       int row, int col);
void RowMajor2Row8Major(float *src_ptr, float *dst_ptr, int row, int col);
void RowMajor2Col8Major(float *src_ptr, float *dst_ptr, int row, int col);
void RowCol8x8Major2RowMajor(float *src_ptr, float *dst_ptr, int row, int col);

void MatMulInt8(const int8_t *a, const int8_t *b, int32_t *c, int row8, int col8, int deep);
void RowMajor2Row8Majorint8(int8_t *src_ptr, int8_t *dst_ptr, int row, int col);
void RowMajor2Col8Majorint8(int8_t *src_ptr, int8_t *dst_ptr, int row, int col);
void RowCol8x8Major2RowMajorint8(int8_t *src_ptr, int8_t *dst_ptr, int row, int col);
#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_FULLCONNECTION_H_
