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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_FP32_STRASSEN_MATMUL_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_FP32_STRASSEN_MATMUL_H_

#include <memory.h>
#include "src/backend/arm/opclib/pack.h"
#include "src/backend/arm/opclib/op_base.h"
#include "src/backend/arm/opclib/op_comm.h"
#include "src/backend/arm/opclib/errorcode.h"
#include "src/backend/arm/opclib/common_func.h"

#define FP32_MATMUL_UINT BLOCK
#define FP32_MATMUL_STEP TILE_NUM
#define FP32_STRASSEN_MAX_RECURSION 5

struct StrassenMatMulParameter {
  OpParameter op_parameter;
  int row_{};      /*  h * w    */
  int col_{};      /*  oc       */
  int deep_{};     /*  inc      */
  int a_stride_{}; /*  inc      */
  int b_stride_{}; /*  ic       */
  int c_stride_{}; /*  oc       */
//  int a_row_{};
//  int a_col_{};
//  int b_row_{}; /*  inc      */
//  int b_col_{};
//  int c_row_{}; /*  h * w    */
//  int c_col_{}; /*  oc       */
};

int StrassenMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *matmul_param,
                   int max_recursion, int cur_recursion);

// void RecMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, const float *bias_ptr,
//               StrassenMatMulParameter *matmul_param, int max_recursion, int cur_recursion);
/* row-major X col-major */
int CommonMatMul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *Matmul_param);

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_FP32_STRASSEN_MATMUL_H_
