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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_FC_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_FC_H_

#include "op_base.h"

struct FullconnectionParameter {
  OpParameter op_parameter;
  int row_{};
  int col_{};
  int deep_{};
  int axis_{};
  bool has_bias_{};
  bool a_transpose_{}; /* false :  row-major  */
  bool b_transpose_{}; /* true  :  col-major  */
};

void fc(float *a_ptr, float *b_ptr, float *bias_ptr, float *out, FullconnectionParameter *fc_param);
#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_FC_H_
