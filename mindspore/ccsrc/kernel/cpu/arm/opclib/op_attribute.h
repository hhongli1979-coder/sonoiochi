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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_OP_ATTRIBUTE_H
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_OP_ATTRIBUTE_H

#include "mindspore/ccsrc/kernel/cpu/arm/opclib/quantization/quantize.h"

struct OpParameter {
  char *name{};
  int type;
};

struct ConvParameter {
  OpParameter op_parameter;
  int kernel_h_{};
  int kernel_w_{};
  int stride_h_{};
  int stride_w_{};
  int dilation_h_{};
  int dilation_w_{};
  int pad_h_{};
  int pad_w_{};
  int n_dim_{};
  char pad_mode_[100];
  int input_batch_{};
  int input_h_{};
  int input_w_{};
  int input_channel_{};
  int output_batch_{};
  int output_h_{};
  int output_w_{};
  int output_channel_{};
  float fp_out_act_min_{};
  float fp_out_act_max_{};
  QuantArg quant_arg_{};
  char act_type_[100];
  char fmk_type_[100];
  char quant_type_[100];
  ~ConvParameter() {}
};

struct AddParameter {
  OpParameter op_parameter;
};

struct ConcatParameter {
  OpParameter op_parameter;
};

struct FullconnectionParameter {
  OpParameter op_parameter;
  int row_{};
  int col_{};
  int deep_{};
  bool has_bias_{};
  bool a_transpose_{}; /* false :  row-major  */
  bool b_transpose_{}; /* true  :  col-major  */
  ~FullconnectionParameter() {}
};

struct BiasParameter {
  OpParameter op_parameter;
  ~BiasParameter() {}
};

struct PoolingParameter {
  OpParameter op_parameter;
  bool global_{};
  int window_w_{};
  int window_h_{};
  int input_w_{};
  int input_h_{};
  int input_batch_{};
  int input_channel_{};
  int output_w_{};
  int output_h_{};
  int output_batch_{};
  int output_channel_{};
  char pad_mode_[100];
  int pad_u_{};
  int pad_d_{};
  int pad_l_{};
  int pad_r_{};
  int stride_w_{};
  int stride_h_{};
  char pool_mode_[100];
  char round_mode_[100];
  char fmk_type_[100];
  char quant_type_[100];
};

struct ReshapeParameter {
  OpParameter op_parameter;
};

struct SoftmaxParameter {
  OpParameter op_parameter;
  int32_t axis_{};
  int element_size_{};
  int n_dim_{};
  int input_shape_[5];
  ~SoftmaxParameter() {}
};

struct FusedBatchNormParameter {
  OpParameter op_parameter;
  float epsilon_;
};


#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_OP_ATTRIBUTE_H
