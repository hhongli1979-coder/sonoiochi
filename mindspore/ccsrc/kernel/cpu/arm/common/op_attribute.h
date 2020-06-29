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

#include "kernel/cpu/arm/lite_kernel.h"
#include "kernel/cpu/arm/quantization/quantize.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore::kernel {
using mindspore::lite::FmkType;
using mindspore::lite::PadMode;
using mindspore::lite::PoolMode;
using mindspore::lite::QuantType;
using mindspore::lite::RoundMode;
using mindspore::lite::ActivationType;

struct ConvParameter : public kernel::OpParameter {
  int kernel_h_{};
  int kernel_w_{};
  int stride_h_{};
  int stride_w_{};
  int dilation_h_{};
  int dilation_w_{};
  int pad_h_{};
  int pad_w_{};
  int n_dim_{};
  PadMode pad_mode_{};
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
  QuantArg *quant_arg_{};
  ActivationType act_type_{};
  FmkType *fmk_type_{};
  QuantType *quant_type_{};
  ~ConvParameter();
};

struct AddParameter : public kernel::OpParameter {};

struct ConcatParameter : public mindspore::kernel::OpParameter {};

struct FullconnectionParameter : public kernel::OpParameter {
  int row_{};
  int col_{};
  int deep_{};
  bool has_bias_{};
  bool a_transpose_{}; /* false :  row-major  */
  bool b_transpose_{}; /* true  :  col-major  */
  ~FullconnectionParameter() {}
};

struct BiasParameter : public kernel::OpParameter {
  ~BiasParameter() {}
};

struct PoolingParameter : public mindspore::kernel::OpParameter {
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
  PadMode pad_mode_{};
  int pad_u_{};
  int pad_d_{};
  int pad_l_{};
  int pad_r_{};
  int stride_w_{};
  int stride_h_{};
  PoolMode pool_mode_{};
  RoundMode round_mode_{};
  FmkType *fmk_type_{};
  QuantType *quant_type_{};
};

struct ReshapeParameter : public mindspore::kernel::OpParameter {};

struct SoftmaxParameter : public mindspore::kernel::OpParameter {
  int32_t axis_{};
  int element_size_{};
  int n_dim_{};
  int *input_shape_{};
  ~SoftmaxParameter() {
    if (input_shape_ != nullptr) {
      delete input_shape_;
    }
  }
};

struct FusedBatchNormParameter : public mindspore::kernel::OpParameter {
  float epsilon_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_OP_ATTRIBUTE_H
