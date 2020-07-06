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

#include "convolution_1x1.h"

namespace mindspore::kernel {

void InitConv1x1MatmulParam(ConvParameter *conv_param, MatMulParameter *matmul_param) {
  matmul_param->a_row_ = conv_param->output_h_ * conv_param->output_w_;
  matmul_param->a_col_ = UP_DIV(conv_param->input_channel_, FP32_MATMUL_UINT);
  matmul_param->a_stride_ = conv_param->output_channel_;

  matmul_param->b_row_ = UP_DIV(conv_param->input_channel_, FP32_MATMUL_UINT);
  matmul_param->b_col_ = UP_DIV(conv_param->output_channel_, FP32_MATMUL_STEP);
  matmul_param->b_stride_ = conv_param->output_channel_;

  matmul_param->c_row_ = conv_param->output_h_ * conv_param->output_w_;
  matmul_param->c_col_ = UP_DIV(conv_param->output_channel_, FP32_MATMUL_STEP);
  matmul_param->c_stride_ = conv_param->output_channel_;
  return;
}

int Convolution1x1CPUKernel::Init() {
  //  MS_EXCEPTION_IF_NULL(kernel_node);
  //  InitConvParam(conv_param_);
  //  PackWeight(weight_data, conv_param_, packed_weight_);
  InitConv1x1MatmulParam(conv_param_, matmul_param_);
}

int Convolution1x1CPUKernel::Run() {
  auto input_addr = reinterpret_cast<float *>(inputs_[0]->Data());
  auto weight_addr = reinterpret_cast<float *>(inputs_[1]->Data());
  float *bias_addr = nullptr;
  if (inputs_.size() == 3) {
    bias_addr = reinterpret_cast<float *>(inputs_[2]->Data());
  } else if (inputs_.size() == 2) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs_[0]->Data());
  Conv1x1Fp32(input_addr, packed_weight_, bias_addr, output_addr, conv_param_, matmul_param_);
  return true;
}
}  // namespace mindspore::kernel
