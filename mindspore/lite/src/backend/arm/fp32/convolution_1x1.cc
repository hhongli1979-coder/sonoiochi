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
int Convolution1x1CPUKernel::ReSize() { return 0; }

void Convolution1x1CPUKernel::InitConv1x1MatmulParam() {
  matmul_param_ = new StrassenMatMulParameter();
  matmul_param_->row_ = conv_param_->output_h_ * conv_param_->output_w_;
  matmul_param_->col_ = conv_param_->output_channel_;
  matmul_param_->deep_ = conv_param_->input_channel_;
  matmul_param_->a_stride_ = conv_param_->input_channel_;
  matmul_param_->b_stride_ = conv_param_->input_channel_;
  matmul_param_->c_stride_ = conv_param_->output_channel_;
  return;
}

int Convolution1x1CPUKernel::InitConv1x1Bias() {
  int bias_size = UP_ROUND(conv_param_->output_channel_, 8);
  bias_ptr_ = (float *)malloc(bias_size * sizeof(float));
  if (bias_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc bias_ptr_ error!";
    return -1;
  }
  memset(bias_ptr_, 0, bias_size * sizeof(float));
  if (inputs_.size() == 3) {
    memcpy(bias_ptr_, inputs_[2]->Data(), conv_param_->output_channel_);
  }
  return 0;
}

int Convolution1x1CPUKernel::InitConv1x1Param() {
  pre_trans_input_ = (conv_param_->pad_h_ != 0 || conv_param_->pad_w_ != 0 || conv_param_->stride_h_ != 1 ||
                      conv_param_->stride_w_ != 1);
  if (pre_trans_input_) {
    input_ptr_ = (float *)malloc(matmul_param_->row_ * matmul_param_->deep_ * sizeof(float));
    if (input_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Conv1x1 Malloc input_ptr_ error!";
      return -1;
    }
    memset(input_ptr_, 0, matmul_param_->row_ * matmul_param_->deep_ * sizeof(float));
  }

  int size = UP_ROUND(matmul_param_->row_, FP32_MATMUL_STEP) * UP_ROUND(matmul_param_->deep_, FP32_MATMUL_UINT);
  a_host_ = (float *)malloc(size * sizeof(float));
  if (a_host_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc a_host_ error!";
    return -1;
  }
  memset(a_host_, 0, size * sizeof(float));
  size = UP_ROUND(matmul_param_->deep_, FP32_MATMUL_UINT) * UP_ROUND(matmul_param_->col_, FP32_MATMUL_STEP);
  b_host_ = (float *)malloc(size * sizeof(float));
  if (b_host_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc b_host_ error!";
    return -1;
  }
  memset(b_host_, 0, size * sizeof(float));
  return 0;
}

void Convolution1x1CPUKernel::Pre1x1Trans(float *src_input, float *src_output) {
  output_ptr_ = src_output;
  if (!pre_trans_input_) {
    input_ptr_ = src_input;
    return;
  }
  Conv1x1InputPackFp32(src_input, input_ptr_, conv_param_);
  return;
}

int Convolution1x1CPUKernel::Init() {
  InitConv1x1MatmulParam();
  InitConv1x1Param();
  InitConv1x1Bias();
}

int Convolution1x1CPUKernel::Run() {
  auto src_in = reinterpret_cast<float *>(inputs_[0]->Data());
  auto weight = reinterpret_cast<float *>(inputs_[1]->Data());
  auto src_out = reinterpret_cast<float *>(outputs_[0]->Data());

  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    Pre1x1Trans(src_in + batch_index * conv_param_->input_channel_ * conv_param_->input_h_ * conv_param_->input_w_,
                src_out + batch_index * conv_param_->output_channel_ * conv_param_->output_h_ * conv_param_->output_w_);
    Conv1x1Fp32(input_ptr_, weight, bias_ptr_, output_ptr_, conv_param_, matmul_param_, a_host_, b_host_);
  }
  return true;
}
}  // namespace mindspore::kernel
