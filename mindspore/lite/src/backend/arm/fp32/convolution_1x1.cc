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

int Convolution1x1CPUKernel::InferShape() {
  auto *input_tensor = inputs_.front();
  auto *weight_tensor = inputs_.at(1);
  auto *out_tensor = outputs_.front();
  auto in_shape = input_tensor->shape();

  int output_w = 0, output_h = 0;
  ConvInferShape((ConvParameter *)opParameter, in_shape.at(1), in_shape.at(2), &output_h, &output_w);

  std::vector<int> out_shape = {in_shape.at(0), output_h, output_w, weight_tensor->shape()[0]};
  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  return 0;
}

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

void Convolution1x1CPUKernel::InitConv1x1Bias() {
  int bias_size = UP_ROUND(conv_param_->output_channel_, 8);
  bias_ptr_ = (float *)malloc(bias_size * sizeof(float));
  memset(bias_ptr_, 0, bias_size * sizeof(float));
  if (inputs_.size() == 3) {
    memcpy(bias_ptr_, inputs_[2]->Data(), conv_param_->output_channel_);
  }
  return;
}

void Convolution1x1CPUKernel::InitConv1x1Param() {
  pre_trans_input_ = (conv_param_->pad_h_ != 0 || conv_param_->pad_w_ != 0 || conv_param_->stride_h_ != 1 ||
                      conv_param_->stride_w_ != 1); /*  conv_param_->input_batch_ > 1  */
  if (pre_trans_input_) {
    input_ptr_ = (float *)malloc(matmul_param_->row_ * matmul_param_->deep_ * sizeof(float));
    memset(input_ptr_, 0, matmul_param_->row_ * matmul_param_->deep_ * sizeof(float));
  }
  return;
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
    Conv1x1Fp32(input_ptr_, weight, bias_ptr_, output_ptr_, conv_param_, matmul_param_);
  }
  return true;
}
}  // namespace mindspore::kernel
