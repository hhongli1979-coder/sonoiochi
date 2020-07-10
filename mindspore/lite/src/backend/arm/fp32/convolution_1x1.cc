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
  matmul_param_->col_ = UP_DIV(conv_param_->output_channel_, FP32_STRASSEN_UINT);
  matmul_param_->deep_ = UP_DIV(conv_param_->input_channel_, FP32_STRASSEN_UINT);
  matmul_param_->a_stride_ = matmul_param_->row_ * FP32_STRASSEN_UINT;
  matmul_param_->b_stride_ = matmul_param_->deep_ * FP32_STRASSEN_UINT;
  matmul_param_->c_stride_ = matmul_param_->row_ * FP32_STRASSEN_UINT;
  return;
}

int Convolution1x1CPUKernel::InitConv1x1BiasWeight() {
  bias_ptr_ = (float *)malloc(matmul_param_->col_ * sizeof(float));
  if (bias_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc bias_ptr_ error!";
    return -1;
  }
  memset(bias_ptr_, 0, matmul_param_->col_ * sizeof(float));
  if (inputs_.size() == 3) {
    memcpy(bias_ptr_, inputs_[2]->Data(), conv_param_->output_channel_);
  }

  weight_ptr_ = (float *)malloc(matmul_param_->col_ * matmul_param_->deep_ * sizeof(float));
  if (weight_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc weight_ptr_ error!";
    return -1;
  }
  memset(weight_ptr_, 0, matmul_param_->col_ * matmul_param_->deep_ * sizeof(float));
  /* todo trans weight  */
  return 0;
}

int Convolution1x1CPUKernel::InitConv1x1Param() {
  pre_trans_input_ = (conv_param_->pad_h_ != 0 || conv_param_->pad_w_ != 0 || conv_param_->stride_h_ != 1 ||
                      conv_param_->stride_w_ != 1);
  if (pre_trans_input_) {
    input_ptr_ = (float *)malloc(matmul_param_->a_stride_ * matmul_param_->deep_ * sizeof(float));
    if (input_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Conv1x1 Malloc input_ptr_ error!";
      return -1;
    }
    memset(input_ptr_, 0, matmul_param_->a_stride_ * matmul_param_->deep_ * sizeof(float));
  }

  /* todo set output format nc4hw4 */
  /* todo checkout input format nc4hw4 */
  input_c4_ = true;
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
  InitConv1x1BiasWeight();
  InitConv1x1Param();
}

void Convolution1x1CPUKernel::InitInputBuf(float *src_in, float *c4_buf) {
  if (input_c4_) {
    c4_buf = src_in;
  } else {
    size_t c4_size = conv_param_->input_batch_ * conv_param_->input_h_ * conv_param_->input_w_ *
                     UP_ROUND(conv_param_->input_batch_, C4NUM);
    c4_buf = (float *)malloc(c4_size * sizeof(float));
    memset(c4_buf, 0, c4_size * sizeof(float));
    LayoutTransformFp32(NHWCToNC4HW4, src_in, c4_buf, conv_param_->input_batch_, matmul_param_->row_,
                        conv_param_->input_channel_);
  }
  return;
}

int Convolution1x1CPUKernel::Run() {
  auto src_in = reinterpret_cast<float *>(inputs_[0]->Data());
  auto src_out = reinterpret_cast<float *>(outputs_[0]->Data());

  float *in_c4_buf;
  InitInputBuf(src_in, in_c4_buf);

  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    Pre1x1Trans(in_c4_buf + batch_index * matmul_param_->deep_ * matmul_param_->a_stride_,
                src_out + batch_index * matmul_param_->col_ * matmul_param_->c_stride_);
    for (int i = 0; i < thread_count_; i++) {
      Conv1x1Fp32(input_ptr_, weight_ptr_, bias_ptr_, output_ptr_, conv_param_, *matmul_param_);
    }
  }

  if (!input_c4_) {
    free(in_c4_buf);
  }
  return true;
}
}  // namespace mindspore::kernel
