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
  if (inputs_.size() == 3) {
    bias_ptr_ = (float *)malloc(matmul_param_->col_ * C4NUM * sizeof(float));
    if (bias_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Conv1x1 Malloc bias_ptr_ error!";
      return -1;
    }
    memset(bias_ptr_, 0, matmul_param_->col_ * C4NUM * sizeof(float));
    memcpy(bias_ptr_, inputs_[2]->Data(), conv_param_->output_channel_ * sizeof(float));
  } else {
    bias_ptr_ = nullptr;
  }

  weight_ptr_ = (float *)malloc(matmul_param_->col_ * matmul_param_->deep_ * FP32_STRASSEN_WEIGHT_UINT * sizeof(float));
  if (weight_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc weight_ptr_ error!";
    return -1;
  }
  memset(weight_ptr_, 0, matmul_param_->col_ * matmul_param_->deep_ * FP32_STRASSEN_WEIGHT_UINT * sizeof(float));
  Pack1x1WeightFp32((float *)inputs_[1]->Data(), weight_ptr_, conv_param_);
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

  thread_count_ = MSMIN(thread_count_, matmul_param_->row_);
  thread_hw_stride_ = UP_DIV(matmul_param_->row_, thread_count_);
  thread_oc4_stride_ = UP_DIV(matmul_param_->col_, thread_count_);
  /* todo set output format nc4hw4 */
  /* todo checkout input format nc4hw4 */

  input_c4_ = false;
  if (input_c4_ = false) {
    size_t c4_size = conv_param_->input_batch_ * conv_param_->input_h_ * conv_param_->input_w_ *
                     UP_ROUND(conv_param_->input_batch_, C4NUM);
    in_c4_buf_ = (float *)malloc(c4_size * sizeof(float));
    memset(in_c4_buf_, 0, c4_size * sizeof(float));
  }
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
    LayoutTransformFp32(NHWCToNC4HW4, src_in, c4_buf, conv_param_->input_batch_,
                        conv_param_->input_h_ * conv_param_->input_w_, conv_param_->input_channel_);
  }
  return;
}

int Convolution1x1CPUKernel::Run() {
  auto src_in = reinterpret_cast<float *>(inputs_[0]->Data());
  auto src_out = reinterpret_cast<float *>(outputs_[0]->Data());

  InitInputBuf(src_in, in_c4_buf_);

  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    Pre1x1Trans(in_c4_buf_ + batch_index * matmul_param_->deep_ * matmul_param_->a_stride_,
                src_out + batch_index * matmul_param_->col_ * matmul_param_->c_stride_);

    for (int i = 0; i < thread_count_; i++) {
      matmul_param_->row_ = MSMIN(thread_hw_stride_, matmul_param_->row_ - i * thread_hw_stride_);
      if (matmul_param_->row_ <= 0) break;
      Conv1x1Fp32(input_ptr_ + i * thread_hw_stride_ * C4NUM, weight_ptr_, output_ptr_ + i * thread_hw_stride_ * C4NUM,
                  *matmul_param_);
      matmul_param_->row_ = conv_param_->output_h_ * conv_param_->output_w_;
    }

    for (int i = 0; i < thread_count_; i++) {
      int cur_oc4 = MSMIN(thread_oc4_stride_, matmul_param_->col_ - i * thread_oc4_stride_);
      if (cur_oc4 <= 0) break;
      PostConvFuncFp32C4(output_ptr_ + matmul_param_->row_ * C4NUM * thread_oc4_stride_ * i,
                         bias_ptr_ + 4 * i * thread_oc4_stride_, cur_oc4, matmul_param_->row_, conv_param_->act_type_);
    }
  }

  return true;
}
}  // namespace mindspore::kernel
