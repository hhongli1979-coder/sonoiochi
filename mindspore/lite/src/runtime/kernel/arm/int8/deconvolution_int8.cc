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

#include "src/runtime/kernel/arm/int8/deconvolution_int8.h"
#include "src/runtime/kernel/arm/opclib/quantization/fixed_point.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_DeConv2D;

namespace mindspore::kernel {
DeConvInt8CPUKernel::~DeConvInt8CPUKernel() {
  if (weight_ptr_ != nullptr) {
    free(weight_ptr_);
    weight_ptr_ = nullptr;
  }
  if (post_add_ptr_ != nullptr) {
    free(post_add_ptr_);
    post_add_ptr_ = nullptr;
  }
  if (tmp_buffer_ != nullptr) {
    free(tmp_buffer_);
    tmp_buffer_ = nullptr;
  }
  if (input_ptr_ != nullptr) {
    free(input_ptr_);
    input_ptr_ = nullptr;
  }
  if (tmp_output_ != nullptr) {
    free(tmp_output_);
    tmp_output_ = nullptr;
  }
  if (convert_func_ != nullptr && nhwc_input_ != nullptr) {
    free(nhwc_input_);
    nhwc_input_ = nullptr;
  }
}

int DeConvInt8CPUKernel::ReSize() { return RET_OK; }

int DeConvInt8CPUKernel::InitParam() {
  conv_param_->conv_quant_arg_.real_multiplier_[0] = conv_param_->conv_quant_arg_.quant_args_[0][0].scale_ *
                                                     conv_param_->conv_quant_arg_.quant_args_[1][0].scale_ /
                                                     conv_param_->conv_quant_arg_.quant_args_[2][0].scale_;
  QuantizeMultiplier(conv_param_->conv_quant_arg_.real_multiplier_[0],
                     &(conv_param_->conv_quant_arg_.quant_multiplier_[0]),
                     &(conv_param_->conv_quant_arg_.right_shift_[0]));
  conv_param_->conv_quant_arg_.out_act_min_[0] = (conv_param_->is_relu_ || conv_param_->is_relu6_)
                                                   ? (conv_param_->conv_quant_arg_.quant_args_[2][0].zp_)
                                                   : (INT8_MIN);
  conv_param_->conv_quant_arg_.out_act_max_[0] = (conv_param_->is_relu6_)
                                                   ? (round(6 / conv_param_->conv_quant_arg_.quant_args_[2][0].scale_) +
                                                      conv_param_->conv_quant_arg_.quant_args_[2][0].zp_)
                                                   : (INT8_MAX);

  outputs_[0]->SetFormat(schema::Format_NHWC);

  convert_func_ = LayoutTransform(inputs_[0]->data_type(), inputs_[0]->GetFormat(), schema::Format_NHWC);
  if (convert_func_ == nullptr && inputs_[0]->GetFormat() != schema::Format_NHWC) {
    MS_LOG(ERROR) << "invalid input format for int8 deconv! src:" << inputs_[0]->GetFormat()
                  << " dst:" << schema::Format_NHWC;
    return RET_ERROR;
  }

  fc_param_ = new MatMulParameter();
  fc_param_->row_ = conv_param_->input_h_ * conv_param_->input_w_;
  fc_param_->deep_ = conv_param_->input_channel_;
  fc_param_->col_ = conv_param_->output_channel_ * conv_param_->kernel_h_ * conv_param_->kernel_w_;
  fc_param_->row_8_ = UP_ROUND(fc_param_->row_8_, C8NUM);
  fc_param_->col_8_ = UP_ROUND(fc_param_->col_8_, C8NUM);

  size_t oc8 = UP_DIV(conv_param_->output_channel_, C8NUM);
  thread_count_ = MSMIN(opParameter->thread_num_, oc8);
  thread_stride_ = UP_DIV(oc8, thread_count_);
  return RET_OK;
}

int DeConvInt8CPUKernel::InitBiasWeight() {
  /* post_add_ptr_: bias + output_zp */
  size_t size = UP_ROUND(conv_param_->output_channel_, C8NUM) * sizeof(int32_t);
  post_add_ptr_ = reinterpret_cast<int32_t *>(malloc(size));
  if (post_add_ptr_ == nullptr) {
    MS_LOG(ERROR) << "deconv int8 malloc post_add_ptr_ error!";
    return RET_ERROR;
  }
  memset(post_add_ptr_, 0, size);

  int32_t output_zp = conv_param_->conv_quant_arg_.quant_args_[2][0].zp_;
  int32_t multiplier = conv_param_->conv_quant_arg_.quant_multiplier_[0];
  int32_t shift = conv_param_->conv_quant_arg_.right_shift_[0];
  int32_t *bias = reinterpret_cast<int32_t *>(inputs_[0]->Data());
  for (int c = 0; c < conv_param_->output_channel_; c++) {
    post_add_ptr_[c] = MultiplyByQuantizedMultiplier(bias[c], multiplier, shift) + output_zp;
  }

  /* weight:  ichwoc(nhwc)  ->  oc8 * h * w * inc * 8 */
  size = conv_param_->kernel_w_ * conv_param_->kernel_h_ * UP_ROUND(conv_param_->output_channel_, C8NUM) *
         conv_param_->input_channel_ * sizeof(int8_t);
  weight_ptr_ = reinterpret_cast<int8_t *>(malloc(size));
  if (weight_ptr_ == nullptr) {
    MS_LOG(ERROR) << "deconv int8 malloc weight_ptr_ error!";
    return RET_ERROR;
  }
  memset(weight_ptr_, 0, size);
  PackNHWCToC8HWN8Int8(inputs_[1]->Data(), weight_ptr_, conv_param_->input_channel_,
                       conv_param_->kernel_h_ * conv_param_->kernel_w_, conv_param_->output_channel_);
  return RET_OK;
}

int DeConvInt8CPUKernel::InitData() {
  int size = UP_ROUND(conv_param_->input_h_ * conv_param_->input_w_, C8NUM) * conv_param_->input_channel_;
  input_ptr_ = reinterpret_cast<int8_t *>(malloc(size * sizeof(int8_t)));
  if (input_ptr_ == nullptr) {
    return RET_MEMORY_FAILED;
  }
  memset(input_ptr_, 0, size * sizeof(int8_t));

  if (convert_func_ != nullptr) {
    size = inputs_[0]->ElementsNum();
    nhwc_input_ = reinterpret_cast<int8_t *>(malloc(size * sizeof(int8_t)));
    if (nhwc_input_ == nullptr) {
      return RET_MEMORY_FAILED;
    }
  }

  size = UP_ROUND(conv_param_->input_h_ * conv_param_->input_w_, C8NUM) *
         UP_ROUND(conv_param_->kernel_w_ * conv_param_->kernel_h_ * conv_param_->output_channel_, C8NUM);
  tmp_buffer_ = reinterpret_cast<int32_t *>(malloc(size * sizeof(int32_t)));
  if (tmp_buffer_ == nullptr) {
    return RET_MEMORY_FAILED;
  }

  size = UP_ROUND(conv_param_->output_channel_, C8NUM) * conv_param_->output_h_ * conv_param_->output_w_;
  tmp_output_ = reinterpret_cast<int32_t *>(malloc(size * sizeof(int32_t)));
  if (tmp_output_ == nullptr) {
    return RET_MEMORY_FAILED;
  }

  return RET_OK;
}

int DeConvInt8CPUKernel::Init() {
  int error_code = ConvolutionBaseCPUKernel::Init();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "deconv int8 base init error!";
    return error_code;
  }

  error_code = InitParam();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "deconv int8 InitParam error!";
    return error_code;
  }

  error_code = InitBiasWeight();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "deconv int8 InitBiasWeight error!";
    return error_code;
  }

  error_code = InitData();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "deconv int8 InitData error!";
    return error_code;
  }
  return RET_OK;
}

void DeConvInt8CPUKernel::InitInputBuf(int8_t *src_in) {
  if (convert_func_ == nullptr) {
    nhwc_input_ = src_in;
  } else {
    convert_func_(src_in, nhwc_input_, conv_param_->input_batch_, conv_param_->input_h_ * conv_param_->input_w_,
                  conv_param_->input_channel_);
  }
  return;
}

int DeConvInt8Run(int task_id, LiteParallelGroupEnv *penv, void *cdata) {
  auto deconv = reinterpret_cast<DeConvInt8CPUKernel *>(cdata);
  auto error_code = deconv->DoDeconv(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "DeConvInt8Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int DeConvInt8PostFuncRun(int task_id, LiteParallelGroupEnv *penv, void *cdata) {
  auto deconv = reinterpret_cast<DeConvInt8CPUKernel *>(cdata);
  auto error_code = deconv->DoPostFunc(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "DeConvInt8PostFuncRun error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int DeConvInt8CPUKernel::DoDeconv(int task_id) {
  DeConvInt8(input_ptr_, weight_ptr_, tmp_buffer_, fc_param_, conv_param_);
  return RET_OK;
}

int DeConvInt8CPUKernel::DoPostFunc(int task_id) {
  DeConvPostInt8(tmp_buffer_, post_add_ptr_, tmp_output_, output_ptr_, UP_DIV(conv_param_->output_channel_, 8),
                 conv_param_);
  return RET_OK;
}

int DeConvInt8CPUKernel::Run() {
  int8_t *src_in = reinterpret_cast<int8_t *>(inputs_[0]->Data());
  int8_t *src_out = reinterpret_cast<int8_t *>(outputs_[0]->Data());

  InitInputBuf(src_in);

  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    RowMajor2Col8MajorInt8(nhwc_input_ + batch_index * fc_param_->row_ * conv_param_->input_channel_, input_ptr_,
                           fc_param_->row_, fc_param_->deep_);
    output_ptr_ = src_out + batch_index * fc_param_->col_;

    for (int i = 0; i < thread_count_; i++) {
      DoDeconv(i);
    }

    for (int i = 0; i < thread_count_; i++) {
      DoPostFunc(i);
    }
  }

  return RET_OK;
}
}  // namespace mindspore::kernel
