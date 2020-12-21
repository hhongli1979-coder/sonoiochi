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

#include "src/runtime/kernel/arm/fp32/deconvolution_fp32.h"
#include "src/runtime/kernel/arm/fp32/deconvolution_winograd_fp32.h"
#include "src/runtime/runtime_api.h"
#include "src/runtime/kernel/arm/base/dequant.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_DeConv2D;

namespace mindspore::kernel {
int DeConvFp32Run(void *cdata, int task_id) {
  auto deconv = reinterpret_cast<DeConvolutionCPUKernel *>(cdata);
  deconv->DoDeconv(task_id);
  return RET_OK;
}
int DeConvPostFp32Run(void *cdata, int task_id) {
  auto deconv = reinterpret_cast<DeConvolutionCPUKernel *>(cdata);
  deconv->DeDeconvPost(task_id);
  return RET_OK;
}

DeConvolutionCPUKernel::~DeConvolutionCPUKernel() {
  if (matmul_param_ != nullptr) {
    delete matmul_param_;
    matmul_param_ = nullptr;
  }
  if (weight_ptr_ != nullptr) {
    free(weight_ptr_);
    weight_ptr_ = nullptr;
  }
  return;
}

void DeConvolutionCPUKernel::InitPlatForm() {
#ifdef ENABLE_AVX
  row_tile_ = C6NUM;
  col_tile_ = C16NUM;
  input_transform = RowMajor2Row6Major;
  weight_transform_ = RowMajor2Col16Major;
#elif defined(ENABLE_ARM32)
  row_tile_ = C12NUM;
  col_tile_ = C4NUM;
  input_transform = RowMajor2Row12Major;
  weight_transform_ = RowMajor2Col4Major;
#elif defined(ENABLE_SSE)
  row_tile_ = C6NUM;
  col_tile_ = C16NUM;
  input_transform = RowMajor2Row6Major;
  weight_transform_ = RowMajor2Col16Major;
#else
  row_tile_ = C12NUM;
  col_tile_ = C8NUM;
  weight_transform_ = RowMajor2Row8Major;
  input_transform = RowMajor2Col12Major;
#endif
  return;
}

int DeConvolutionCPUKernel::ReSize() {
  ConvolutionBaseCPUKernel::Init();

  int error_code = InitParam();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "deconv InitParam error!ret: " << error_code;
    return error_code;
  }
  return RET_OK;
}

int DeConvolutionCPUKernel::InitWeightBias() {
  auto weight_tensor = in_tensors_.at(kWeightIndex);
  auto input_channel = weight_tensor->Batch();
  auto output_channel = weight_tensor->Channel();
  auto kernel_h_ = weight_tensor->Height();
  auto kernel_w_ = weight_tensor->Width();

  bias_data_ = malloc(UP_ROUND(output_channel, C4NUM) * sizeof(float));
  if (bias_data_ == nullptr) {
    MS_LOG(ERROR) << "deconv malloc bias_data_ error!";
    return RET_ERROR;
  }
  memset(bias_data_, 0, UP_ROUND(output_channel, C4NUM) * sizeof(float));
  if (in_tensors_.size() == 3) {
    memcpy(bias_data_, in_tensors_.at(2)->data_c(), output_channel * sizeof(float));
  }

  size_t weight_pack_size = input_channel * UP_ROUND(output_channel * kernel_h_ * kernel_w_, col_tile_) * sizeof(float);
  weight_ptr_ = reinterpret_cast<float *>(malloc(weight_pack_size));
  if (weight_ptr_ == nullptr) {
    MS_LOG(ERROR) << "deconv malloc weight_ptr_ error!";
    return RET_ERROR;
  }
  memset(weight_ptr_, 0, weight_pack_size);
  float *src_weight = reinterpret_cast<float *>(in_tensors_.at(1)->data_c());
  weight_transform_(src_weight, weight_ptr_, input_channel, output_channel * kernel_h_ * kernel_w_);
  return RET_OK;
}

int DeConvolutionCPUKernel::InitParam() {
  kernel_plane_ = conv_param_->kernel_w_ * conv_param_->kernel_h_;
  output_plane_ = conv_param_->output_h_ * conv_param_->output_w_;

  matmul_param_->row_ = conv_param_->input_h_ * conv_param_->input_w_;
  matmul_param_->deep_ = conv_param_->input_channel_;
  matmul_param_->col_ = conv_param_->output_channel_ * kernel_plane_;

  thread_count_ihw_ = MSMIN(op_parameter_->thread_num_, UP_DIV(matmul_param_->row_, row_tile_));
  thread_count_ohw_ = MSMIN(op_parameter_->thread_num_, output_plane_);
  return RET_OK;
}

int DeConvolutionCPUKernel::DoDeconv(int task_id) {
  int stride = UP_DIV(UP_DIV(matmul_param_->row_, row_tile_), thread_count_ihw_);
  int res_ihw = matmul_param_->row_ - task_id * stride * row_tile_;
  int cur_ihw = MSMIN(res_ihw, stride * row_tile_);
  if (cur_ihw <= 0) {
    return RET_OK;
  }
  size_t ihw_start = task_id * stride * row_tile_;
  size_t ihw_count = cur_ihw;

  float *src_in = input_ptr_ + ihw_start * conv_param_->input_channel_;
  float *pack_in = pack_input_ + ihw_start * conv_param_->input_channel_;
  float *matmul_out = matmul_result_ + ihw_start * matmul_param_->col_;

  input_transform(src_in, pack_in, ihw_count, conv_param_->input_channel_);
  MatMulOpt(pack_in, weight_ptr_, matmul_out, nullptr, ActType_No, matmul_param_->deep_, ihw_count, matmul_param_->col_,
            matmul_param_->col_, OutType_Nhwc);

  std::unique_lock<std::mutex> deconv_merge_lock(lock_);
  DeconvMerge(matmul_result_, output_ptr_, ihw_start, ihw_start + ihw_count, conv_param_);
  return RET_OK;
}

int DeConvolutionCPUKernel::DeDeconvPost(int task_id) {
  int stride = UP_DIV(output_plane_, thread_count_ohw_);
  int rest_plane = output_plane_ - task_id * stride;
  int current_plane = MSMIN(rest_plane, stride);
  if (current_plane <= 0) {
    return RET_OK;
  }
  PostFuncBiasReluC(output_ptr_ + task_id * stride * conv_param_->output_channel_,
                    reinterpret_cast<float *>(bias_data_), current_plane, conv_param_->output_channel_,
                    conv_param_->act_type_);
  return RET_OK;
}

int DeConvolutionCPUKernel::Init() {
  matmul_param_ = new (std::nothrow) MatMulParameter();
  if (matmul_param_ == nullptr) {
    MS_LOG(ERROR) << "Memory allocation failed";
    return RET_ERROR;
  }
  int error_code = InitWeightBias();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "deconv InitWeightBias error!ret: " << error_code;
    return error_code;
  }
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

void DeConvolutionCPUKernel::FreeRunBuf() {
  if (matmul_result_ != nullptr) {
    ctx_->allocator->Free(matmul_result_);
    matmul_result_ = nullptr;
  }
  if (pack_input_ != nullptr) {
    ctx_->allocator->Free(pack_input_);
    pack_input_ = nullptr;
  }
  return;
}

int DeConvolutionCPUKernel::InitRunBuf() {
  matmul_result_ =
    reinterpret_cast<float *>(ctx_->allocator->Malloc(matmul_param_->row_ * matmul_param_->col_ * sizeof(float)));
  if (matmul_result_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc matmul_result_ error!";
    return RET_NULL_PTR;
  }

  pack_input_ = reinterpret_cast<float *>(
    ctx_->allocator->Malloc(UP_ROUND(matmul_param_->row_, row_tile_) * matmul_param_->deep_ * sizeof(float)));
  if (pack_input_ == nullptr) {
    MS_LOG(ERROR) << "deconv Malloc pack_input_ error!";
    return RET_ERROR;
  }
  return RET_OK;
}

int DeConvolutionCPUKernel::Run() {
  float *src_in = reinterpret_cast<float *>(in_tensors_[0]->data_c());
  float *src_out = reinterpret_cast<float *>(out_tensors_[0]->data_c());

  int error_code = InitRunBuf();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "deconv fp32 InitRunBuf error! error_code[" << error_code << "]";
    FreeRunBuf();
    return error_code;
  }

  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    input_ptr_ = src_in + batch_index * matmul_param_->row_ * conv_param_->input_channel_;
    output_ptr_ = src_out + batch_index * output_plane_ * conv_param_->output_channel_;

    ::memset(output_ptr_, 0, output_plane_ * conv_param_->output_channel_ * sizeof(float));
    ParallelLaunch(this->context_->thread_pool_, DeConvFp32Run, this, thread_count_ihw_);

    /* post bias activate in nhwc format */
    ParallelLaunch(this->context_->thread_pool_, DeConvPostFp32Run, this, thread_count_ohw_);
  }

  FreeRunBuf();
  return RET_OK;
}

kernel::LiteKernel *CpuDeConvFp32KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                               const std::vector<lite::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::InnerContext *ctx, const kernel::KernelKey &desc,
                                               const mindspore::lite::PrimitiveC *primitive) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_DeConv2D);
  auto *weight_tensor = inputs.at(kWeightIndex);
  auto *restore_data = weight_tensor->data_c();
  auto restore_type = weight_tensor->data_type();
  bool dequant_flag =
    !weight_tensor->quant_params().empty() && weight_tensor->quant_params().front().inited && restore_data != nullptr;
  if (dequant_flag) {
    auto *dequant_weight = kernel::DequantUtil::DequantWeight(weight_tensor);
    if (dequant_weight == nullptr) {
      MS_LOG(ERROR) << "dequant data is nullptr.";
      free(opParameter);
      return nullptr;
    }
    weight_tensor->set_data(dequant_weight);
  }

  kernel::LiteKernel *kernel;
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  if ((conv_param->stride_h_ != 1 || conv_param->stride_w_ != 1) &&
      (conv_param->dilation_w_ == 1 && conv_param->dilation_h_ == 1)) {
    kernel = new (std::nothrow) kernel::DeConvolutionWinogradCPUKernel(opParameter, inputs, outputs, ctx, primitive);
  } else {
    kernel = new (std::nothrow) kernel::DeConvolutionCPUKernel(opParameter, inputs, outputs, ctx, primitive);
  }

  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    if (dequant_flag) {
      weight_tensor->FreeData();
      weight_tensor->set_data(restore_data);
      weight_tensor->set_data_type(restore_type);
    }
    free(opParameter);
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    if (dequant_flag) {
      weight_tensor->FreeData();
      weight_tensor->set_data(restore_data);
      weight_tensor->set_data_type(restore_type);
    }
    delete kernel;
    return nullptr;
  }

  if (dequant_flag) {
    weight_tensor->FreeData();
    weight_tensor->set_data(restore_data);
    weight_tensor->set_data_type(restore_type);
  }

  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_DeConv2D, CpuDeConvFp32KernelCreator)
}  // namespace mindspore::kernel
