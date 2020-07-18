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

#include "src/backend/arm/fp32/fullconnection.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_FullConnection;

namespace mindspore::kernel {
int FullconnectionCPUKernel::ReSize() { return RET_OK; }

int FullconnectionCPUKernel::Run() {
  auto a_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto b_ptr = reinterpret_cast<float *>(inputs_.at(1)->Data());
  auto bias_ptr = reinterpret_cast<float *>(inputs_.at(2)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  if (fc_param_->a_transpose_) {
    RowMajor2Row8Major(a_ptr, a_c8_ptr_, fc_param_->deep_, fc_param_->row_);
  } else {
    RowMajor2Col8Major(a_ptr, a_c8_ptr_, fc_param_->row_, fc_param_->deep_);
  }

  if (fc_param_->b_transpose_) {
    RowMajor2Col8Major(b_ptr, b_r8_ptr_, fc_param_->col_, fc_param_->deep_);
  } else {
    RowMajor2Row8Major(b_ptr, b_r8_ptr_, fc_param_->deep_, fc_param_->col_);
  }

#if defined(MS_USE_NEON)
  MatMulFloatNeon64(a_c8_ptr_, b_r8_ptr_, c_c8x8_ptr_, bias_ptr, fc_param->maxf_, fc_param->minf_, fc_param->deep_,
                    fc_pfaram->row_8_, fc_param->col_8_);
#else
  fc(a_c8_ptr_, b_r8_ptr_, bias_ptr, c_c8x8_ptr_, fc_param_);
#endif

  RowCol8x8Major2RowMajor(c_c8x8_ptr_, output_ptr, fc_param_->row_, fc_param_->col_);
  return RET_OK;
}

int FullconnectionCPUKernel::Init() {
  fc_param_->row_ = (inputs_[0]->shape())[0];
  fc_param_->col_ = (inputs_[1]->shape())[1];
  fc_param_->deep_ = (inputs_[1]->shape())[0];

  fc_param_->row_8_ = UP_ROUND(fc_param_->row_, 8);
  fc_param_->col_8_ = UP_ROUND(fc_param_->col_, 8);

  bias_ptr_ = (float *)malloc(fc_param_->col_8_ * sizeof(float));
  memset(bias_ptr_, 0, fc_param_->col_8_ * sizeof(float));
  if (inputs_.size() == 3) {
    memcpy(bias_ptr_, inputs_[2]->Data(), fc_param_->col_ * sizeof(float));
  }

  a_c8_ptr_ = (float *)malloc(fc_param_->row_8_ * fc_param_->deep_ * sizeof(float));
  memset(a_c8_ptr_, 0, fc_param_->row_8_ * fc_param_->deep_ * sizeof(float));

  b_r8_ptr_ = (float *)malloc(fc_param_->col_8_ * fc_param_->deep_ * sizeof(float));
  memset(b_r8_ptr_, 0, fc_param_->col_8_ * fc_param_->deep_ * sizeof(float));

  c_c8x8_ptr_ = (float *)malloc(fc_param_->row_8_ * fc_param_->col_8_ * sizeof(float));
  memset(c_c8x8_ptr_, 0, fc_param_->row_8_ * fc_param_->col_8_ * sizeof(float));
  return RET_OK;
}

kernel::LiteKernel *CpuFullConnectionFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                       const std::vector<tensor::Tensor *> &outputs,
                                                       OpParameter *opParameter, const lite::Context *ctx,
                                                       const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == schema::PrimitiveType_FullConnection);
  auto *kernel = new (std::nothrow) FullconnectionCPUKernel(opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_FullConnection, CpuFullConnectionFp32KernelCreator)
}  // namespace mindspore::kernel
