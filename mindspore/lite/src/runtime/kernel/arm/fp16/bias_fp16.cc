/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <vector>
#include "include/errorcode.h"
#include "schema/model_generated.h"
#include "src/runtime/kernel/arm/fp16/bias_fp16.h"
#include "src/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BiasAdd;

namespace mindspore::kernel {
void BiasCPUFp16Kernel::FreeBuffer() {
  if (tile_in_ != nullptr) {
    free(tile_in_);
    tile_in_ = nullptr;
  }
  if (tile_bias_ != nullptr) {
    free(tile_bias_);
    tile_bias_ = nullptr;
  }
  if (data_type_ == kNumberTypeFloat32 && fp16_bias_ != nullptr) {
    free(fp16_bias_);
    fp16_bias_ = nullptr;
  }
}

int BiasCPUFp16Kernel::ReSize() {
  auto dims = in_tensors_.at(0)->shape();
  bias_param_->ndim_ = dims.size();
  if (bias_param_->ndim_ < 1 || bias_param_->ndim_ > 5) {
    MS_LOG(ERROR) << "input shape is invalid";
    return RET_ERROR;
  }
  for (size_t i = 0; i < bias_param_->ndim_; i++) {
    bias_param_->in_shape0_[i] = dims[i];
    bias_param_->in_shape1_[i] = 1;
    bias_param_->out_shape_[i] = dims[i];
  }
  bias_param_->in_shape1_[bias_param_->ndim_ - 1] = dims[bias_param_->ndim_ - 1];
  return RET_OK;
}

int BiasCPUFp16Kernel::Run() {
  auto in = reinterpret_cast<float16_t *>(in_tensors_.at(0)->MutableData());
  auto out = reinterpret_cast<float16_t *>(out_tensors_.at(0)->MutableData());
  BroadcastAddFp16(in, fp16_bias_, tile_in_, tile_bias_, out, data_size_, bias_param_);
  return RET_OK;
}

BiasCPUFp16Kernel::~BiasCPUFp16Kernel() { FreeBuffer(); }

int BiasCPUFp16Kernel::Init() {
  auto bias_tensor = in_tensors_.at(1);
  data_type_ = bias_tensor->data_type();
  MS_ASSERT(data_type_ == kNumberTypeFloat32 || data_type_ == kNumberTypeFloat16);
  if (data_type_ == kNumberTypeFloat32) {
    fp16_bias_ = reinterpret_cast<float16_t *>(malloc(bias_tensor->ElementsNum() * sizeof(float16_t)));
    if (fp16_bias_ == nullptr) {
      MS_LOG(ERROR) << "Malloc fp16_bias_ failed.";
      return RET_NULL_PTR;
    }
    float *origin_data = reinterpret_cast<float *>(bias_tensor->data_c());
    for (size_t i = 0; i < bias_tensor->ElementsNum(); ++i) {
      fp16_bias_[i] = (float16_t)origin_data[i];
    }
  } else {
    fp16_bias_ = reinterpret_cast<float16_t *>(bias_tensor->data_c());
  }
  data_size_ = in_tensors_.at(0)->ElementsNum();
  tile_in_ = reinterpret_cast<float16_t *>(malloc(data_size_ * sizeof(float16_t)));
  tile_bias_ = reinterpret_cast<float16_t *>(malloc(data_size_ * sizeof(float16_t)));
  if (tile_in_ == nullptr || tile_bias_ == nullptr) {
    MS_LOG(ERROR) << "Memory tile_in_ or tile_bias_ failed";
    return RET_NULL_PTR;
  }
  if (!InferShapeDone()) {
    return RET_OK;
  }

  return ReSize();
}

REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_BiasAdd, LiteKernelCreator<BiasCPUFp16Kernel>)
}  // namespace mindspore::kernel
