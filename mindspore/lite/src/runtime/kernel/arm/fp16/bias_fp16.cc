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

#include "src/runtime/kernel/arm/fp16/bias_fp16.h"
#include <vector>
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BiasAdd;

namespace mindspore::kernel {
int BiasFp16CPUKernel::Run() {
  input_fp16_ptr_ = ConvertInputFp32toFp16(in_tensors_.at(0), context_);
  bias_fp16_ptr_ = ConvertInputFp32toFp16(in_tensors_.at(1), context_);
  if (input_fp16_ptr_ == nullptr || bias_fp16_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Bias Fp16 input or output is nullptr";
    FreeTmpBuffer();
    return RET_ERROR;
  }
  auto out = reinterpret_cast<float16_t *>(out_tensors_.at(0)->data_c());
  size_t data_size = in_tensors_.at(0)->ElementsNum();
  MS_ASSERT(context_->allocator != nullptr);
  float16_t *tile_in = reinterpret_cast<float16_t *>(context_->allocator->Malloc(data_size * sizeof(float16_t)));
  float16_t *tile_bias = reinterpret_cast<float16_t *>(context_->allocator->Malloc(data_size * sizeof(float16_t)));
  if (tile_in == nullptr || tile_bias == nullptr) {
    MS_LOG(ERROR) << "Memory allocation failed";
    context_->allocator->Free(tile_in);
    context_->allocator->Free(tile_bias);
    return RET_ERROR;
  }
  BroadcastAddFp16(input_fp16_ptr_, bias_fp16_ptr_, tile_in, tile_bias, out, data_size, bias_param_);
  context_->allocator->Free(tile_in);
  context_->allocator->Free(tile_bias);
  FreeTmpBuffer();
  return RET_OK;
}

void BiasFp16CPUKernel::FreeTmpBuffer() {
  if (in_tensors_.at(0)->data_type() == kNumberTypeFloat32) {
    if (input_fp16_ptr_ != nullptr) {
      context_->allocator->Free(input_fp16_ptr_);
      input_fp16_ptr_ = nullptr;
    }
  }

  if (in_tensors_.at(1)->data_type() == kNumberTypeFloat32) {
    if (bias_fp16_ptr_ != nullptr) {
      context_->allocator->Free(bias_fp16_ptr_);
      bias_fp16_ptr_ = nullptr;
    }
  }
}

REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_BiasAdd, LiteKernelCreator<BiasFp16CPUKernel>)
}  // namespace mindspore::kernel
