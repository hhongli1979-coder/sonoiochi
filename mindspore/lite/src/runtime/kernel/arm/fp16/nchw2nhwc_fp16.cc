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

#include "src/runtime/kernel/arm/fp16/nchw2nhwc_fp16.h"
#include "nnacl/fp16/cast_fp16.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Nchw2Nhwc;

namespace mindspore::kernel {
int Nchw2NhwcFp16CPUKernel::Init() { return RET_OK; }

int Nchw2NhwcFp16CPUKernel::ReSize() { return RET_OK; }

int Nchw2NhwcFp16CPUKernel::Run() {
  auto prepare_ret = Prepare();
  if (prepare_ret != RET_OK) {
    MS_LOG(ERROR) << "Prepare fail!ret: " << prepare_ret;
    return prepare_ret;
  }
  auto in_tensor = in_tensors_[0];
  auto out_tensor = out_tensors_[0];

  if (in_tensor->shape().size() == 4) {
    if ((in_tensor->data_type() == kNumberTypeFloat16) && (out_tensor->data_type() == kNumberTypeFloat16)) {
      PackNCHWToNHWCFp16(in_tensor->Data(), out_tensor->Data(), out_tensor->Batch(),
                         out_tensor->Height() * out_tensor->Width(), out_tensor->Channel());
    } else if ((in_tensor->data_type() == kNumberTypeFloat16) && (out_tensor->data_type() == kNumberTypeFloat32)) {
      input_ptr_ = reinterpret_cast<float *>(context_->allocator->Malloc(in_tensor->ElementsNum() * sizeof(float)));
      if (input_ptr_ == nullptr) {
        MS_LOG(ERROR) << "Memory allocation failed";
        return RET_ERROR;
      }
      Float16ToFloat32(reinterpret_cast<float16_t *>(in_tensor->Data()), reinterpret_cast<float *>(input_ptr_),
                       in_tensor->ElementsNum());
      PackNCHWToNHWCFp32(input_ptr_, out_tensor->Data(), out_tensor->Batch(),
                         out_tensor->Height() * out_tensor->Width(), out_tensor->Channel());
    } else if ((in_tensor->data_type() == kNumberTypeFloat32) && (out_tensor->data_type() == kNumberTypeFloat16)) {
      input_ptr_ =
        reinterpret_cast<float16_t *>(context_->allocator->Malloc(in_tensor->ElementsNum() * sizeof(float16_t)));
      if (input_ptr_ == nullptr) {
        MS_LOG(ERROR) << "Memory allocation failed";
        return RET_ERROR;
      }
      Float32ToFloat16(reinterpret_cast<float *>(in_tensor->Data()), reinterpret_cast<float16_t *>(input_ptr_),
                       in_tensor->ElementsNum());
      PackNCHWToNHWCFp16(in_tensor->Data(), out_tensor->Data(), out_tensor->Batch(),
                         out_tensor->Height() * out_tensor->Width(), out_tensor->Channel());
    } else if ((in_tensor->data_type() == kNumberTypeFloat32) && (out_tensor->data_type() == kNumberTypeFloat32)) {
      PackNCHWToNHWCFp32(in_tensor->Data(), out_tensor->Data(), out_tensor->Batch(),
                         out_tensor->Height() * out_tensor->Width(), out_tensor->Channel());
    } else {
      MS_LOG(ERROR) << "data type error! input data type: " << in_tensor->data_type()
                    << " output data type: " << out_tensor->data_type();
      return RET_ERROR;
    }
  } else {
    if ((in_tensor->data_type() == kNumberTypeFloat16) && (out_tensor->data_type() == kNumberTypeFloat16)) {
      memcpy(out_tensor->Data(), in_tensor->Data(), in_tensor->ElementsNum() * sizeof(float16_t));
    } else if ((in_tensor->data_type() == kNumberTypeFloat32) && (out_tensor->data_type() == kNumberTypeFloat32)) {
      memcpy(out_tensor->Data(), in_tensor->Data(), in_tensor->ElementsNum() * sizeof(float));
    } else if ((in_tensor->data_type() == kNumberTypeFloat16) && (out_tensor->data_type() == kNumberTypeFloat32)) {
      Float16ToFloat32(reinterpret_cast<float16_t *>(in_tensor->Data()), reinterpret_cast<float *>(out_tensor->Data()),
                       in_tensor->ElementsNum());
    } else if ((in_tensor->data_type() == kNumberTypeFloat32) && (out_tensor->data_type() == kNumberTypeFloat16)) {
      Float32ToFloat16(reinterpret_cast<float *>(in_tensor->Data()), reinterpret_cast<float16_t *>(out_tensor->Data()),
                       in_tensor->ElementsNum());
    } else {
      MS_LOG(ERROR) << "data type error! input data type: " << in_tensor->data_type()
                    << " output data type: " << out_tensor->data_type();
      return RET_ERROR;
    }
  }
  if (input_ptr_ != nullptr) {
    context_->allocator->Free(input_ptr_);
    input_ptr_ = nullptr;
  }
  return RET_OK;
}

kernel::LiteKernel *CpuNchw2NhwcFp16KernelCreator(const std::vector<lite::tensor::Tensor *> &inputs,
                                                  const std::vector<lite::tensor::Tensor *> &outputs,
                                                  OpParameter *opParameter, const lite::Context *ctx,
                                                  const kernel::KernelKey &desc,
                                                  const mindspore::lite::PrimitiveC *primitive) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Nchw2Nhwc);
  auto *kernel = new (std::nothrow) Nchw2NhwcFp16CPUKernel(opParameter, inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new Nchw2NhwcFp16CPUKernel fail!";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_Nchw2Nhwc, CpuNchw2NhwcFp16KernelCreator)
}  // namespace mindspore::kernel
