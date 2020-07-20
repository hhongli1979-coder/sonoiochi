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

#include "src/backend/arm/fp32/resize.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/opclib/resize.h"
#include "src/backend/arm/base/common.h"
#include "src/backend/arm/opclib/pack.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_INVALID_OP_ATTR;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
constexpr int kRank = 4;
}  // namespace

int ResizeCPUKernel::Init() {
  auto parameter = reinterpret_cast<ResizeParameter *>(opParameter);
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "cast ResizeParameter failed.";
    return RET_NULL_PTR;
  }
  method_ = parameter->method_;
  if (method_ != schema::ResizeMethod_BILINEAR && method_ != schema::ResizeMethod_NEAREST_NEIGHBOR) {
    MS_LOG(ERROR) << "Resize method should be bilinear or nearest_neighbor, but got " << method_;
    return RET_INVALID_OP_ATTR;
  }
  new_height_ = parameter->new_height_;
  if (new_height_ < 1) {
    MS_LOG(ERROR) << "Resize new_height should >= 1, but got " << new_height_;
    return RET_INVALID_OP_ATTR;
  }
  new_width_ = parameter->new_width_;
  if (new_width_ < 1) {
    MS_LOG(ERROR) << "Resize new_width should >= 1, but got " << new_width_;
    return RET_INVALID_OP_ATTR;
  }
  align_corners_ = parameter->align_corners_;
  preserve_aspect_ratio = parameter->preserve_aspect_ratio_;
  if (preserve_aspect_ratio) {
    MS_LOG(ERROR) << "Resize currently not support preserve_aspect_ratio true";
    return RET_ERROR;
  }

  if (inputs_.size() != kInputNum) {
    MS_LOG(ERROR) << "Resize input num should be " << kInputNum << ", but got " << inputs_.size();
    return RET_ERROR;
  }
  auto input = inputs_.at(0);
  if (input == nullptr) {
    return RET_NULL_PTR;
  }
  auto input_type = input->data_type();
  auto input_shape = input->shape();
  auto input_format = input->GetFormat();
  schema::Format execute_format = schema::Format_NC4HW4;
  if (input_format != execute_format) {
    layout_convertor_ = LayoutTransform(input_type, input_format, execute_format);
  }

  if (outputs_.size() != kOutputNum) {
    MS_LOG(ERROR) << "Resize output num should be " << kOutputNum << ", but got " << outputs_.size();
    return RET_ERROR;
  }
  auto output = outputs_.at(0);
  if (output == nullptr) {
    return RET_NULL_PTR;
  }
  output->SetFormat(schema::Format_NC4HW4);

  return RET_OK;
}

int ResizeCPUKernel::Run() {
  auto input = inputs_.at(0);

  auto input_data = reinterpret_cast<float *>(input->Data());
  if (input_data == nullptr) {
    return RET_NULL_PTR;
  }
  auto input_shape = input->shape();
  MS_ASSERT(input_shape.size() == kRank);
  auto c4 = UP_DIV(input_shape[3], C4NUM);
  size_t c4_size = input_shape[0] * input_shape[1] * input_shape[2] * c4 * C4NUM;

  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());
  if (output_data == nullptr) {
    return RET_NULL_PTR;
  }

  int ret = 0;
  MS_ASSERT(context_ != nullptr);
  switch (method_) {
    case schema::ResizeMethod_BILINEAR: {
      if (layout_convertor_  != nullptr) {
        float *exec_input_data = (float *)context_->allocator->Malloc(c4_size * sizeof(float));
        layout_convertor_(input_data, exec_input_data, input_shape[0], input_shape[1] * input_shape[2], input_shape[3]);
        ret = ResizeBilinear(exec_input_data, output_data, inputs_[0]->shape().data(), outputs_[0]->shape().data(),
                             align_corners_, pid_, context_->threadNum);
        context_->allocator->Free(exec_input_data);
      } else {
        ret = ResizeBilinear(input_data, output_data, inputs_[0]->shape().data(), outputs_[0]->shape().data(),
                             align_corners_, pid_, context_->threadNum);
      }

      break;
    }
    case schema::ResizeMethod_NEAREST_NEIGHBOR: {
      // todo
      break;
    }
    case schema::ResizeMethod_UNKNOW:
    default: {
      MS_LOG(ERROR) << "Resize unknown method " << method_;
      return RET_ERROR;
    }
  }
  if (ret != OPCLIB_OK) {
    return RET_ERROR;
  }

  return RET_OK;
}

kernel::LiteKernel *CpuResizeFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::Context *ctx, const kernel::KernelKey &desc) {
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "Input opParameter is nullptr!";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) ResizeCPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new ResizeCPUKernel fail!";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }

  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Resize, CpuResizeFp32KernelCreator)
}  // namespace mindspore::kernel