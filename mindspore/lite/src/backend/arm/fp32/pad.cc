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

#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/fp32/pad.h"
#include "src/backend/arm/opclib/arg_min_max.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Pad;

namespace mindspore::kernel {
namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
constexpr int kInputRank = 4;
constexpr int kPaddingsSize = 8;
}  // namespace

int PadCPUKernel::Init() {
  if (inputs_.size() != kInputNum || outputs_.size() != kOutputNum) {
    MS_LOG(ERROR) << "Pad input size should be " << kInputNum << ", got " << inputs_.size() << ", output size should be"
                  << kOutputNum << ", got " << outputs_.size();
    return RET_ERROR;
  }

  auto input = inputs_.at(0);
  auto rank = input->shape().size();
  if (rank != kInputRank) {
    MS_LOG(ERROR) << "Pad input rank should be " << kInputRank << ", got " << rank;
    return RET_ERROR;
  }

  auto param = (PadParameter *)opParameter;
  if (param == nullptr) {
    return RET_NULL_PTR;
  }
  for (int i = 0; i < kPaddingsSize; i++) {
    paddings_.push_back(param->paddings[i]);
  }
  paddings_size_ = param->ori_size_;
  if (paddings_size_ != rank * 2) {
    MS_LOG(ERROR) << "Pad op paddings size should be 2*input_rank: " << 2 * rank << " but got " << paddings_size_;
    return RET_ERROR;
  }

  for (auto pad : paddings_) {
    if (pad < 0) {
      MS_LOG(ERROR) << "Pad op paddings should be >= 0, but got ", pad;
      return RET_ERROR;
    }
  }

  return RET_OK;
}

int PadCPUKernel::Run() {
  auto input = inputs_.at(0);
  MS_EXCEPTION_IF_NULL(input);
  auto output = outputs_.at(0);

  auto input_data = reinterpret_cast<float *>(input->Data());
  auto output_data = reinterpret_cast<float *>(output->Data());
  auto input_shape = input->shape().data();
  auto output_shape = output->shape().data();
  int output_size = 1;
  for (auto dim : output->shape()) {
    output_size *= dim;
  }

  Pad(input_data, output_data, input_shape, output_shape, output_size, paddings_.data());
  return RET_OK;
}

kernel::LiteKernel *CpuPadFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                            const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                            const lite::Context *ctx, const kernel::KernelKey &desc) {
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "Pad opParameter is nullptr!";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) PadCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new PadCPUKernul failed.";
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

REG_KERNEL(kCPU, PrimitiveType_Pad, CpuPadFp32KernelCreator)
}  // namespace mindspore::kernel