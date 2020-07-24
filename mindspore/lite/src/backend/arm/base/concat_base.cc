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
#include "src/backend/arm/base/concat_base.h"
#include <vector>
#include "src/backend/arm/int8/concat_int8.h"
#include "src/backend/arm/fp32/concat.h"
#include "src/backend/arm/opclib/fp32/concat.h"
#include "schema/model_generated.h"
#include "src/kernel_factory.h"
#include "include/errorcode.h"
#include "include/context.h"
#include "src/backend/arm/base/common.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Concat;

namespace mindspore::kernel {
int ConcatBaseCPUKernel::Init() {
  // todo
  auto param = reinterpret_cast<ConcatParameter *>(opParameter);
  param->op_parameter_.thread_num_ = thread_count_;
  auto input_shape = inputs_[0]->shape();
  axis_ = param->axis_ > 0 ? param->axis_ : input_shape.size() + param->axis_;
  return RET_OK;
}

kernel::LiteKernel *CpuConcatInt8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const Context *ctx) {
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "Input opParameter is nullptr!";
    return nullptr;
  }
  MS_ASSERT(desc.type == schema::PrimitiveType_Concat);
  auto *kernel = new (std::nothrow) ConcatInt8CPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new ConcatCPUKernel fail!";
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuConcatFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const Context *ctx) {
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "Input opParameter is nullptr!";
    return nullptr;
  }
  MS_ASSERT(desc.type == schema::PrimitiveType_Concat);
  auto *kernel = new (std::nothrow) ConcatCPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new ConcatCPUKernel fail!";
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuConcatKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                         const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                         const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Concat);
  auto input_tensor = inputs.at(kInputIndex);
  auto data_type = input_tensor->data_type();
  kernel::LiteKernel *kernel = nullptr;
  switch (data_type) {
    case kNumberTypeInt8:
    case kNumberTypeUInt8:
      kernel = CpuConcatInt8KernelCreator(inputs, outputs, opParameter, ctx);
      break;
    case kNumberTypeFloat32:
      kernel = CpuConcatFp32KernelCreator(inputs, outputs, opParameter, ctx);
      break;
    default:
      break;
  }

  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Concat, CpuConcatKernelCreator)
}  // namespace mindspore::kernel

