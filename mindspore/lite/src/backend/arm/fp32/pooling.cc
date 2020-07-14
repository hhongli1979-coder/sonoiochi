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

#include "src/backend/arm/fp32/pooling.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Pooling;

namespace mindspore::kernel {
int PoolingCPUKernel::Init() { return 0; }

int PoolingCPUKernel::ReSize() { return 0; }

int PoolingCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  if (((PoolingParameter *)opParameter)->pool_mode_ == POOLMODE_MAX) {
    MaxPooling(input_ptr, output_ptr, (PoolingParameter *)opParameter);
  } else {
    AvgPooling(input_ptr, output_ptr, (PoolingParameter *)opParameter);
  }
  return 0;
}

kernel::LiteKernel *CpuPoolingFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Pooling);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new PoolingCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Pooling, CpuPoolingFp32KernelCreator)
}  // namespace mindspore::kernel