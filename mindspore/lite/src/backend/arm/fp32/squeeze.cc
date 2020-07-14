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

#include "src/backend/arm/fp32/squeeze.h"
#include "src/backend/arm/opclib/squeeze.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Squeeze;

namespace mindspore::kernel {

int SqueezeCPUKernel::Init() { return 0; }

int SqueezeCPUKernel::ReSize() { return 0; }

int SqueezeCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.front()->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.front()->Data());
  size_t data_size = inputs_.front()->Size();
  auto ret = DoSqueeze(input_ptr, output_ptr, data_size);
  return ret;
}

kernel::LiteKernel *CpuSqueezeFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == schema::PrimitiveType_Squeeze);
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "desc type is not Squeeze";
    return nullptr;
  }
  auto *kernel = new (std::nothrow)SqueezeCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "New kernel fails.";
    return nullptr;
  }

  auto ret = kernel->Init();
  if (ret != 0) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  return kernel;
}

REG_OP(kCPU, PrimitiveType_Squeeze, CpuSqueezeFp32KernelCreator)
}  // namespace mindspore::kernel
