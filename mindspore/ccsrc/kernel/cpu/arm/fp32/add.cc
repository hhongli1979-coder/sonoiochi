/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/arm/fp32/add.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::cpu::arm::OpRegistrar;
using mindspore::kernel::cpu::arm::OP_ARCH::kCPU;
// using mindspore::device::cpu::arm::REG_OP;
using mindspore::lite::OpT_Add;

namespace mindspore::kernel {
int AddCPUKernel::Init(const std::vector<const tensor::Tensor *> &inputs,
                       const std::vector<const tensor::Tensor *> &outputs) {
  for (const auto *srcTensor : inputs) {
    auto *tensor = new tensor::Tensor();
    tensor->CopyTensor(*srcTensor, false);
    // todo copy data
    this->inputs_.emplace_back(tensor);
  }
  for (const auto *srcTensor : outputs) {
    auto *tensor = new tensor::Tensor();
    tensor->CopyTensor(*srcTensor, false);
    this->outputs_.emplace_back(tensor);
  }
  return 0;
}

int AddCPUKernel::InferShape() { return 0; }

int AddCPUKernel::ReSize() { return 0; }

int AddCPUKernel::Run() { return 0; }

kernel::cpu::arm::LiteKernelMod *CpuAddKernelCreator(const std::vector<const tensor::Tensor *> &inputs,
                                                     const std::vector<const tensor::Tensor *> &outputs,
                                                     const lite::OpDef &opDef, const device::cpu::arm::Context *ctx,
                                                     const kernel::cpu::arm::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Add);
  auto *paramter = new AddParameter;
  paramter->name = opDef.name()->str().data();
  paramter->type = opDef.attr_type();
  auto *kernel = new AddCPUKernel(paramter);
  auto ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  return kernel;
}

REG_OP(kCPU, OpT_Add, CpuAddKernelCreator)
}  // namespace mindspore::kernel