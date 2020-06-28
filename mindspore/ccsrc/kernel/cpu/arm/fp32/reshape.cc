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

#include "kernel/cpu/arm/fp32/reshape.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::cpu::arm::OpRegistrar;
using mindspore::kernel::cpu::arm::OP_ARCH::kCPU;
// using mindspore::device::cpu::arm::REG_OP;
using mindspore::lite::OpT_Reshape;

namespace mindspore::kernel {
int ReshapeCPUKernel::InferShape() { return 0; }

int ReshapeCPUKernel::ReSize() { return 0; }

int ReshapeCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  size_t data_size = inputs_.at(0)->Size();
  Reshape(input_ptr, output_ptr, data_size);
  return 0;
}

kernel::cpu::arm::LiteKernelMod *CpuReshapeFp32KernelCreator(const std::vector<const tensor::Tensor *> &inputs,
                                                          const std::vector<const tensor::Tensor *> &outputs,
                                                          const lite::OpDef &opDef, const device::cpu::arm::Context *ctx,
                                                          const kernel::cpu::arm::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Reshape);
  auto *parameter = new ReshapeParameter;
  parameter->name = opDef.name()->str().data();
  auto *kernel = new ReshapeCPUKernel(parameter);
  auto ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  return kernel;
}
}  // namespace mindspore::kernel
