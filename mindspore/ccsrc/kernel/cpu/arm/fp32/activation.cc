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

#include "kernel/cpu/arm/fp32/activation.h"
#include "tools/lite/schema/ms_generated.h"
#include "tools/lite/schema/op_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::ActivationType_LEAKY_RELU;
using mindspore::lite::ActivationType_RELU;
using mindspore::lite::ActivationType_RELU6;
using mindspore::lite::OpT_Activation;

namespace mindspore::kernel {
void ActivationCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) { MS_EXCEPTION_IF_NULL(kernel_node); }

int ActivationCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                              const std::vector<tensor::Tensor *> &outputs) {
  return 0;
}

int ActivationCPUKernel::InferShape() { return 0; }

int ActivationCPUKernel::ReSize() { return 0; }

int ActivationCPUKernel::Run() {
  auto input_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto length = inputs_.at(0)->Size();

  if (type_ == ActivationType_RELU) {
    Relu(input_addr, length, output_addr);
  } else if (type_ == ActivationType_RELU6) {
    Relu6(input_addr, length, output_addr);
  } else if (type_ == ActivationType_LEAKY_RELU) {
    LRelu(input_addr, length, output_addr, alpha_);
  } else if (type_ == lite::ActivationType_SIGMOID) {
    Sigmoid(input_addr, length, output_addr);
  } else {
    MS_LOG(ERROR) << "Activation type error";
  }
  return 0;
}

kernel::LiteKernelMod *CpuActivationFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
                                                      const OpParameter *opParameter, const device::Context *ctx,
                                                      const kernel::KernelDesc &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == lite::OpT_Activation);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ActivationCPUKernel((ActivationParameter *)opParameter);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << lite::EnumNameOpT(static_cast<lite::OpT>(opParameter->type));
  }

  ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << lite::EnumNameOpT(static_cast<lite::OpT>(opParameter->type));
  }
  return kernel;
}

REG_OP(kCPU, OpT_Activation, CpuActivationFp32KernelCreator)
}  // namespace mindspore::kernel
