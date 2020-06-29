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
  for (auto *tensor : inputs) {
    auto *data = tensor->Data();
    if (nullptr != data) {
      auto ret = tensor->MallocData();
      if (0 != ret) {
        MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
        return ret;
      }
      (void)memcpy(tensor->Data(), data, tensor->Size());
      // do not free data, free by tensorDef
    }
    this->inputs_.emplace_back(tensor);
  }
  for (auto *tensor : outputs) {
    this->outputs_.emplace_back(tensor);
  }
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
  } else {
    MS_LOG(ERROR) << "Activation type error";
  }
  return 0;
}

kernel::LiteKernelMod *CpuActivationFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
                                                      const lite::OpDef &opDef, const device::Context *ctx,
                                                      const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Activation);
  auto *param = new ActivationParameter;
  param->name = opDef.name()->str().data();
  param->activation_type_ = opDef.attr_as_Activation()->type();
  auto *kernel = new ActivationCPUKernel(param);
  auto ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  return kernel;
}

REG_OP(kCPU, OpT_Activation, CpuActivationFp32KernelCreator)
}  // namespace mindspore::kernel
