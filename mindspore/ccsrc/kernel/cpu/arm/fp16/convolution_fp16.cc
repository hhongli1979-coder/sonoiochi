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

#include "kernel/cpu/arm/fp16/convolution_fp16.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"
#include "kernel/cpu/arm/common/convolution_common.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
// using mindspore::device::REG_OP;
using mindspore::lite::OpT_Conv2D;

namespace mindspore::kernel {
void ConvolutionFP16CPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
  PackWeight(weight_data, conv_param_, packed_weight_);
}

int ConvolutionFP16CPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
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

int ConvolutionFP16CPUKernel::InferShape() { return 0; }

int ConvolutionFP16CPUKernel::ReSize() { return 0; }

int ConvolutionFP16CPUKernel::Run() {
  auto input_tensor = inputs_.at(0);
  auto input_addr = reinterpret_cast<float16_t *>(input_tensor->Data());
  float16_t *bias_addr = nullptr;
  if (inputs_.size() == 3) {
    bias_addr = reinterpret_cast<float16_t *>(inputs_.at(2)->Data());
  } else if (inputs_.size() == 2) {
    size_t bias_size = ((ConvParameter *)opParameter)->output_channel_ * sizeof(float16_t);
    auto zero_bias = static_cast<float16_t *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_LOG(ERROR) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float16_t *>(outputs_.at(0)->Data());

  Conv(input_addr, packed_weight_, bias_addr, output_addr, ((ConvParameter *)opParameter));
  return 0;
}

kernel::LiteKernelMod *CpuConvFp16KernelCreator(const std::vector<const tensor::Tensor *> &inputs,
                                                const std::vector<const tensor::Tensor *> &outputs,
                                                const lite::OpDef &opDef, const device::Context *ctx,
                                                const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Conv2D);
  auto *parameter = new ConvParameter;
  parameter->name = opDef.name()->str().data();
  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionFP16CPUKernel(parameter);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }

  ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  return kernel;
}
}  // namespace mindspore::kernel