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

#include "src/runtime/kernel/arm/fp32/activation_grad.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::schema::ActivationGradType_LEAKY_RELU;
using mindspore::schema::ActivationGradType_RELU;
using mindspore::schema::ActivationGradType_RELU6;
using mindspore::schema::PrimitiveType_ActivationGrad;

namespace mindspore::kernel {
void ActivationGradCPUKernel::InitKernel(const CNodePtr &kernel_node) { MS_EXCEPTION_IF_NULL(kernel_node); }

int ActivationGradCPUKernel::Init() { return 0; }

int ActivationGradCPUKernel::InferShape() {
    outputs_[0]->set_shape(inputs_[0]->shape());
    return 0;
}

int ActivationGradCPUKernel::ReSize() { return 0; }

int ActivationGradCPUKernel::Run() {
  auto yt_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto input_addr = reinterpret_cast<float *>(inputs_.at(1)->Data());
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto length = inputs_.at(0)->ElementsNum();

  if (type_ == schema::ActivationGradType_RELU) {
    ReluGrad(yt_addr, input_addr, length, output_addr);
  } else if (type_ == schema::ActivationGradType_RELU6) {
    Relu6Grad(yt_addr, input_addr, length, output_addr);
  } else if (type_ == schema::ActivationGradType_LEAKY_RELU) {
    LReluGrad(yt_addr, input_addr, length, output_addr, alpha_);
  } else if (type_ == schema::ActivationGradType_SIGMOID) {
    SigmoidGrad(yt_addr, input_addr, length, output_addr);
  } else if (type_ == schema::ActivationGradType_TANH) {
    TanhGrad(yt_addr, input_addr, length, output_addr);
  } else if (type_ == schema::ActivationGradType_HSWISH) {
    HSwishGrad(yt_addr, input_addr, length, output_addr);
    } else if (type_ == schema::ActivationGradType_HSIGMOID) {
    HSigmoidGrad(yt_addr, input_addr, length, output_addr);
  } else {
    MS_LOG(ERROR) << "Activation type error";
  }
  return 0;
}

kernel::LiteKernel *CpuActivationGradFp32KernelCreator(const std::vector<lite::tensor::Tensor *> &inputs,
                                                      const std::vector<lite::tensor::Tensor *> &outputs,
                                                      OpParameter *opParameter, const lite::Context *ctx,
                                                      const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_ActivationGrad);
  auto *kernel = new ActivationGradCPUKernel(opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name_
                  << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_
                  << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
  }
  return kernel;
}
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_ActivationGrad, CpuActivationGradFp32KernelCreator)
}  // namespace mindspore::kernel
