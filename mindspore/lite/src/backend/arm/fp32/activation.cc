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

#include "src/backend/arm/fp32/activation.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
#include "schema/op_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"

using mindspore::lite::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::ActivationType_LEAKY_RELU;
using mindspore::schema::ActivationType_RELU;
using mindspore::schema::ActivationType_RELU6;
using mindspore::schema::PrimitiveType_Activation;

namespace mindspore::kernel {
void ActivationCPUKernel::InitKernel(const CNodePtr &kernel_node) { MS_EXCEPTION_IF_NULL(kernel_node); }

int ActivationCPUKernel::Init() { return 0; }

int ActivationCPUKernel::InferShape() {
    outputs_[0]->set_shape(inputs_[0]->shape());
    return 0;
}

int ActivationCPUKernel::ReSize() { return 0; }

int ActivationCPUKernel::Run() {
  auto input_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto length = inputs_.at(0)->ElementsNum();

  if (type_ == ActivationType_RELU) {
    Relu(input_addr, length, output_addr);
  } else if (type_ == ActivationType_RELU6) {
    Relu6(input_addr, length, output_addr);
  } else if (type_ == ActivationType_LEAKY_RELU) {
    LRelu(input_addr, length, output_addr, alpha_);
  } else if (type_ == schema::ActivationType_SIGMOID) {
    Sigmoid(input_addr, length, output_addr);
  } else {
    MS_LOG(ERROR) << "Activation type error";
  }
  return 0;
}

kernel::LiteKernel *CpuActivationFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                      OpParameter *opParameter, const lite::Context *ctx,
=======
                                                      const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                      const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Activation);
  auto *kernel = new ActivationCPUKernel(opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Activation, CpuActivationFp32KernelCreator)
}  // namespace mindspore::kernel
