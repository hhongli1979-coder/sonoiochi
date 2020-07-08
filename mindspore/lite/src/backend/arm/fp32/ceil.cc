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
#include "src/backend/arm/fp32/ceil.h"
#include "schema/anf_ir_generated.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/ceil.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_Ceil;
using mindspore::lite::KernelRegistrar;

namespace mindspore::kernel {
namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
}

int CeilCPUKernel::Init() { return 0; }

int CeilCPUKernel::InferShape() {
  if (inputs_.size() != kInputNum || outputs_.size() != kOutputNum) {
    MS_LOG(ERROR) << "ceil input or output number invalid!Input size:" << inputs_.size() << ", output size: "
                  << outputs_.size();
    return -1;
  }
  auto input = inputs_.at(0);
  outputs_[0]->set_shape(input->shape());
  outputs_[0]->set_data_type(input->data_type());
  return 0;
}

int CeilCPUKernel::Run() {
  auto input = inputs_.at(0);
  auto input_data = reinterpret_cast<float *>(input->Data());
  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());
  ApproximateCeil(input_data, output_data, input->ElementsNum());
  return 0;
}

kernel::LiteKernel *CpuCeilFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs,
                                             OpParameter *opParameter, const lite::Context *ctx,
                                             const kernel::KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(opParameter);
  auto *kernel = new CeilCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Ceil, CpuCeilFp32KernelCreator)
}  // namespace mindspore::kernel