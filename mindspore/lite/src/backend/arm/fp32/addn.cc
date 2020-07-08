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
#include "src/backend/arm/fp32/addn.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/fp32/arithmetic.h"

using mindspore::lite::KernelRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_AddN;

namespace mindspore::kernel {
namespace {
constexpr int kLeastInputNum = 2;
}

int AddNCPUKernel::Init() { return 0; }

int AddNCPUKernel::InferShape() {
  if (inputs_.size() < kLeastInputNum) {
    MS_LOG(ERROR) << "input size < " << kLeastInputNum;
    return -1;
  }
  for (int i = 1; i < inputs_.size(); ++i) {
    if (inputs_.at(i)->shape() != inputs_.at(0)->shape()) {
      MS_LOG(ERROR) << "AddN inputs shape is not equal!";
      return -1;
    }
  }
  auto input = inputs_.at(0);
  outputs_[0]->set_shape(input->shape());
  outputs_[0]->set_data_type(input->data_type());
  return 0;
}

int AddNCPUKernel::ReSize() { return 0; }

int AddNCPUKernel::Run() {
  auto input0_data = reinterpret_cast<float *>(inputs_[0]->Data());
  auto input1_data = reinterpret_cast<float *>(inputs_[1]->Data());
  auto output_data = reinterpret_cast<float *>(outputs_[0]->Data());
  auto element_num = inputs_[0]->ElementsNum();
  
  ElementAdd(input0_data, input1_data, output_data, element_num);
  for (int i = 2; i < inputs_.size(); ++i) {
    ElementAdd(reinterpret_cast<float *>(inputs_[i]->Data()), output_data, output_data, element_num);
  }
  return 0;
}

kernel::LiteKernel *CpuAddNFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs,
                                             OpParameter *opParameter, const lite::Context *ctx,
                                             const kernel::KernelKey &desc) {
  auto *kernel = new AddNCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed! name: " << opParameter->name << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->InferShape();
  if (ret != 0) {
    delete kernel;
    MS_LOG(ERROR) << "Infer shape fail! name:" << opParameter->name << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_AddN, CpuAddNFp32KernelCreator)
}  // namespace mindspore::kernel
