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

#include "src/backend/arm/fp32/rank.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Rank;

namespace mindspore::kernel {

namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
}  // namespace

int RankCPUKernel::Init() { return 0; }

int RankCPUKernel::InferShape() {
  if (kInputNum != this->inputs_.size()) {
    MS_LOG(ERROR) << "Rank should  have  one inputs " << this->inputs_.size();
    return -1;
  }
  if (kOutputNum != this->outputs_.size()) {
    MS_LOG(ERROR) << "Rank should have one outputs " << this->outputs_.size();
    return -1;
  }

  auto input_tensor = inputs_.front();
  auto out_tensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);

  std::vector<int> in_shape(1, 1);
  out_tensor->set_shape(in_shape);
  out_tensor->set_data_type(kNumberTypeUInt32);
  return 0;
}

int RankCPUKernel::ReSize() { return 0; }

int RankCPUKernel::Run() {
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto in_shape = inputs_[0]->shape();
  auto rank = in_shape.size();
  Rank(output_ptr, rank);
  return 0;
}

kernel::LiteKernel *CpuRankFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Rank);

  auto *kernel = new RankCPUKernel((OpParameter *)opParameter, inputs, outputs);

  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Rank, CpuRankFp32KernelCreator)
}  // namespace mindspore::kernel
