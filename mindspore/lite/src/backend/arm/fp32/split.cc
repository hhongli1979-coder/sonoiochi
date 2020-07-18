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

#include "src/backend/arm/fp32/split.h"
#include "src/backend/arm/opclib/split.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Split;

namespace mindspore::kernel {
int SplitCPUKernel::Init() { return RET_OK; }

int SplitCPUKernel::ReSize() { return RET_OK; }

int SplitCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.front()->Data());
  float **outputs = (float **)malloc(((SplitParameter *)opParameter)->num_split_ * sizeof(float *));

  for (int i = 0; i < reinterpret_cast<SplitParameter *>(opParameter)->num_split_; i++) {
    outputs[i] = reinterpret_cast<float *>(outputs_.at(i)->Data());
  }

  int *input_shape = (int *)malloc(inputs_.front()->shape().size() * sizeof(float *));
  for (int i = 0; i < inputs_.front()->shape().size(); i++) {
    input_shape[i] = inputs_.front()->shape()[i];
  }

  auto ret = DoSplit(input_ptr, outputs, input_shape, (SplitParameter *)opParameter);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "DoSplit fails.";
    return -1;
  }
  free(outputs);
  return RET_OK;
}

kernel::LiteKernel *CpuSplitFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Split);
  auto *kernel = new (std::nothrow) SplitCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "New kernel fails.";
    return nullptr;
  }

  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Split, CpuSplitFp32KernelCreator)
}  // namespace mindspore::kernel