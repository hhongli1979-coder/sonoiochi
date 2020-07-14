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

#include "src/backend/arm/fp32/transpose.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Transpose;

namespace mindspore::kernel {

int TransposeCPUKernel::Init() { return 0; }

int TransposeCPUKernel::ReSize() { return 0; }

int TransposeCPUKernel::Run() {
  MS_ASSERT(inputs_.size() == TransposeInputNum);
  MS_ASSERT(outputs_.size() == TransposeOutputNum);
  auto &inTensor = inputs_.front();
  auto &outTensor = outputs_.front();
  if (inTensor == nullptr || outTensor == nullptr) {
    MS_LOG(ERROR) << "null pointer dreferencing.";
    return -1;
  }
  float *in_data = static_cast<float *>(inTensor->Data());
  float *out_data = static_cast<float *>(outTensor->Data());
  auto in_shape = inTensor->shape();
  auto out_shape = outTensor->shape();
  auto *input_shape = &in_shape.front();
  auto *output_shape = &out_shape.front();

  auto ret = DoTranspose(in_data, out_data, input_shape, output_shape, (TransposeParameter *)opParameter);
  return ret;
}

kernel::LiteKernel *CpuTransposeFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
                                                  OpParameter *opParameter, const lite::Context *ctx,
                                                  const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == schema::PrimitiveType_Transpose);
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "desc type is not Transpose";
    return nullptr;
  }
  auto *kernel = new (std::nothrow)TransposeCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "New kernel fails.";
    return nullptr;
  }

  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Transpose, CpuTransposeFp32KernelCreator)
}  // namespace mindspore::kernel
