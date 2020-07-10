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

#include "src/backend/arm/fp32/range.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Range;

namespace mindspore::kernel {

namespace {
constexpr int kInputNum = 0;
constexpr int kOutputNum = 1;
}  // namespace

int RangeCPUKernel::Init() { return 0; }

int RangeCPUKernel::InferShape() {
  if (kInputNum != this->inputs_.size()) {
    MS_LOG(ERROR) << "Range should not have  inputs " << this->inputs_.size();
    return -1;
  }
  if (kOutputNum != this->outputs_.size()) {
    MS_LOG(ERROR) << "Range should have one outputs " << this->outputs_.size();
    return -1;
  }

  size_t start = ((RangeParameter *)opParameter)->start_;
  size_t limit = ((RangeParameter *)opParameter)->limit_;
  size_t delta = ((RangeParameter *)opParameter)->delta_;
  auto dType = (TypeId)((RangeParameter *)opParameter)->dType_;

  if (delta < 0 && start < limit) {
    MS_LOG(ERROR) << " When delta < 0, start >= limit";
    return -1;
  }

  auto out_tensor = outputs_.front();
  MS_ASSERT(out_tensor != nullptr);

  std::vector<int> in_shape(1);
  auto shape_size = (int)ceil(float(limit - start) / delta);
  in_shape[0] = shape_size;
  out_tensor->set_shape(in_shape);
  out_tensor->set_data_type(dType);
  return 0;
}

int RangeCPUKernel::ReSize() { return 0; }

int RangeCPUKernel::Run() {
  size_t start = ((RangeParameter *)opParameter)->start_;
  size_t limit = ((RangeParameter *)opParameter)->limit_;
  size_t delta = ((RangeParameter *)opParameter)->delta_;
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  Range(output_ptr, start, limit, delta);
  return 0;
}

kernel::LiteKernel *CpuRangeFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Range);

  auto *kernel = new RangeCPUKernel((OpParameter *)opParameter, inputs, outputs);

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

REG_OP(kCPU, PrimitiveType_Range, CpuRangeFp32KernelCreator)

}  // namespace mindspore::kernel
