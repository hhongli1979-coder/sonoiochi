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

#include "src/backend/arm/fp32/gatherNd.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include <string.h>

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_GatherNd;

namespace mindspore::kernel {

GatherNdCPUKernel::~GatherNdCPUKernel() {
  if (in_offset_ != nullptr) {
    free(in_offset_);
    in_offset_ = nullptr;
  }
}

int GatherNdCPUKernel::Init() {
  auto input_tensor = inputs_.at(0);
  auto indices_tensor = inputs_.at(1);
  auto in_shape = input_tensor->shape();
  auto indices_shape = indices_tensor->shape();
  int in_rank = in_shape.size();
  int indices_rank = indices_shape.size();
  int idx_lastshape = indices_shape[indices_rank - 1];
  auto indices_ptr = reinterpret_cast<int *>(indices_tensor->Data());

  area_ = 1;
  count_ = 1;
  int i = 0;
  for (i = 0; i < indices_rank - 1; ++i) {
    count_ *= indices_shape[i];
  }

  in_offset_ = (int *)malloc(count_ * sizeof(int));
  if (in_offset_ == nullptr) {
    MS_LOG(ERROR) << "Reverse Malloc tmp_ error!";
    return -1;
  }
  (void)memset(in_offset_, 0, count_ * sizeof(int));

  for (i = idx_lastshape; i < in_rank; ++i) {
    area_ *= in_shape[i];
  }

  int in_stride[in_rank];
  in_stride[in_rank - 1] = 1;
  for (i = in_rank - 2; i >= 0; --i) {
    in_stride[i] = in_shape[i + 1] * in_stride[i + 1];
  }

  int idx_stride = idx_lastshape;
  for (int j = 0; j < count_; ++j) {
    for (int k = 0; k < idx_lastshape; ++k) {
      in_offset_[j] += indices_ptr[j * idx_stride + k] * in_stride[k];
    }
  }

  return 0;
}

int GatherNdCPUKernel::ReSize() { return 0; }

int GatherNdCPUKernel::Run() {
  auto input_tensor = inputs_.at(0);
  auto out_tensor = outputs_.at(0);
  auto input_ptr = reinterpret_cast<float *>(input_tensor->Data());
  auto output_ptr = reinterpret_cast<float *>(out_tensor->Data());
  int ret = GatherNd(input_ptr, output_ptr, in_offset_, area_, count_);
  return ret;
}

kernel::LiteKernel *CpuGatherNdFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                 const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                 const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_GatherNd);

  auto *kernel = new GatherNdCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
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

REG_KERNEL(kCPU, PrimitiveType_GatherNd, CpuGatherNdFp32KernelCreator)
}  // namespace mindspore::kernel
