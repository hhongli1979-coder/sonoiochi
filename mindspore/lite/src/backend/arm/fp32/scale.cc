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

#include "src/backend/arm/fp32/scale.h"
#include "src/backend/arm/opclib/scale.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Scale;

namespace mindspore::kernel {

int ScaleCPUKernel::Init() {
  auto param = reinterpret_cast<ScaleParameter *>(opParameter);
  auto in_tensor = inputs_.front();
  auto scale = inputs_.at(1);

  if (inputs_.size() < 2 || inputs_.size() > 3) {
    MS_LOG(ERROR) << "inputs to Scale operator should be 2 or 3, but " << inputs_.size() << " is given.";
    return -1;
  }

  if (param->axis_ < 0 || param->axis_ + param->axis_ >= (in_tensor->shape()).size()) {
    MS_LOG(ERROR) << "axis illegal.";
    return -1;
  }
  if (param->num_axis_ < 1 || param->num_axis_ + param->axis_ >= in_tensor->shape().size()) {
    MS_LOG(ERROR) << "number of axis illegal";
    return -1;
  }

  param->channel_ = 1;
  param->out_count_ = 1;
  param->in_stride_ = 1;
  int cur_axis = 0;
  for (int cur_axis = 0; cur_axis < param->axis_; cur_axis++) {
    param->out_count_ *= in_tensor->shape()[cur_axis];
  }
  for (int i = 0; i < param->num_axis_; i++) {
    param->channel_ *= in_tensor->shape()[(cur_axis++)];
  }
  for (int i = cur_axis; i < in_tensor->shape().size(); i++) {
    param->in_stride_ *= in_tensor->shape()[cur_axis];
  }
  if (scale->shape().back() != param->channel_ || scale->shape().size() > 2) {
    MS_LOG(ERROR) << "scale shape illegal.";
    return -1;
  }
  if (inputs_.size() == 3) {
    if ((inputs_.at(2))->shape().back() != param->channel_ || (inputs_.at(2))->shape().size() > 0) {
      MS_LOG(ERROR) << "offset shape illegal.";
      return -1;
    }
  }
  return 0;
}

int ScaleCPUKernel::ReSize() { return 0; }

int ScaleCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.front()->Data());
  auto scale = reinterpret_cast<float *>(inputs_.at(1)->Data());
  float *offset;
  if (inputs_.size() == 3) {
    offset = reinterpret_cast<float *>(inputs_.at(2)->Data());
  } else {
    offset = new float[inputs_.at(1)->Size()]{};
  }

  auto output_ptr = reinterpret_cast<float *>(outputs_.front()->Data());
  size_t data_size = inputs_.front()->Size();
  auto ret = DoScale(input_ptr, output_ptr, scale, offset, reinterpret_cast<ScaleParameter *>(opParameter));
  if (ret != 0) {
    MS_LOG(ERROR) << "DoScale fails.";
  }

  if (inputs_.size() == 2) {
    delete[] offset;
  }
  return ret;
}

kernel::LiteKernel *CpuScaleFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == schema::PrimitiveType_Scale);
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "desc type is not Scale";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) ScaleCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "New kernel fails.";
    return nullptr;
  }

  auto ret = kernel->Init();
  if (ret != 0) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Scale, CpuScaleFp32KernelCreator)
}  // namespace mindspore::kernel
