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
#include "src/backend/arm/fp32/reverse.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/opclib/reverse.h"
#include "include/errorcode.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Reverse;

namespace mindspore::kernel {

int ReverseCPUKernel::Stride(int index) {
  int i, stride = 1;
  for (i = index + 1; i < inputs_[0]->shape().size(); ++i) {
    stride *= inputs_[0]->shape()[i];
  }
  return stride;
}

int ReverseCPUKernel::Init() {
  auto *param = reinterpret_cast<ReverseParameter *>(opParameter);
  auto input_shape = inputs_[0]->shape();
  if (param->num_axis_ > input_shape.size()) {
    MS_LOG(ERROR) << "Reverse dims : " << param->num_axis_
                  << "is greater than input shape size :" << input_shape.size();
    return RET_ERROR;
  }
  if (input_shape.size() > REVERSE_SHAPE_MAX_SIZE) {
    MS_LOG(ERROR) << "input dimension num should <= " << REVERSE_SHAPE_MAX_SIZE;
    return RET_ERROR;
  }
  data_size_ = inputs_.at(0)->Size();

  int size_tmp = Stride(0);
  tmp_ = (float *)malloc(size_tmp * sizeof(float));
  if (tmp_ == nullptr) {
    MS_LOG(ERROR) << "Reverse Malloc tmp_ error!";
    return RET_ERROR;
  }
  (void)memset(tmp_, 0, size_tmp * sizeof(float));

  for (int i = 0; i < param->num_axis_; i++) {
    int axis = param->axis_[i];
    int stride = Stride(axis);
    strides_[i] = stride;
    inCount_[i] = input_shape[axis];
    outCount_[i] = 1;
    for (int i = 0; i < axis; i++) {
      outCount_[i] *= input_shape[axis];
    }
  }

  return RET_OK;
}

int ReverseCPUKernel::Run() {
  ReverseParameter *param = reinterpret_cast<ReverseParameter *>(opParameter);
  const float *input = reinterpret_cast<const float *>(inputs_[0]->Data());
  float *output = reinterpret_cast<float *>(outputs_[0]->Data());
  int ret = Reverse(input, inCount_, outCount_, tmp_, strides_, output, data_size_, param);
  return ret;
}

kernel::LiteKernel *CpuReverseFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                const lite::Context *ctx, const kernel::KernelKey &desc) {
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "opParameter is NULL! ";
    return nullptr;
  }

  auto *kernel = new (std::nothrow) ReverseCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "Kernel is NULL! name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }

  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Reverse, CpuReverseFp32KernelCreator)
}  // namespace mindspore::kernel
