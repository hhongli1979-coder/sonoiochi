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

#include "src/backend/arm/fp32/gather.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Gather;

namespace mindspore::kernel {

namespace {
constexpr int kInputNum = 2;
constexpr int kOutputNum = 1;
}  // namespace

int GatherCPUKernel::Init() { return 0; }

int GatherCPUKernel::InferShape() {
  if (kInputNum != this->inputs_.size()) {
    MS_LOG(ERROR) << "Gather should have two inputs";
    return -1;
  }
  if (kOutputNum != this->outputs_.size()) {
    MS_LOG(ERROR) << "Gather should have one outputs";
    return -1;
  }

  this->batchDims = ((GatherParameter *)opParameter)->batchDims_;
  this->axis = ((GatherParameter *)opParameter)->axis_;
  if (this->axis < 0) {
    this->axis += inputs_[0]->shape().size();
  }

  auto input_tensor = inputs_.at(0);
  auto indices_tensor = inputs_.at(1);
  auto out_tensor = outputs_.front();

  auto indices_shape = indices_tensor->shape();
  int indices_rank = indices_shape.size();
  if (indices_rank < this->batchDims + 1) {
    MS_LOG(ERROR) << "input[1]'s rank is less than batchDim + 1";
    return -1;
  }

  if (this->batchDims != 0) {
    MS_LOG(ERROR) << "batchDims  " << this->batchDims << " != 0, which is not support";
    return -1;
  }

  auto in_shape = input_tensor->shape();
  int in_rank = in_shape.size();
  if (in_rank < this->axis + 1) {
    MS_LOG(ERROR) << "input[0]'s rank is less than axis + 1";
    return -1;
  }

  std::vector<int> out_shape{in_shape};

  out_shape.erase(out_shape.begin() + axis);

  for (size_t i = 0; i < indices_rank; i++) {
    out_shape.insert(out_shape.begin() + this->axis, indices_shape[i]);
  }

  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  return 0;
}

int GatherCPUKernel::ReSize() { return 0; }

int GatherCPUKernel::Run() {
  auto input_tensor = inputs_.at(0);
  auto indices_tensor = inputs_.at(1);
  auto out_tensor = outputs_.at(0);

  auto input_ptr = reinterpret_cast<float *>(input_tensor->Data());
  auto indices_ptr = reinterpret_cast<int *>(indices_tensor->Data());
  auto output_ptr = reinterpret_cast<float *>(out_tensor->Data());

  auto in_shape = input_tensor->shape();
  int in_rank = in_shape.size();
  int indices_element_size = indices_tensor->ElementsNum();

  auto axis_dim = in_shape[axis];
  for (size_t i = 0; i < indices_element_size; ++i) {
    if (indices_ptr[i] >= axis_dim) {
      MS_LOG(ERROR) << " indice data: " << indices_ptr[i] << " is not in [ 0, " << axis_dim - 1 << " ]";
      return -1;
    }
  }

  Gather(input_ptr, in_shape.data(), in_rank, indices_ptr, indices_element_size, output_ptr, axis);
  return 0;
}

kernel::LiteKernel *CpuGatherFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Gather);

  auto *kernel = new GatherCPUKernel((OpParameter *)opParameter, inputs, outputs);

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

REG_OP(kCPU, PrimitiveType_Gather, CpuGatherFp32KernelCreator)
}  // namespace mindspore::kernel
