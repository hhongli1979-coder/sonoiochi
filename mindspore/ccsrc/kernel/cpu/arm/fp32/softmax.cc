/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/arm/fp32/softmax.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
// using mindspore::device::REG_OP;
using mindspore::lite::OpT_SoftMax;

namespace mindspore::kernel {
int SoftmaxCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs, const std::vector<tensor::Tensor *> &outputs) {
  for (auto *tensor : inputs) {
    auto *data = tensor->Data();
    if (nullptr != data) {
      auto ret = tensor->MallocData();
      if (0 != ret) {
        MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
        return ret;
      }
      (void)memcpy(tensor->Data(), data, tensor->Size());
      // do not free data, free by tensorDef
    }
    this->inputs_.emplace_back(tensor);
  }
  for (auto *tensor : outputs) {
    this->outputs_.emplace_back(tensor);
  }
  return 0;
}

int SoftmaxCPUKernel::InferShape() {
  auto input_tensor = inputs_.front();
  auto out_tensor = outputs_.front();
  auto in_shape = input_tensor->shape();
  auto in_dims = in_shape.size();
  int ele_size = 1;
  ((SoftmaxParameter *)opParameter)->n_dim_ = in_dims;
  ((SoftmaxParameter *)opParameter)->input_shape_ = new int[in_dims];
  for (size_t i = 0; i < in_dims; i++) {
    ((SoftmaxParameter *)opParameter)->input_shape_[i] = in_shape[i];
    ele_size *= in_shape[i];
  }
  ((SoftmaxParameter *)opParameter)->element_size_ = ele_size;
  out_tensor->set_shape(in_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  return 0;
}

int SoftmaxCPUKernel::ReSize() { return 0; }

int SoftmaxCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  Softmax(input_ptr, output_ptr, (SoftmaxParameter *)opParameter);
  return 0;
}

static void PopulateParameter(SoftmaxParameter *parameter, const lite::OpDef &opDef) {
  auto softmax_attr = opDef.attr_as_SoftMax();
  parameter->axis_ = softmax_attr->axis();
}

kernel::LiteKernelMod *CpuSoftmaxFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                   const std::vector<tensor::Tensor *> &outputs,
                                                   const lite::OpDef &opDef, const device::Context *ctx,
                                                   const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_SoftMax);
  auto *parameter = new SoftmaxParameter;
  parameter->name = opDef.name()->str().data();
  parameter->type = opDef.attr_type();
  auto *kernel = new SoftmaxCPUKernel(parameter);
  PopulateParameter(parameter, opDef);

  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }

  ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  return kernel;
}

REG_OP(kCPU, OpT_SoftMax, CpuSoftmaxFp32KernelCreator)
}  // namespace mindspore::kernel