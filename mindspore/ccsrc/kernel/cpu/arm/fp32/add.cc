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

#include "kernel/cpu/arm/fp32/add.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
// using mindspore::device::REG_OP;
using mindspore::lite::OpT_Add;

namespace mindspore::kernel {
int AddCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                       const std::vector<tensor::Tensor *> &outputs) {
  for (auto *tensor : inputs) {
    auto *data = tensor->Data();
    if (nullptr != data) {
      auto ret = tensor->MallocData();
      if (0 != ret) {
        MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
        return ret;
      }
      (void) memcpy(tensor->Data(), data, tensor->Size());
      // do not free data, free by tensorDef
    }
    this->inputs_.emplace_back(tensor);
  }
  for (auto *tensor : outputs) {
    this->outputs_.emplace_back(tensor);
  }
  return 0;
}

int AddCPUKernel::InferShape() {
  if (2 != this->inputs_.size()) {
    MS_LOG(ERROR) << "Add should has two inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return -1;
  }
  auto *inTensor0 = inputs_.front();
  auto *inTensor1 = inputs_.at(1);
  auto *outTensor = outputs_.front();
  MS_ASSERT(inTensor0 != nullptr);
  MS_ASSERT(inTensor1 != nullptr);
  MS_ASSERT(outTensor != nullptr);
  if (inTensor0->data_type() != inTensor1->data_type()) {
    MS_LOG(ERROR) << "Input tensors of add should have same dataType";
    return -1;
  }
  if (inTensor0->shape() != inTensor1->shape()) {
    MS_LOG(ERROR) << "Input tensors of add should have same shape";
    return -1;
  }
  outTensor->set_shape(inTensor0->shape());
  outTensor->set_data_type(inTensor0->data_type());
  return 0;
}

int AddCPUKernel::ReSize() { return 0; }

int AddCPUKernel::Run() {
  MS_ASSERT(2 == this->inputs_.size());
  MS_ASSERT(1 == this->outputs_.size());
  auto *inTensor0 = inputs_.front();
  auto *inTensor1 = inputs_.at(1);
  auto *outTensor = outputs_.front();
  auto inData0 = (float *)inTensor0->Data();
  auto inData1 = (float *)inTensor1->Data();
  auto outData = (float *)outTensor->Data();
  MS_ASSERT(inTensor0 != nullptr);
  MS_ASSERT(inTensor1 != nullptr);
  MS_ASSERT(outTensor != nullptr);
  MS_ASSERT(inData0 != nullptr);
  MS_ASSERT(inData1 != nullptr);
  MS_ASSERT(outData != nullptr);
  for (size_t i = 0; i < inTensor0->ElementsNum(); i++) {
    outData[i] = inData0[i] + inData1[i];
  }
  return 0;
}

kernel::LiteKernelMod *CpuAddKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                     const std::vector<tensor::Tensor *> &outputs,
                                                     const lite::OpDef &opDef, const device::Context *ctx,
                                                     const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Add);
  auto *parameter = new AddParameter;
  parameter->name = opDef.name()->str().data();
  parameter->type = opDef.attr_type();
  auto *kernel = new AddCPUKernel(parameter);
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

//REG_OP(kCPU, OpT_Add, CpuAddKernelCreator)
}  // namespace mindspore::kernel