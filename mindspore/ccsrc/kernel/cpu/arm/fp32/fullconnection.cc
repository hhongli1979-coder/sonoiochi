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

#include "kernel/cpu/arm/fp32/fullconnection.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpT_FullConnection;

namespace mindspore::kernel {
void fc(float *a_ptr, float *b_ptr, float *bias_ptr, float *out, FullconnectionParameter *fc_param) {
  int row = fc_param->row_;
  int col = fc_param->col_;
  int deep = fc_param->deep_;
  int current, a_index, b_index;
  for (int ro = 0; ro < row; ro++) {
    for (int co = 0; co < col; co++) {
      current = 0;
      for (int i = 0; i < deep; i++) {
        a_index = (fc_param->a_transpose_) ? (i * row + ro) : (ro * deep + i);
        b_index = (fc_param->b_transpose_) ? (co * deep + i) : (i * col + co);
        current += a_ptr[a_index] * b_ptr[b_index];
      }
      out[ro * col + co] = current + bias_ptr[co];
    }
  }
  return;
}

int FullconnectionCPUKernel::InferShape() { return 0; }

int FullconnectionCPUKernel::ReSize() { return 0; }

int FullconnectionCPUKernel::Run() {
  auto a_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto b_ptr = reinterpret_cast<float *>(inputs_.at(1)->Data());
  auto bias_ptr = reinterpret_cast<float *>(inputs_.at(2)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  size_t data_size = inputs_.at(0)->Size();
  fc(a_ptr, b_ptr, bias_ptr, output_ptr, fc_param);
  return 0;
}

void FullconnectionCPUKernel::InitFcPrarm(const std::vector<tensor::Tensor *> &inputs, const lite::OpDef &opDef) {
  fc_param->name = opDef.name()->str().data();
  auto param = opDef.attr_as_FullConnection();
  fc_param->b_transpose_ = true;
  fc_param->a_transpose_ = false;
  fc_param->has_bias_ = param->hasBias();
  fc_param->row_ = (inputs[0]->shape())[0];
  fc_param->col_ = (inputs[1]->shape())[1];
  fc_param->deep_ = (inputs[1]->shape())[0];
  return;
}

int FullconnectionCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                                  const std::vector<tensor::Tensor *> &outputs) {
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

kernel::LiteKernelMod *CpuFullConnectionFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                          const std::vector<tensor::Tensor *> &outputs,
                                                          const lite::OpDef &opDef, const device::Context *ctx,
                                                          const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_FullConnection);
  auto *fc_param = new FullconnectionParameter;
  auto *kernel = new FullconnectionCPUKernel(fc_param);

  kernel->InitFcPrarm(inputs, opDef);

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

REG_OP(kCPU, OpT_FullConnection, CpuFullConnectionFp32KernelCreator)
}  // namespace mindspore::kernel
