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

#include "src/backend/arm/fp32/bias.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_BiasAdd;

namespace mindspore::kernel {
int BiasCPUKernel::ReSize() { return 0; }

int BiasCPUKernel::Run() {
  auto in = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto bias = reinterpret_cast<float *>(inputs_.at(1)->Data());
  auto out = reinterpret_cast<float *>(outputs_.at(0)->Data());
  size_t data_size = inputs_.at(0)->ElementsNum();
  auto tile_in = new float[data_size];
  auto tile_bias = new float[data_size];
  BroadcastAdd(in, bias, tile_in, tile_bias, out, data_size, bias_param);
  delete[] tile_in;
  delete[] tile_bias;
  return 0;
}

int BiasCPUKernel::Init() {
  auto dims = inputs_[0]->shape();
  bias_param->ndim_ = 4;
  for (int i = 0; i < 4; i++) {
    bias_param->in_shape0_[i] = dims[i];
    bias_param->in_shape1_[i] = 1;
    bias_param->out_shape_[i] = dims[i];
  }
  bias_param->in_shape1_[3] = dims[3];
  return 0;
}

kernel::LiteKernel *CpuBiasFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_BiasAdd);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new BiasCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_BiasAdd, CpuBiasFp32KernelCreator)
}  // namespace mindspore::kernel
