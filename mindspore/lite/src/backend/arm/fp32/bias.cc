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
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;
using mindspore::schema::PrimitiveType_BiasAdd;

namespace mindspore::kernel {
int BiasCPUKernel::InferShape() {
  if (2 != this->inputs_.size()) {
    MS_LOG(ERROR) << "Add should has two inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return -1;
  }
  auto *in0 = inputs_.front();
  auto *in1 = inputs_.at(1);
  auto *out = outputs_.front();
  MS_ASSERT(in0 != nullptr);
  MS_ASSERT(in1 != nullptr);
  MS_ASSERT(out != nullptr);
  if (in0->data_type() != in1->data_type()) {
    MS_LOG(ERROR) << "Input tensors of add should have same dataType";
    return -1;
  }
  if ((in0->shape())[3] == in1->shape()[0]) {
    MS_LOG(ERROR) << "input1 should have channel size of input0";
    return -1;
  }
  out->set_shape(in0->shape());
  out->set_data_type(in0->data_type());
  return 0;
}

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
<<<<<<< HEAD
                                             const std::vector<tensor::Tensor *> &outputs,
                                             OpParameter *opParameter, const lite::Context *ctx,
                                             const kernel::KernelKey &desc) {
=======
                                                const std::vector<tensor::Tensor *> &outputs,
                                                const OpParameter *opParameter, const lite::Context *ctx,
                                                const kernel::KernelKey &desc) {
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_BiasAdd);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new BiasCPUKernel((OpParameter *)opParameter, inputs, outputs);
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

REG_OP(kCPU, PrimitiveType_BiasAdd, CpuBiasFp32KernelCreator)
}  // namespace mindspore::kernel
