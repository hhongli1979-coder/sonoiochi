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

#include "src/backend/arm/fp32/fullconnection.h"
#include "schema/ms_generated.h"
#include "src/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpT_FullConnection;

namespace mindspore::kernel {

int FullconnectionCPUKernel::InferShape() {
  auto in0_shape = inputs_[0]->shape();
  auto in1_shape = inputs_[1]->shape();

  if (((fc_param->has_bias_) && (inputs_.size() != 3)) || ((!fc_param->has_bias_) && (inputs_.size() != 2))) {
    MS_LOG(ERROR) << "Input tensors num error";
    return -1;
  }

  if (fc_param->axis_ < 1 || fc_param->axis_ > in0_shape.size()) {
    MS_LOG(ERROR) << "axis invalid";
    return -1;
  }

  /* in0[M,K]  in1[N, K]  b[N]*/
  int new_k = 1;
  for (int i = fc_param->axis_; i < in0_shape.size(); i++) {
    new_k *= in0_shape[i];
  }

  if (new_k != in1_shape[1]) {
    MS_LOG(ERROR) << "Input1 size invalid";
    return -1;
  }

  if (fc_param->has_bias_) {
    if (inputs_[2]->shape()[0] != in1_shape[0]) {
      MS_LOG(ERROR) << "bias size invalid";
      return -1;
    }
  }

  std::vector<int> out_shape{inputs_[0]->shape()};
  out_shape.resize(fc_param->axis_ + 1);
  out_shape[fc_param->axis_] = in1_shape[0];
  outputs_[0]->set_shape(out_shape);
  outputs_[0]->set_data_type(inputs_[0]->data_type());

  return 0;
}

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
//  fc_param->name = opDef.name()->str().data();
  auto param = opDef.attr_as_FullConnection();
  fc_param->a_transpose_ = false; /* row major */
  fc_param->b_transpose_ = true;  /* col major */
  fc_param->has_bias_ = param->hasBias();
  fc_param->row_ = (inputs[0]->shape())[0];
  fc_param->col_ = (inputs[1]->shape())[1];
  fc_param->deep_ = (inputs[1]->shape())[0];
  return;
}

int FullconnectionCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                                  const std::vector<tensor::Tensor *> &outputs) {
  ((FullconnectionParameter*)opParameter)->row_ = (inputs[0]->shape())[0];
  ((FullconnectionParameter*)opParameter)->col_ = (inputs[1]->shape())[1];
  ((FullconnectionParameter*)opParameter)->deep_ = (inputs[1]->shape())[0];
  return 0;
}

kernel::LiteKernelMod *CpuFullConnectionFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                          const std::vector<tensor::Tensor *> &outputs,
                                                          const OpParameter *opParameter, const device::Context *ctx,
                                                          const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_FullConnection);
  auto *kernel = new FullconnectionCPUKernel((FullconnectionParameter *)opParameter);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << lite::EnumNameOpT(static_cast<lite::OpT>(opParameter->type));
  }

  ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << lite::EnumNameOpT(static_cast<lite::OpT>(opParameter->type));
  }
  return kernel;
}

REG_OP(kCPU, OpT_FullConnection, CpuFullConnectionFp32KernelCreator)
}  // namespace mindspore::kernel
