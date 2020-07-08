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

#include "src/backend/arm/fp32/fullconnection.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;
using mindspore::schema::PrimitiveType_FullConnection;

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
  auto fc_param = ((FullconnectionParameter *)opParameter);

  auto a_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto b_ptr = reinterpret_cast<float *>(inputs_.at(1)->Data());
  auto bias_ptr = reinterpret_cast<float *>(inputs_.at(2)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  if (fc_param->a_transpose_) {
    RowMajor2Row8Major(a_ptr, a_c8_ptr_, fc_param->deep_, fc_param->row_);
  } else {
    RowMajor2Col8Major(a_ptr, a_c8_ptr_, fc_param->row_, fc_param->deep_);
  }

  if (fc_param->b_transpose_) {
    RowMajor2Col8Major(b_ptr, b_r8_ptr_, fc_param->col_, fc_param->deep_);
  } else {
    RowMajor2Row8Major(b_ptr, b_r8_ptr_, fc_param->deep_, fc_param->col_);
  }

  fc(a_c8_ptr_, b_r8_ptr_, bias_ptr, c_c8x8_ptr_, fc_param);

  RowCol8x8Major2RowMajor(c_c8x8_ptr_, output_ptr, fc_param->row_, fc_param->col_);
  return 0;
}

int FullconnectionCPUKernel::Init() {
  auto fc_param = ((FullconnectionParameter *)opParameter);
  fc_param->row_ = (inputs_[0]->shape())[0];
  fc_param->col_ = (inputs_[1]->shape())[1];
  fc_param->deep_ = (inputs_[1]->shape())[0];

  fc_param->row_8_ = UP_ROUND(fc_param->row_, 8);
  fc_param->col_8_ = UP_ROUND(fc_param->col_, 8);

  bias_ptr_ = (float *)malloc(fc_param->col_8_ * sizeof(float));
  memset(bias_ptr_, 0, fc_param->col_8_ * sizeof(float));
  if (inputs_.size() == 3) {
    memcpy(bias_ptr_, inputs_[2]->Data(), fc_param->col_ * sizeof(float));
  }

  a_c8_ptr_ = (float *)malloc(fc_param->row_8_ * fc_param->deep_ * sizeof(float));
  memset(a_c8_ptr_, 0, fc_param->row_8_ * fc_param->deep_ * sizeof(float));

  b_r8_ptr_ = (float *)malloc(fc_param->col_8_ * fc_param->deep_ * sizeof(float));
  memset(b_r8_ptr_, 0, fc_param->col_8_ * fc_param->deep_ * sizeof(float));

  c_c8x8_ptr_ = (float *)malloc(fc_param->row_8_ * fc_param->col_8_ * sizeof(float));
  memset(c_c8x8_ptr_, 0, fc_param->row_8_ * fc_param->col_8_ * sizeof(float));
  return 0;
}

kernel::LiteKernel *CpuFullConnectionFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                          const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                          OpParameter *opParameter, const lite::Context *ctx,
                                                          const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == schema::PrimitiveType_FullConnection);
=======
                                                          const OpParameter *opParameter, const lite::Context *ctx,
                                                          const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == lite::OpT_FullConnection);
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  auto *kernel = new FullconnectionCPUKernel((OpParameter *)opParameter, inputs, outputs);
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

REG_OP(kCPU, PrimitiveType_FullConnection, CpuFullConnectionFp32KernelCreator)
}  // namespace mindspore::kernel
