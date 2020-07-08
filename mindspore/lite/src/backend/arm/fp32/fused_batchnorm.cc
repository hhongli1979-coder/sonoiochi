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

#include <cmath>
#include "src/backend/arm/fp32/fused_batchnorm.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/opclib.h"

using mindspore::lite::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_FusedBatchNorm;

namespace mindspore::kernel {
void FusedBatchnormCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  size_t input_shape_dim = input_shape.size();
  input_shape_ = (int *)malloc(sizeof(int) * input_shape_dim);
  for (size_t i = 0; i < input_shape_dim; i++) {
    input_shape_[i] = input_shape[i];
  }
}

int FusedBatchnormCPUKernel::Init() {
  input_shape_ = (int *)malloc(sizeof(int) * inputs_[0]->shape().size());
  memcpy(input_shape_, inputs_[0]->shape().data(), inputs_[0]->shape().size() * sizeof(int));
  return 0;
}

int FusedBatchnormCPUKernel::InferShape() {
  if (inputs_.size() != 5) {
    MS_LOG(ERROR) << "FusedBatchnorm should have 5 inputs.";
    return -1;
  }
  outputs_[0]->set_shape(inputs_[0]->shape());
  outputs_[0]->set_data_type(inputs_[0]->data_type());
  return 0;
}

int FusedBatchnormCPUKernel::ReSize() { return 0; }

int FusedBatchnormCPUKernel::Run() {
  auto input_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto scale_addr = reinterpret_cast<float *>(inputs_.at(1)->Data());
  auto offest_addr = reinterpret_cast<float *>(inputs_.at(2)->Data());
  auto mean_addr = reinterpret_cast<float *>(inputs_.at(3)->Data());
  auto variance_addr = reinterpret_cast<float *>(inputs_.at(4)->Data());
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  FusedBatchNorm(input_addr, scale_addr, offest_addr, mean_addr, variance_addr, input_shape_,
                 fused_batchnorm_param_->epsilon_, output_addr);
  return 0;
}

kernel::LiteKernel *CpuFusedBatchnormKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                      OpParameter *opParameter, const lite::Context *ctx,
=======
                                                      const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                      const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_FusedBatchNorm);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new FusedBatchnormCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_FusedBatchNorm, CpuFusedBatchnormKernelCreator)
}  // namespace mindspore::kernel
