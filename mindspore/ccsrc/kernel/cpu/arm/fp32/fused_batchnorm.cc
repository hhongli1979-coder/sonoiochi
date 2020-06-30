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

#include "kernel/cpu/arm/fp32/fused_batchnorm.h"
#include <cmath>
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"
#include "session/anf_runtime_algorithm.h"
#include "kernel/cpu/arm/opclib/opclib.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpT_FusedBatchNorm;

namespace mindspore::kernel {
void FusedBatchnormCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  size_t input_shape_dim = input_shape.size();
  input_shape_ = (int *)malloc(sizeof(int) * input_shape_dim);
  for (size_t i = 0; i < input_shape_dim; i++) {
    input_shape_[i] = input_shape[i];
  }
}

int FusedBatchnormCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                                  const std::vector<tensor::Tensor *> &outputs) {
  LiteKernelMod::Init(inputs, outputs);
  input_shape_ = (int *)malloc(sizeof(int) * inputs[0]->shape().size());
  memcpy(input_shape_, inputs[0]->shape().data(), inputs[0]->shape().size() * sizeof(int));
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

kernel::LiteKernelMod *CpuFusedBatchnormKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
                                                      const lite::OpDef &opDef, const device::Context *ctx,
                                                      const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_FusedBatchNorm);
  auto *parameter = new FusedBatchNormParameter;
//  parameter->name = opDef.name()->str().data();
  auto fused_bathnorm_attr = opDef.attr_as_FusedBatchNorm();
  parameter->epsilon_ = fused_bathnorm_attr->epsilon();
  auto *kernel = new FusedBatchnormCPUKernel(parameter);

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

REG_OP(kCPU, OpT_FusedBatchNorm, CpuFusedBatchnormKernelCreator)
}  // namespace mindspore::kernel
