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

#include "nchw2nhwc.h"
#include "schema/ms_generated.h"
#include "src/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpT_Nchw2Nhwc;

namespace mindspore::kernel {
int Nchw2NhwcCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                             const std::vector<tensor::Tensor *> &outputs) {
  return 0;
}

int Nchw2NhwcCPUKernel::InferShape() {
  auto nchw_shape = inputs_[0]->shape();
  std::vector<int> nhwc_shape{nchw_shape};
  nhwc_shape[0] = nchw_shape[0];
  nhwc_shape[1] = nchw_shape[2];
  nhwc_shape[2] = nchw_shape[3];
  nhwc_shape[3] = nchw_shape[1];

  outputs_[0]->set_shape(nhwc_shape);
  outputs_[0]->set_data_type( inputs_[0]->data_type());
  return 0;
}

int Nchw2NhwcCPUKernel::ReSize() { return 0; }

int Nchw2NhwcCPUKernel::Run() {
  auto input_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto nhwc_shape = outputs_.at(0)->shape();

  Nchw2Nhwc(input_addr, output_addr, nhwc_shape.data());
  return 0;
}

kernel::LiteKernelMod *CpuNchw2NhwcFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
                                                      const OpParameter *opParameter, const device::Context *ctx,
                                                      const kernel::KernelDesc &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == lite::OpT_Nchw2Nhwc);
  auto *kernel = new Nchw2NhwcCPUKernel((OpParameter *)opParameter);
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

REG_OP(kCPU, OpT_Nchw2Nhwc, CpuNchw2NhwcFp32KernelCreator)
}  // namespace mindspore::kernel
