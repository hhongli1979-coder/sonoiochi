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

#include "nhwc2nchw.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;
using mindspore::schema::PrimitiveType_Nhwc2Nchw;

namespace mindspore::kernel {
int Nhwc2NchwCPUKernel::Init() { return 0; }

int Nhwc2NchwCPUKernel::InferShape() {
  auto nhwc_shape = inputs_[0]->shape();
  std::vector<int> nchw_shape{nhwc_shape};
  nchw_shape[0] = nhwc_shape[0];
  nchw_shape[1] = nhwc_shape[3];
  nchw_shape[2] = nhwc_shape[1];
  nchw_shape[3] = nhwc_shape[2];

  outputs_[0]->set_shape(nchw_shape);
  outputs_[0]->set_data_type(inputs_[0]->data_type());
  return 0;
}

int Nhwc2NchwCPUKernel::ReSize() { return 0; }

int Nhwc2NchwCPUKernel::Run() {
  auto input_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto nhwc_shape = inputs_.at(0)->shape();
  Nhwc2Nchw(input_addr, output_addr, nhwc_shape.data());
  return 0;
}

kernel::LiteKernel *CpuNhwc2NchwFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                     const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                     OpParameter *opParameter, const lite::Context *ctx,
=======
                                                     const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                     const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Nhwc2Nchw);
  auto *kernel = new Nhwc2NchwCPUKernel((OpParameter *)opParameter, inputs, outputs);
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

REG_OP(kCPU, PrimitiveType_Nhwc2Nchw, CpuNhwc2NchwFp32KernelCreator)
}  // namespace mindspore::kernel
