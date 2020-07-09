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

#include "src/backend/arm/fp32/fill.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/fill.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Fill;

namespace mindspore::kernel {

namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
}  // namespace

int FillCPUKernel::Init() { return 0; }

int FillCPUKernel::ReSize() { return 0; }

int FillCPUKernel::InferShape() {
  if (inputs_.size() != kInputNum || outputs_.size() != kOutputNum) {
    MS_LOG(ERROR) << "input size: " << inputs_.size() << ", output size: " << outputs_.size();
    return -1;
  }
  int dims_size = fill_param_->num_dims_;
  std::vector<int> output_shape(dims_size);
  for (int i = 0; i < dims_size; ++i) {
    output_shape[i] = fill_param_->dims_[i];
  }
  outputs_[0]->set_shape(output_shape);
  outputs_[0]->set_data_type(inputs_[0]->data_type());
  return 0;
}

int FillCPUKernel::Run() {
  auto input = inputs_.at(0);
  auto output = outputs_.at(0);
  auto input_data = reinterpret_cast<float *>(input->Data());
  auto output_data = reinterpret_cast<float *>(output->Data());
  int element_size = output->ElementsNum();
  float src_data = input_data[0];
  Fill(output_data, element_size, src_data);
  return 0;
}

kernel::LiteKernel *CpuFillFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(opParameter);
  MS_ASSERT(desc.type == schema::PrimitiveType_Fill);
  auto *kernel = new FillCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (ret != 0) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (ret != 0) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Fill, CpuFillFp32KernelCreator)
}  // namespace mindspore::kernel
