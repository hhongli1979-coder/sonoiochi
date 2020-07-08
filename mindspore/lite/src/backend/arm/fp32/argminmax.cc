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

#include "src/backend/arm/fp32/argminmax.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/arg_min_max.h"

using mindspore::lite::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_ArgMax;
using mindspore::schema::PrimitiveType_ArgMin;

namespace mindspore::kernel {
namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
}

int ArgMinMaxCPUKernel::Init() {
  auto dims_size = inputs_.at(0)->shape().size();
  axis_ = reinterpret_cast<ArgMinMaxParameter *>(opParameter)->axis_;
  axis_ = GetAxis(dims_size, axis_);
  if (axis_ < 0) {
   MS_LOG(ERROR) << "Invalid axis " << axis_ << ", input dims number:" << dims_size;
   return -1;
  }

  return 0;
}

int ArgMinMaxCPUKernel::InferShape() {
  if (inputs_.size() != kInputNum || outputs_.size() != kOutputNum) {
    MS_LOG(ERROR) << "input size:" << inputs_.size() << ",output size:" << outputs_.size();
    return -1;
  }
  auto input = inputs_.at(0);
  auto input_shape = input->shape();
  std::vector<int> output_shape(input_shape);
  output_shape.erase(output_shape.begin() + axis_);
  outputs_[0]->set_shape(output_shape);
  outputs_[0]->set_data_type(input->data_type());
  // todo caffe
  return 0;
}

int ArgMinMaxCPUKernel::Run() {
  auto input = inputs_.at(0);

  auto input_data = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());

  auto shape = input->shape().data();
  int dims_number = input->shape().size();
  bool out_value = reinterpret_cast<ArgMinMaxParameter *>(opParameter)->out_value_;
  if (get_max_) {
    ArgMax(input_data, output_data, shape, dims_number, axis_, out_value);
  } else {
    ArgMin(input_data, output_data, shape, dims_number, axis_, out_value);
  }
  return 0;
}

kernel::LiteKernel *CpuArgMaxFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                  OpParameter *opParameter, const lite::Context *ctx,
=======
                                                  const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                  const kernel::KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(opParameter);
  MS_ASSERT(desc.type == PrimitiveType_ArgMax);
  auto *kernel = new ArgMinMaxCPUKernel((OpParameter *)opParameter, inputs, outputs, true);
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

kernel::LiteKernel *CpuArgMinFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                  OpParameter *opParameter, const lite::Context *ctx,
=======
                                                  const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                  const kernel::KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(opParameter);
  MS_ASSERT(desc.type == PrimitiveType_ArgMin);
  auto *kernel = new ArgMinMaxCPUKernel((OpParameter *)opParameter, inputs, outputs, false);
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

REG_OP(kCPU, PrimitiveType_ArgMax, CpuArgMaxFp32KernelCreator)
REG_OP(kCPU, PrimitiveType_ArgMin, CpuArgMinFp32KernelCreator)
}  // namespace mindspore::kernel