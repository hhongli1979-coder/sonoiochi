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

#include "src/backend/arm/fp32/concat.h"
#include "src/backend/arm/opclib/concat.h"
#include "src/backend/arm/base/common.h"
#include "src/kernel_registry.h"
#include "schema/anf_ir_generated.h"

using mindspore::lite::KernelRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_Concat;

namespace mindspore::kernel {
namespace {
  constexpr int kOutputNum = 1;
}
int ConcatCPUKernel::Init() { return 0; }

int ConcatCPUKernel::InferShape() {
  if (outputs_.size() != kOutputNum) {
    MS_LOG(ERROR) << "output size != " << kOutputNum;
    return -1;
  }

  auto input0_shape = inputs_.at(0)->shape();
  axis_ = utils::GetAxis(input0_shape.size(), reinterpret_cast<ConcatParameter *>(opParameter)->axis_);
  if (axis_ < 0) {
    MS_LOG(ERROR) << "Invalid axis:" << reinterpret_cast<ConcatParameter *>(opParameter)->axis_;
    return -1;
  }
  auto input0_shape_without_axis = input0_shape;
  input0_shape_without_axis.erase(input0_shape_without_axis.begin() + axis_);
  auto input0_data_type = inputs_.at(0)->data_type();
  int output_axis_dim = input0_shape.at(axis_);
  for (size_t i = 1; i < inputs_.size(); ++i) {
    if (inputs_.at(i)->data_type() != input0_data_type) {
      MS_LOG(ERROR) << "All inputs should have the same data type!";
      return -1;
    }

    auto shape_tmp = inputs_.at(i)->shape();
    if (shape_tmp.size() != input0_shape.size()) {
      MS_LOG(ERROR) << "All inputs should have the same dim num!";
      return -1;
    }
    auto axis_tmp = shape_tmp[axis_];
    shape_tmp.erase(shape_tmp.begin() + axis_);
    if (input0_shape_without_axis != shape_tmp) {
      MS_LOG(ERROR) << "Inputs should have the same dim expect axis!";
      return -1;
    }
    output_axis_dim += axis_tmp;
  }
  auto output_shape = input0_shape;
  output_shape[axis_] = output_axis_dim;
  outputs_[0]->set_shape(output_shape);
  outputs_[0]->set_data_type(input0_data_type);
  return 0;
}

int ConcatCPUKernel::ReSize() { return 0; }

int ConcatCPUKernel::Run() {
  auto input_num = inputs_.size();
  std::vector<float *> inputs_addr(input_num, nullptr);
  std::vector<int *> inputs_output_shape(input_num + 1, nullptr);
  std::vector<std::vector<int>> shapes;
  for (size_t i = 0; i < input_num; ++i) {
    inputs_addr[i] = reinterpret_cast<float *>(inputs_[i]->Data());
    shapes.push_back(inputs_[i]->shape());
    inputs_output_shape[i] = shapes[i].data();
  }
  auto output_shape = outputs_.at(0)->shape();
  inputs_output_shape[input_num] = output_shape.data();
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  Concat(inputs_addr.data(), input_num, axis_, inputs_output_shape.data(), output_shape.size(), output_addr);
  return 0;
}

kernel::LiteKernel *CpuConcatFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs,
                                               OpParameter *opParameter, const lite::Context *ctx,
                                               const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Concat);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConcatCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Concat, CpuConcatFp32KernelCreator)
}  // namespace mindspore::kernel