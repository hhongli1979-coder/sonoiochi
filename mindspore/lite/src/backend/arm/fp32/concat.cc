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
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Concat;

namespace mindspore::kernel {
void ConcatCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  axis_ = AnfAlgo::GetNodeAttr<int>(kernel_node, "axis");
  input_num_ = AnfAlgo::GetInputTensorNum(kernel_node);
  input_sizes_ = (int *)malloc(sizeof(int) * input_num_);
  ::memset(input_sizes_, 1, sizeof(int) * input_num_);
  input_shapes_ = (int **)malloc(sizeof(int *) * input_num_);

  for (size_t i = 0; i < input_num_; i++) {
    auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, i);
    size_t input_shape_dim = input_shape.size();
    input_shapes_[i] = (int *)malloc(sizeof(int) * input_shape_dim);
    for (size_t j = 0; j < input_shape_dim; j++) {
      input_shapes_[i][j] = input_shape[j];
      input_sizes_[i] *= input_shape[j];
    }
  }

  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  auto shape_dim = dst_shape.size();
  output_shape_ = new int[shape_dim];
  for (size_t i = 0; i < shape_dim; i++) {
    output_shape_[i] = dst_shape[i];
  }
}

int ConcatCPUKernel::Init() { return 0; }

int ConcatCPUKernel::InferShape() { return 0; }

int ConcatCPUKernel::ReSize() { return 0; }

int ConcatCPUKernel::Run() {
  float **inputs_array = (float **)malloc(sizeof(float *) * input_num_);
  for (size_t i = 0; i < input_num_; i++) {
    inputs_array[i] = (float *)malloc(sizeof(float) * input_sizes_[i]);
    ::memcpy(inputs_array[i], inputs_.at(i)->Data(), sizeof(float) * input_sizes_[i]);
  }
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  Concat(inputs_array, output_addr, input_num_, input_shapes_, axis_, output_shape_);
  for (int i = 0; i < input_num_; i++) {
    free(*(inputs_array + i));
  }
  return 0;
}

kernel::LiteKernel *CpuConcatFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                  OpParameter *opParameter, const lite::Context *ctx,
=======
                                                  const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                  const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Concat);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConcatCPUKernel((OpParameter *)opParameter, inputs, outputs);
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

REG_OP(kCPU, PrimitiveType_Concat, CpuConcatFp32KernelCreator)
}  // namespace mindspore::kernel