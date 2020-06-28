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

#include "kernel/cpu/arm/fp32/add.h"

namespace mindspore::kernel {
// void AddCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
//  axis_ = AnfAlgo::GetNodeAttr<int>(kernel_node, "axis");
//  input_num_ = AnfAlgo::GetInputTensorNum(kernel_node);
//  input_sizes_ = (int *)malloc(sizeof(int) * input_num_);
//  ::memset(input_sizes_, 1, sizeof(int) * input_num_);
//  input_shapes_ = (int **)malloc(sizeof(int *) * input_num_);
//
//  for (size_t i = 0; i < input_num_; i++) {
//    auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, i);
//    size_t input_shape_dim = input_shape.size();
//    input_shapes_[i] = (int *)malloc(sizeof(int) * input_shape_dim);
//    for (size_t j = 0; j < input_shape_dim; j++) {
//      input_shapes_[i][j] = input_shape[j];
//      input_sizes_[i] *= input_shape[j];
//    }
//  }
//
//  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
//  auto shape_dim = dst_shape.size();
//  output_shape_ = new int[shape_dim];
//  for (size_t i = 0; i < shape_dim; i++) {
//    output_shape_[i] = dst_shape[i];
//  }
//}
//
// bool AddCPUKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
//                             const std::vector<AddressPtr> &outputs, void *stream_ptr) {
//  float **inputs_array = (float **)malloc(sizeof(float *) * input_num_);
//  for (size_t i = 0; i < input_num_; i++) {
//    inputs_array[i] = (float *)malloc(sizeof(float) * input_sizes_[i]);
//    ::memcpy(inputs_array[i], inputs[i]->addr, sizeof(float) * input_sizes_[i]);
//  }
//  auto output_addr = reinterpret_cast<float *>(outputs[0]->addr);
//
//  Concat(inputs_array, output_addr, input_num_, input_shapes_, axis_, output_shape_);
//  for (int i = 0; i < input_num_; i++) {
//    free(*(inputs_array + i));
//  }
//
//  return true;
//}

int AddCPUKernel::Init(const std::vector<const tensor::Tensor *> &inputs,
                       const std::vector<const tensor::Tensor *> &outputs) {
  for (const auto *srcTensor : inputs) {
    auto *tensor = new tensor::Tensor();
    tensor->CopyTensor(*srcTensor, true);
  }
  return 0;
}

int AddCPUKernel::InferShape() { return 0; }

int AddCPUKernel::ReSize() { return 0; }

void AddCPUKernel::Run() {}

static kernel::cpu::arm::LiteKernelMod *CpuAddKernelCreator(const std::vector<const tensor::Tensor *> &inputs,
                                                            const std::vector<const tensor::Tensor *> &outputs,
                                                            const lite::OpDef &opDef,
                                                            const device::cpu::arm::Context *ctx,
                                                            const kernel::cpu::arm::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Add);
  auto *paramter = new AddParamter;
  paramter->name = opDef.name()->str().data();
  auto *kernel = new AddCPUKernel(paramter);
  auto ret = kernel->Init(inputs, outputs);
}

}  // namespace mindspore::kernel