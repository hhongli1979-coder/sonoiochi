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

#include "kernel/cpu/arm/uint8/concat_uint8.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
// using mindspore::device::REG_OP;
using mindspore::lite::OpT_Concat;

namespace mindspore {
namespace kernel {
void ConcatUint8CPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  quant_concat_parm_ = new QuantConcatParam;
  quant_concat_parm_->axis_ = AnfAlgo::GetNodeAttr<int>(kernel_node, "axis");
  auto input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  quant_concat_parm_->input_num_ = input_num;
  quant_concat_parm_->input_sizes_ = (int *)malloc(sizeof(int) * input_num);
  ::memset(quant_concat_parm_->input_sizes_, 1, sizeof(int) * input_num);
  quant_concat_parm_->input_shapes_ = (int **)malloc(sizeof(int *) * input_num);

  for (size_t i = 0; i < input_num; i++) {
    auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, i);
    size_t input_shape_dim = input_shape.size();
    quant_concat_parm_->input_shapes_[i] = (int *)malloc(sizeof(int) * input_shape_dim);
    for (size_t j = 0; j < input_shape_dim; j++) {
      quant_concat_parm_->input_shapes_[i][j] = input_shape[j];
      quant_concat_parm_->input_sizes_[i] *= input_shape[j];
    }
  }

  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  auto shape_dim = dst_shape.size();
  quant_concat_parm_->output_shape_ = new int[shape_dim];
  for (size_t i = 0; i < shape_dim; i++) {
    quant_concat_parm_->output_shape_[i] = dst_shape[i];
  }

  // todo set quant arg
}

int ConcatUint8CPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                               const std::vector<tensor::Tensor *> &outputs) {
  for (auto *tensor : inputs) {
    auto *data = tensor->Data();
    if (nullptr != data) {
      auto ret = tensor->MallocData();
      if (0 != ret) {
        MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
        return ret;
      }
      (void)memcpy(tensor->Data(), data, tensor->Size());
      // do not free data, free by tensorDef
    }
    this->inputs_.emplace_back(tensor);
  }
  for (auto *tensor : outputs) {
    this->outputs_.emplace_back(tensor);
  }
  return 0;
}

int ConcatUint8CPUKernel::InferShape() { return 0; }

int ConcatUint8CPUKernel::ReSize() { return 0; }

int ConcatUint8CPUKernel::Run() {
  uint8_t **inputs_array = (uint8_t **)malloc(sizeof(uint8_t *) * quant_concat_parm_->input_num_);
  for (size_t i = 0; i < quant_concat_parm_->input_num_; i++) {
    inputs_array[i] = (uint8_t *)malloc(sizeof(uint8_t) * quant_concat_parm_->input_sizes_[i]);
    ::memcpy(inputs_array[i], inputs_.at(i)->Data(), sizeof(uint8_t) * quant_concat_parm_->input_sizes_[i]);
  }
  auto output_addr = reinterpret_cast<uint8_t *>(outputs_.at(0)->Data());

  Concat(inputs_array, output_addr, quant_concat_parm_);

  for (int i = 0; i < quant_concat_parm_->input_num_; i++) {
    free(*(inputs_array + i));
  }
  return 0;
}

kernel::LiteKernelMod *CpuConcatUint8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                   const std::vector<tensor::Tensor *> &outputs,
                                                   const lite::OpDef &opDef, const device::Context *ctx,
                                                   const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Concat);
  auto *parameter = new ConcatParameter;
//  parameter->name = opDef.name()->str().data();
//  parameter->type = opDef.attr_type();
  auto *kernel = new ConcatUint8CPUKernel(parameter);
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

}  // namespace kernel
}  // namespace mindspore