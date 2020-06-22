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

bool ConcatUint8CPUKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                  const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  uint8_t **inputs_array = (uint8_t **)malloc(sizeof(uint8_t *) * quant_concat_parm_->input_num_);
  for (size_t i = 0; i < quant_concat_parm_->input_num_; i++) {
    inputs_array[i] = (uint8_t *)malloc(sizeof(uint8_t) * quant_concat_parm_->input_sizes_[i]);
    ::memcpy(inputs_array[i], inputs[i]->addr, sizeof(uint8_t) * quant_concat_parm_->input_sizes_[i]);
  }
  auto output_addr = reinterpret_cast<uint8_t *>(outputs[0]->addr);

  Concat(inputs_array, output_addr, quant_concat_parm_);

  for (int i = 0; i < quant_concat_parm_->input_num_; i++) {
    free(*(inputs_array + i));
  }
  return true;
}

}  // namespace kernel
}  // namespace mindspore