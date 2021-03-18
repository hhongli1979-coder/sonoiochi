/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/cpu/broadcast_to_cpu_kernel.h"

namespace mindspore {
namespace kernel {

template <typename T>
void BroadcastToCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  auto input_shapes = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto output_shapes = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  if (input_shapes.size() > 4 || output_shapes.size() > 4) {
    MS_LOG(EXCEPTION) << "BroadcastTo operation not support dim greater than 4";
  }

  size_t offset = output_shapes.size() - input_shapes.size();
  for (size_t i = 0; i < input_shapes.size(); i++) {
    input_shape_[i + offset] = input_shapes[i];
  }

  for (size_t j = 0; j < output_shapes.size(); j++) {
    output_shape_[j] = output_shapes[j];
    nums_ *= output_shapes[j];
  }
}

template <typename T>
void BroadcastToCPUKernel<T>::BroadcastToImpl() {
  size_t i0 = input_shape_[0];
  size_t i1 = input_shape_[1];
  size_t i2 = input_shape_[2];
  size_t i3 = input_shape_[3];
  size_t o0 = output_shape_[0];
  size_t o1 = output_shape_[1];
  size_t o2 = output_shape_[2];
  size_t o3 = output_shape_[3];

  for (size_t pos = 0; pos < nums_; ++pos) {
    size_t i = pos / (o1 * o2 * o3) % o0;
    size_t j = pos / (o2 * o3) % o1;
    size_t k = pos / o3 % o2;
    size_t l = pos % o3;

    size_t input_idx = Index(i, i0) * i1 * i2 * i3 + Index(j, i1) * i2 * i3 + Index(k, i2) * i3 + Index(l, i3);
    output_ptr_[pos] = input_ptr_[input_idx];
  }
}

template <typename T>
bool BroadcastToCPUKernel<T>::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                     const std::vector<AddressPtr> &outputs) {
  if (inputs.size() != 1 || outputs.size() != 1) {
    MS_LOG(EXCEPTION) << "Wrong number of inputs or outputs!";
    return false;
  }

  if ((inputs[0] == nullptr) || (inputs[0]->size == 0)) {
    MS_LOG(EXCEPTION) << "Input data is NULL!";
    return false;
  }

  if ((outputs[0] == nullptr) || (outputs[0]->size == 0)) {
    MS_LOG(EXCEPTION) << "Output data is NULL!";
    return false;
  }

  input_ptr_ = reinterpret_cast<T *>(inputs[0]->addr);
  output_ptr_ = reinterpret_cast<T *>(outputs[0]->addr);

  BroadcastToImpl();

  return true;
}

}  // namespace kernel
}  // namespace mindspore
