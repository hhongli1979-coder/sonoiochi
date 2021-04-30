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

#include "backend/kernel_compiler/cpu/concat_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
template <typename T>
void ConcatCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  node_wpt_ = kernel_node;
  CheckParam(kernel_node);

  axis_ = LongToInt(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, AXIS));
  auto input_1_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  if (axis_ < 0) {
    axis_ = axis_ + SizeToInt(input_1_shape.size());
  }
}

template <typename T>
bool ConcatCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                                const std::vector<kernel::AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  size_t input_num = AnfAlgo::GetInputTensorNum(node_);
  std::vector<int *> input_flat_shape_list;
  std::vector<T *> input_addr_list;
  for (size_t i = 0; i < input_num; i++) {
    input_addr_list.push_back(reinterpret_cast<T *>(inputs[i]->addr));
    auto input_shape_i = AnfAlgo::GetPrevNodeOutputInferShape(node_, i);
    input_flat_shape_list.push_back(reinterpret_cast<int *>(input_shape_i.data()));
  }

  input_flat_shape_list.push_back(reinterpret_cast<int *>(output_shape_.data()));

  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  Concat(reinterpret_cast<void **>(input_addr_list.data()), input_num, axis_, input_flat_shape_list.data(),
         output_shape_.size(), output_addr, 0, 1, sizeof(T));

  return true;
}

template <typename T>
void ConcatCPUKernel<T>::CheckParam(const CNodePtr &kernel_node) const {
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but ConcatCPUKernel needs 1 output.";
  }
}
}  // namespace kernel
}  // namespace mindspore
