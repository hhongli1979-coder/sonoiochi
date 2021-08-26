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

#include "backend/kernel_compiler/cpu/concat_offset_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
template <typename T>
void ConcatOffsetCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  cnode_ptr_ = kernel_node;
  CheckParam(kernel_node);

  int64_t axis = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, AXIS);
  auto input_1_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  if (axis < 0) {
    axis_ = LongToSize(axis + input_1_shape.size());
  } else {
    axis_ = LongToSize(axis);
  }
}

template <typename T>
bool ConcatOffsetCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &,
                                      const std::vector<kernel::AddressPtr> &outputs) {
  auto node_ = cnode_ptr_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "cnode_ptr_ is expired.";
  }
  auto output_addr = reinterpret_cast<int64_t *>(outputs[0]->addr);
  size_t input_num = AnfAlgo::GetInputTensorNum(node_);
  std::vector<size_t> offset{0};
  size_t all_shape = AnfAlgo::GetPrevNodeOutputInferShape(node_, 0)[axis_];

  // cal offset
  for (size_t i = 1; i < input_num; i++) {
    auto input_shape_i = AnfAlgo::GetPrevNodeOutputInferShape(node_, i);
    offset.emplace_back(all_shape);
    all_shape += input_shape_i[axis_];
  }
  auto output_shape = AnfAlgo::GetOutputInferShape(node_, 0);
  if (output_shape.size() != 2) {
    MS_LOG(EXCEPTION) << "The length of output_shape must be 2, but got:" << output_shape.size();
  }
  if (output_shape[0] != input_num) {
    MS_LOG(EXCEPTION) << "ConcatOffset output_shape[0] must equal to input_num, but got " << output_shape[0];
  }
  size_t rank = output_shape[1];
  size_t idx = 0;
  for (size_t i = 0; i < input_num; ++i) {
    for (size_t j = 0; j < rank; ++j) {
      if (j == axis_) {
        output_addr[idx] = offset[i];
      } else {
        output_addr[idx] = 0;
      }
      idx++;
    }
  }
  return true;
}

template <typename T>
void ConcatOffsetCPUKernel<T>::CheckParam(const CNodePtr &kernel_node) const {
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but ConcatOffsetCPUKernel needs 1 output.";
  }
}
}  // namespace kernel
}  // namespace mindspore
