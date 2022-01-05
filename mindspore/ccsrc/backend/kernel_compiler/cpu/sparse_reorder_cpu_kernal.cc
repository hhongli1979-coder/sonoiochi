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

#include "backend/kernel_compiler/cpu/sparse_reorder_cpu_kernal.h"
#include <algorithm>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kIndicesShapeSize = 2;
constexpr size_t kSparseReorderInputsNum = 3;
constexpr size_t kSparseReorderOutputsNum = 2;
}  // namespace


template <typename I, typename T>
void SparseReorderCPUKernel<I, T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  auto indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  if (indices_shape.size() != kIndicesShapeSize) {
    MS_LOG(EXCEPTION) << "SparseReorder requires 'indices' should be a " << kIndicesShapeSize << "-D Tensor, but got "
                      << indices_shape.size() << "-D";
  }
  auto values_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  if (values_shape.size() != 1 || values_shape[0] != indices_shape[0]) {
    MS_LOG(EXCEPTION)
      << "SparseReorder requires 'values' should be a 1-D Tensor and the first dimension length should be "
         "equal to the 'indices' first dimension length, but got 'values' shape: "
      << values_shape;
  }
  auto shape_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 2);
  if (shape_shape.size() != 1 || shape_shape[0] != shape_shape[0]) {
    MS_LOG(EXCEPTION)
      << "SparseReorder requires 'shape' should be a 1-D Tensor and the first dimension length should be "
         "equal to the 'indices' second dimension length, but got 'shape' shape: "
      << shape_shape;
  }
  indices_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
}


template <typename I, typename T>
bool SparseReorderCPUKernel<I, T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                          const std::vector<kernel::AddressPtr> & /*workspace*/,
                                          const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseReorderInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseReorderOutputsNum, kernel_name_);
 
  if (outputs[0]->size == 0 || outputs[1]->size == 0) {
    MS_LOG(WARNING) << "SparseReorder output memory size should be greater than 0, but got 0.";
    return true;
  }
  if (memset_s(outputs[0]->addr, outputs[0]->size, 0, outputs[0]->size) != EOK) {
    MS_LOG(EXCEPTION) << "SparseReorder memset y_indices failed!";
  }
  if (memset_s(outputs[1]->addr, outputs[1]->size, 0, outputs[1]->size) != EOK) {
    MS_LOG(EXCEPTION) << "SparseReorder memset y_values failed!";
  }

  const auto *indices_addr = reinterpret_cast<I *>(inputs[0]->addr);
  const auto *values_addr = reinterpret_cast<T *>(inputs[1]->addr);
  const auto *shape_addr = reinterpret_cast<I *>(inputs[2]->addr);
  auto *y_indices_addr = reinterpret_cast<I *>(outputs[0]->addr);
  auto *y_values_addr = reinterpret_cast<T *>(outputs[1]->addr);
  const size_t indices_length = inputs[0]->size / sizeof(I);
  const size_t values_length = inputs[1]->size / sizeof(T);
  size_t rank = indices_shape_[1];
  for (size_t i = 0; i < indices_shape_[0]; ++i) {
    if (i >= values_length) {
      MS_LOG(EXCEPTION) << "The index of values out of bounds.";
    }
    y_values_addr[i] = values_addr[i];

    for (size_t j = 0; j < rank; j++) {
      if (i * rank + j >= indices_length) {
        MS_LOG(EXCEPTION) << "The index of indices out of bounds.";
      }
      int index = indices_addr[i * rank + j];
      if (index >= (shape_addr[j])|| index < 0) {
        MS_EXCEPTION(ValueError) << "The " << i << "th value in " << j << "th dimension index: " << index
                                 << " out of bounds: [0, " << shape_addr[j] << ")";
      }
      y_indices_addr[i * rank + j] = indices_addr[i * rank + j];
    }
  }
  
  sparse_tensor_.indices_ = y_indices_addr;
  sparse_tensor_.value_ = y_values_addr;
  sparse_tensor_.dims_size_ = rank;
  std::vector<int64_t> reorder(indices_shape_[0]);
  std::iota(reorder.begin(), reorder.end(), 0);
  // Sort to get order of indices
  std::sort(reorder.begin(), reorder.end(), sparse_tensor_);
  std::vector<size_t> permutation(reorder.size());
  for (std::size_t n = 0; n < reorder.size(); ++n) {
    permutation[reorder[n]] = n;
  }
  for (std::size_t n = 0; n + 1 < permutation.size(); ++n) {
    while (n != permutation[n]) {
      
      std::size_t r = permutation[n];
      std::swap_ranges(y_indices_addr + n * indices_shape_[1], y_indices_addr + (n + 1) * indices_shape_[1],
                       y_indices_addr + r * indices_shape_[1]);
      std::swap(y_values_addr[n], y_values_addr[r]);
      std::swap(permutation[n], permutation[r]);
    }
  }

  return true;
}
}  // namespace kernel
}  // namespace mindspore
