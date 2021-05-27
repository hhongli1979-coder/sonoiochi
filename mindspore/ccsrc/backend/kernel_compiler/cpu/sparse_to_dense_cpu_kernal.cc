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

#include "backend/kernel_compiler/cpu/sparse_to_dense_cpu_kernal.h"
#include <algorithm>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
template <typename I, typename T>
void SparseToDenseCPUKernel<I, T>::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  auto indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  if (indices_shape.size() != 2 && indices_shape[1] != 2) {
    MS_LOG(EXCEPTION) << "SparseToDense requires 'indices' should be a 2-D Tensor and the second dimension length "
                         "should be 2, but got 'indices' shape: "
                      << indices_shape;
  }
  auto values_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  if (values_shape.size() != 1 || values_shape[0] != indices_shape[0]) {
    MS_LOG(EXCEPTION)
      << "SparseToDense requires 'values' should be a 1-D Tensor and the first dimension length should be "
         "equal to the first dimension length of 'indices', but got 'values' shape: "
      << values_shape;
  }
  values_size_ = values_shape[0];
  output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  if (output_shape_.size() != 2) {
    MS_LOG(EXCEPTION) << "SparseToDense requires the sparse tensor should be 2-D, but got " << output_shape_.size()
                      << "-D";
  }
}

template <typename I, typename T>
bool SparseToDenseCPUKernel<I, T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                          const std::vector<kernel::AddressPtr> & /*workspace*/,
                                          const std::vector<kernel::AddressPtr> &outputs) {
  auto indices_addr = reinterpret_cast<I *>(inputs[0]->addr);
  auto values_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  memset(output_addr, 0, outputs[0]->size / sizeof(T));

  const size_t out_dim_0 = output_shape_[0];
  const size_t out_dim_1 = output_shape_[1];
  for (size_t i = 0; i < values_size_; ++i) {
    const int row = indices_addr[i * 2];
    const int col = indices_addr[i * 2 + 1];
    if (row >= SizeToInt(out_dim_0) || row < 0 || col >= SizeToInt(out_dim_1) || col < 0) {
      MS_EXCEPTION(ValueError) << "The indices including out of bounds index, row range: [0, " << output_shape_[0]
                               << "), col range: [0, " << output_shape_[1] << "), but got row: " << row
                               << ", col: " << col;
    }
    output_addr[row * out_dim_1 + col] = values_addr[i];
  }
  return true;
}

template <typename I, typename T>
void SparseToDenseCPUKernel<I, T>::CheckParam(const CNodePtr &kernel_node) {
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != 3) {
    MS_LOG(EXCEPTION) << "SparseToDense needs 3 inputs, but got " << input_num;
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "SparseToDense should have 2 outputs, but got " << output_num;
  }
}
}  // namespace kernel
}  // namespace mindspore
