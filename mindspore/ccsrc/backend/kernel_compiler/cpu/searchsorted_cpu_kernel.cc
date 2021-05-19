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

#include "backend/kernel_compiler/cpu/searchsorted_cpu_kernel.h"

#include <vector>
#include <numeric>
#include <functional>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputSize = 2;
constexpr size_t kOutputSize = 1;
}  // namespace

template <typename S, typename T>
void SearchSortedCPUKernel<S, T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  right_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "right");
  sequence_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  values_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  search_len = sequence_shape_.back();
  CheckShape(kernel_node);
}

template <typename S, typename T>
const S *SearchSortedCPUKernel<S, T>::CustomizedLowerBound(const S *seq_start, const S *seq_end, const S key) {
  while (seq_start < seq_end) {
    const S *mid = seq_start + ((seq_end - seq_start) >> 1);
    if (!(key <= *mid)) {
      seq_start = mid + 1;
    } else {
      seq_end = mid;
    }
  }
  return seq_start;
}

template <typename S, typename T>
bool SearchSortedCPUKernel<S, T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> & /*workspace*/,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  auto sequence = reinterpret_cast<S *>(inputs[0]->addr);
  auto values = reinterpret_cast<S *>(inputs[1]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);
  size_t elem_num = inputs[1]->size / sizeof(S);
  size_t seq_dim = sequence_shape_.size();
  size_t search_repeat = values_shape_.back();

  auto task = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      auto seq_start = (seq_dim == 1) ? sequence : sequence + (i / search_repeat) * search_len;
      output[i] = right_ ? std::upper_bound(seq_start, seq_start + search_len, values[i]) - seq_start
                         : CustomizedLowerBound(seq_start, seq_start + search_len, values[i]) - seq_start;
    }
  };
  CPUKernelUtils::ParallelFor(task, elem_num);
  return true;
}

template <typename S, typename T>
void SearchSortedCPUKernel<S, T>::CheckShape(const CNodePtr &kernel_node) {
  std::vector<size_t> sequence_dims = sequence_shape_;
  std::vector<size_t> values_dims = values_shape_;
  size_t dim_num = sequence_dims.size();
  sequence_dims.pop_back();
  values_dims.pop_back();
  if (sequence_dims != values_dims && dim_num != 1) {
    MS_LOG(EXCEPTION) << "Sorted sequence should be 1 dimensional or has all but the last dimesion matching "
                      << "the dimensions of values, but we got sorted sequence's dimensions: " << sequence_shape_
                      << " and values' dimensions: " << values_shape_;
  }
}

template <typename S, typename T>
void SearchSortedCPUKernel<S, T>::CheckParam(const std::vector<AddressPtr> &inputs,
                                             const std::vector<AddressPtr> &outputs) {
  // inputs: sequence, values
  if (inputs.size() != kInputSize) {
    MS_LOG(EXCEPTION) << "Input number is: " << inputs.size() << ", but SearchSorted needs" << kInputSize << " inputs.";
  }

  // outputs: positions
  if (outputs.size() != kOutputSize) {
    MS_LOG(EXCEPTION) << "Output number is " << outputs.size() << ", but SearchSorted needs " << kOutputSize
                      << " outputs";
  }

  if (outputs[0]->size / sizeof(T) != inputs[1]->size / sizeof(S)) {
    MS_LOG(EXCEPTION) << "The output dimensions " << outputs[0]->size << " must match the dimensions of input values "
                      << inputs[1]->size;
  }

  auto sequence = reinterpret_cast<S *>(inputs[0]->addr);
  size_t list_count = accumulate(sequence_shape_.begin(), sequence_shape_.end() - 1, 1, std::multiplies<int>());
  auto task = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < search_len - 1; j++) {
        if (sequence[i * search_len + j] > sequence[i * search_len + j + 1]) {
          MS_LOG(EXCEPTION) << "The input sequence must be sorted.";
        }
      }
    }
  };
  CPUKernelUtils::ParallelFor(task, list_count);
}

}  // namespace kernel
}  // namespace mindspore
