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
#include "backend/kernel_compiler/cpu/bcast_grad_args_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include <algorithm>


namespace mindspore {
namespace kernel {
template <typename T>
void BroadcastGradientArgsCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  std::vector<size_t> s0_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  std::vector<size_t> s1_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  //output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  s0_num_ = s0_shape[0];
  s1_num_ = s1_shape[0];
  //CPUKernelUtils::ExpandDimsTo4(&input_shape_);
  //CPUKernelUtils::ExpandDimsTo4(&output_shape_);
}

template <typename T>
bool BroadcastGradientArgsCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                  const std::vector<kernel::AddressPtr> &,
                                  const std::vector<kernel::AddressPtr> &outputs) {
  auto s0 = reinterpret_cast<T*>(inputs[0]->addr);
  auto s1 = reinterpret_cast<T*>(inputs[1]->addr);
  auto r0 = reinterpret_cast<T*>(outputs[0]->addr);
  auto r1 = reinterpret_cast<T*>(outputs[1]->addr);
  // auto r0_shape_ptr = r0_t->GetTensorShape();
  // auto r1_shape_ptr = r1_t->GetTensorShape();

  // int64_t s0_num_ = s0_t->NumElements();
  // int64_t s1_num_ = s1_t->NumElements();
  const int N = 2;
  std::vector<std::vector<T>> x(N);
  x[0] = {s0, s0 + s0_num_};
  x[1] = {s1, s1 + s1_num_};

  std::vector<std::vector<T>> grad_reduce_idx(N);
  bool all_equal = true;
  size_t largest_rank = 0;
  for (int i = 0; i < N; ++i) {
    if (x[i] != x[0]) {
      all_equal = false;
    }
    if (x[i].size() > largest_rank) {
      largest_rank = x[i].size();
    }
  }
  if (all_equal) {
    // // update shape
    // r0_shape_ptr->SetDimSizes({});
    // r1_shape_ptr->SetDimSizes({});
    return true;
  }

  // Reverse input the shapes
  std::vector<std::vector<T>> copy(N);
  for (int i = 0; i < N; ++i) {
    copy[i] = x[i];
    std::reverse(copy[i].begin(), copy[i].end());
  }

  // 1-extend and align all vectors.
  for (int i = 0; i < N; ++i) {
    if (copy[i].size() < largest_rank) {
      copy[i].resize(largest_rank, 1);
    }
  }

  // indices of j-th component of each input.
  bool prev_is_one[N];
  bool current_is_one[N];
  for (int i = 0; i < N; ++i) {
    prev_is_one[i] = false;
    current_is_one[i] = false;
  }

  bool output_dim_set = false;
  int output_dim = -1;
  bool none_is_one = true;
  bool set_one = false;
  for (size_t j = 0; j < largest_rank; ++j) {
    output_dim = -1;
    output_dim_set = false;
    none_is_one = true;
    // Find which indices are 1.
    for (int i = 0; i < N; ++i) {
      if (copy[i][j] == 1) {
        current_is_one[i] = true;
        none_is_one = false;
      } else {
        current_is_one[i] = false;
        if (!output_dim_set || copy[i][j] == static_cast<T>(output_dim)) {
          output_dim = copy[i][j];
          output_dim_set = true;
        } else {
          MS_LOG(EXCEPTION) << "Input[0] and input[1] Cannot broadcast!";
          return false;
        }
      }
    }

    // All dimensions are 1.
    if (!output_dim_set) {
      for (int i = 0; i < N; ++i) {
        grad_reduce_idx[i].push_back(largest_rank - 1 - j);
      }
      continue;
    } else if (std::equal(current_is_one, current_is_one + N, prev_is_one) &&
               set_one) {
      for (int i = 0; i < N; ++i) {
        if (current_is_one[i] && !none_is_one) {
          grad_reduce_idx[i].push_back(largest_rank - 1 - j);
        }
      }
    } else {
      for (int i = 0; i < N; ++i) {
        if (current_is_one[i] && !none_is_one) {
          grad_reduce_idx[i].push_back(largest_rank - 1 - j);
        }
      }
    }
    set_one = true;
    for (int i = 0; i < N; ++i) {
      prev_is_one[i] = current_is_one[i];
    }
  }

  size_t r0_num = grad_reduce_idx[0].size();
  size_t r1_num = grad_reduce_idx[1].size();
  for (size_t k = 0; k < r0_num; ++k) {
    r0[k] = grad_reduce_idx[0][r0_num - 1 - k];
  }
  for (size_t k = 0; k < r1_num; ++k) {
    r1[k] = grad_reduce_idx[1][r1_num - 1 - k];
  }

  //  for (int i = 0; i < N; ++i) {
  //    std::reverse(grad_reduce_idx[i].begin(), grad_reduce_idx[i].end());
  //  }

  // // update shape
  // UpdateShape(r0_shape_ptr, grad_reduce_idx[0]);
  // UpdateShape(r1_shape_ptr, grad_reduce_idx[1]);
  return true;
}

template <typename T>
void BroadcastGradientArgsCPUKernel<T>::CheckParam(const CNodePtr &kernel_node) {
  auto s0_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto s1_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  if (s0_shape.size() != 1 || s1_shape.size() != 1) {
    MS_LOG(EXCEPTION) << "Input[0]:" << s0_shape.size() << "-D and Input[1]:"
                      << s1_shape.size() <<"-D must be [1-D].";
  }
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != 2) {
    MS_LOG(EXCEPTION) << "Argument number is " << input_num << ", but BroadcastGradientArgs needs 2.";
  }
}
}  // namespace kernel
}  // namespace mindspore
