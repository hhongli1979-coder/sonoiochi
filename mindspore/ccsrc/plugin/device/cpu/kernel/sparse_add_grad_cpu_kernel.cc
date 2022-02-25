/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/sparse_add_grad_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseAddGradInputsNum = 4;
constexpr size_t kSparseAddGradOutputsNum = 2;
constexpr char kKernelName[] = "SparseAddGrad";
}  // namespace

void SparseAddGradCpuKernelMod::CheckParam(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kSparseAddGradInputsNum, kKernelName);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kSparseAddGradOutputsNum, kKernelName);
}

bool SparseAddGradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeInt8) {
    LaunchKernel<int8_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt16) {
    LaunchKernel<int16_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt32) {
    LaunchKernel<int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    LaunchKernel<int64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    LaunchKernel<std::complex<float>>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    LaunchKernel<std::complex<double>>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', data type is " << TypeIdLabel(dtype_)
                      << " which is not supported.";
  }
  return true;
}

void SparseAddGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  CheckParam(kernel_node);
  constexpr int kzero = 0;
  constexpr int kone = 1;
  constexpr int ktwo = 2;
  constexpr int kthree = 3;
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kzero);
  auto backprop_val_grad_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kzero);
  auto x1_indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kone);
  auto x2_indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, ktwo);
  auto sum_indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kthree);
  x1_nnz = x1_indices_shape[0];
  x2_nnz = x2_indices_shape[0];
  sum_nnz = backprop_val_grad_shape[0];
  num_dims = x1_indices_shape[1];
}

template <typename T>
void SparseAddGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &outputs) {
  auto backprop_val_grad_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto x1_indices_addr = reinterpret_cast<int64_t *>(inputs[1]->addr);
  auto x2_indices_addr = reinterpret_cast<int64_t *>(inputs[2]->addr);
  auto sum_indices_addr = reinterpret_cast<int64_t *>(inputs[3]->addr);
  auto x1_val_grad_addr = reinterpret_cast<T *>(outputs[0]->addr);
  auto x2_val_grad_addr = reinterpret_cast<T *>(outputs[1]->addr);
  std::fill_n(x1_val_grad_addr, x1_nnz, (T)0);
  std::fill_n(x2_val_grad_addr, x2_nnz, (T)0);
  int64_t index_cmp = 0;

#define COMPARE(x1_or_x2, idx)                                                              \
  index_cmp = 0;                                                                            \
  for (size_t n = 0; n < num_dims; n++) {                                                   \
    if (x1_or_x2##_indices_addr[idx * num_dims + n] < sum_indices_addr[k * num_dims + n]) { \
      index_cmp = -1;                                                                       \
      break;                                                                                \
    }                                                                                       \
    if (x1_or_x2##_indices_addr[idx * num_dims + n] > sum_indices_addr[k * num_dims + n]) { \
      index_cmp = 1;                                                                        \
      break;                                                                                \
    }                                                                                       \
  }                                                                                         \
  switch (index_cmp) {                                                                      \
    case 0:                                                                                 \
      x1_or_x2##_val_grad_addr[idx] = backprop_val_grad_addr[k];                            \
      ++idx;                                                                                \
      break;                                                                                \
    case -1:                                                                                \
      ++idx;                                                                                \
      x1_or_x2##_idx_geq = false;                                                           \
      break;                                                                                \
    case 1:                                                                                 \
      break;                                                                                \
  }

  size_t i = 0, j = 0, k = 0;
  bool x1_idx_geq, x2_idx_geq;
  while (i < x1_nnz && j < x2_nnz && k < sum_nnz) {
    x1_idx_geq = x2_idx_geq = true;
    COMPARE(x1, i);
    COMPARE(x2, j);
    if (x1_idx_geq && x2_idx_geq) {
      ++k;
    }
  }

  while (i < x1_nnz && k < sum_nnz) {
    x1_idx_geq = true;
    COMPARE(x1, i);
    if (x1_idx_geq) {
      ++k;
    }
  }
  while (j < x2_nnz && k < sum_nnz) {
    x2_idx_geq = true;
    COMPARE(x2, j);
    if (x2_idx_geq) {
      ++k;
    }
  }
#undef COMPARE
}
}  // namespace kernel
}  // namespace mindspore
