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

#include "plugin/device/cpu/kernel/sparse_add_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseAddInputsNum = 7;
constexpr size_t kSparseAddOutputsNum = 3;
constexpr char kKernelName[] = "SparseAdd";
}  // namespace

void SparseAddCpuKernelMod::CheckParam(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kSparseAddInputsNum, kKernelName);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kSparseAddOutputsNum, kKernelName);
}

bool SparseAddCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                   const std::vector<kernel::AddressPtr> &,
                                   const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeInt8) {
    LaunchKernel<int8_t, int8_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt16) {
    LaunchKernel<int16_t, int16_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt32) {
    LaunchKernel<int32_t, int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    LaunchKernel<int64_t, int64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float, float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double, double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    LaunchKernel<std::complex<float>, float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    LaunchKernel<std::complex<double>, double>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', data type is " << TypeIdLabel(dtype_)
                      << " which is not supported.";
  }
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  size_t output_nm = common::AnfAlgo::GetOutputTensorNum(node_);
  std::vector<TypeId> dtypes(output_nm);
  for (size_t i = 0; i < output_nm; i++) {
    dtypes[i] = AnfAlgo::GetOutputDeviceDataType(node_, i);
  }
  std::vector<size_t> dims;
  (void)dims.emplace_back(sum_nnz);
  (void)dims.emplace_back(num_dims);
  std::vector<size_t> dim;
  (void)dim.emplace_back(sum_nnz);
  common::AnfAlgo::SetOutputInferTypeAndShape(dtypes, {dims, dim, common::AnfAlgo::GetOutputInferShape(node_, 2)},
                                              node_.get());
  return true;
}

void SparseAddCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  CheckParam(kernel_node);
  constexpr int kzero = 0;
  constexpr int kone = 1;
  constexpr int kthree = 3;
  node_wpt_ = kernel_node;
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kone);
  auto x1_indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kzero);
  auto x2_indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kthree);
  x1_nnz = x1_indices_shape[0];
  x2_nnz = x2_indices_shape[0];
  num_dims = x1_indices_shape[1];
}

template <typename T, typename Treal>
void SparseAddCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  auto x1_indices_addr = reinterpret_cast<int64_t *>(inputs[0]->addr);
  auto x1_values_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto x1_shape_addr = reinterpret_cast<int64_t *>(inputs[2]->addr);
  auto x2_indices_addr = reinterpret_cast<int64_t *>(inputs[3]->addr);
  auto x2_values_addr = reinterpret_cast<T *>(inputs[4]->addr);
  auto x2_shape_addr = reinterpret_cast<int64_t *>(inputs[5]->addr);
  auto thresh_addr = reinterpret_cast<Treal *>(inputs[6]->addr);
  auto sum_indices_addr = reinterpret_cast<int64_t *>(outputs[0]->addr);
  auto sum_values_addr = reinterpret_cast<T *>(outputs[1]->addr);
  auto sum_shape_addr = reinterpret_cast<int64_t *>(outputs[2]->addr);

  for (size_t n = 0; n < num_dims; n++) {
    if (x1_shape_addr[n] != x2_shape_addr[n]) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', operands' shapes do not match.";
    }
  }

  std::vector<std::pair<bool, size_t>> entries_to_copy;
  entries_to_copy.reserve(x1_nnz + x2_nnz);
  std::vector<T> out_values;
  size_t i = 0, j = 0;
  T s;
  int64_t index_cmp = 0;
  while (i < x1_nnz && j < x2_nnz) {
    index_cmp = 0;
    for (size_t n = 0; n < num_dims; n++) {
      if (x1_indices_addr[i * num_dims + n] < x2_indices_addr[j * num_dims + n]) {
        index_cmp = -1;
        break;
      }
      if (x1_indices_addr[i * num_dims + n] > x2_indices_addr[j * num_dims + n]) {
        index_cmp = 1;
        break;
      }
    }
    switch (index_cmp) {
      case -1:
        entries_to_copy.emplace_back(true, i);
        out_values.push_back(x1_values_addr[i]);
        ++i;
        break;
      case 0:
        s = x1_values_addr[i] + x2_values_addr[j];
        if (thresh_addr[0] <= std::abs(s)) {
          entries_to_copy.emplace_back(true, i);
          out_values.push_back(s);
        }
        ++i;
        ++j;
        break;
      case 1:
        entries_to_copy.emplace_back(false, j);
        out_values.push_back(x2_values_addr[j]);
        ++j;
        break;
      default:
        MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                                 << "', some inner error happens in the SparseAdd computation.";
    }
  }

#define HANDLE_LEFTOVERS(X1_OR_X2, IDX, IS_A)          \
  while (IDX < X1_OR_X2##_nnz) {                       \
    entries_to_copy.emplace_back(IS_A, IDX);           \
    out_values.push_back(X1_OR_X2##_values_addr[IDX]); \
    ++IDX;                                             \
  }
  HANDLE_LEFTOVERS(x1, i, true);
  HANDLE_LEFTOVERS(x2, j, false);
#undef HANDLE_LEFTOVERS

  sum_nnz = out_values.size();
  for (size_t i = 0; i < sum_nnz; ++i) {
    const bool from_x1 = entries_to_copy[i].first;
    const size_t idx = entries_to_copy[i].second;
    if (from_x1) {
      for (size_t n = 0; n < num_dims; n++) {
        sum_indices_addr[i * num_dims + n] = x1_indices_addr[idx * num_dims + n];
      }
    } else {
      for (size_t n = 0; n < num_dims; n++) {
        sum_indices_addr[i * num_dims + n] = x2_indices_addr[idx * num_dims + n];
      }
    }
  }

  for (size_t n = 0; n < sum_nnz; n++) {
    sum_values_addr[n] = out_values[n];
  }
  for (size_t n = 0; n < num_dims; n++) {
    sum_shape_addr[n] = x1_shape_addr[n];
  }
}
}  // namespace kernel
}  // namespace mindspore
