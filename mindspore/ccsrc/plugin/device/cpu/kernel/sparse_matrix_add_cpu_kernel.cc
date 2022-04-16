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
#include "plugin/device/cpu/kernel/sparse_matrix_add_cpu_kernel.h"
#include <algorithm>
#include <utility>
#include <set>
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
constexpr size_t kMatrixDims = 2;
constexpr size_t kInputNum = 8;
constexpr size_t kOutputNum = 3;
constexpr size_t kAIndptrIdx = 0;
constexpr size_t kAIndicesIdx = 1;
constexpr size_t kAValuesIdx = 2;
constexpr size_t kBIndptrIdx = 3;
constexpr size_t kBIndicesIdx = 4;
constexpr size_t kBValuesIdx = 5;
constexpr size_t kAlphaIdx = 6;
constexpr size_t kBetaIdx = 7;
void SparseMatirxAddCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != kInputNum) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_
                      << ", input should be A(indptr, indices, values), B(indptr, indeices, values), alpha, beta total "
                      << kInputNum << " tensors, but get " << input_num;
  }
  auto dense_shape = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "dense_shape");
  if (dense_shape.size() != kMatrixDims) {
    MS_LOG(EXCEPTION) << "The supported dims for input is " << kMatrixDims << "-D, but get " << dense_shape.size();
  }
  row_ = LongToSize(dense_shape[0]);
  for (size_t i = 0; i < kOutputNum; i++) {
    auto dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, i);
    (void)types_.emplace_back(dtype);
  }
  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(WARNING) << kernel_name_ << " does not support this data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}

void SparseMatirxAddCpuKernelMod::InitInputOutputSize(const CNodePtr &kernel_node) {
  DeprecatedNativeCpuKernelMod::InitInputOutputSize(kernel_node);
}

template <typename T, typename S>
bool SparseMatirxAddCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                               const std::vector<AddressPtr> &outputs) {
  if (inputs.size() != kInputNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be " << kInputNum << ", but got "
                      << inputs.size() << " input(s).";
  }
  if (outputs.size() != kOutputNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be " << kOutputNum << ", but got "
                      << outputs.size() << " output(s).";
  }

  const auto a_indptr = reinterpret_cast<T *>(inputs[kAIndptrIdx]->addr);
  const auto a_indices = reinterpret_cast<T *>(inputs[kAIndicesIdx]->addr);
  const auto a_values = reinterpret_cast<S *>(inputs[kAValuesIdx]->addr);
  const auto b_indptr = reinterpret_cast<T *>(inputs[kBIndptrIdx]->addr);
  const auto b_indices = reinterpret_cast<T *>(inputs[kBIndicesIdx]->addr);
  const auto b_values = reinterpret_cast<S *>(inputs[kBValuesIdx]->addr);
  const auto alpha = reinterpret_cast<S *>(inputs[kAlphaIdx]->addr);
  const auto beta = reinterpret_cast<S *>(inputs[kBetaIdx]->addr);
  auto c_indptr = reinterpret_cast<T *>(outputs[kAIndptrIdx]->addr);
  auto c_indices = reinterpret_cast<T *>(outputs[kAIndicesIdx]->addr);
  auto c_values = reinterpret_cast<S *>(outputs[kAValuesIdx]->addr);

  // Do the compute: C = alpha * A + beta * B.
  c_indptr[0] = 0;
  std::set<T> index_set;
  size_t c_idx = 0;
  T a_v = 0;
  T b_v = 0;
  size_t a_v_idx = 0;
  size_t b_v_idx = 0;
  auto task = [this, &a_indptr, &a_indices, &a_values, &b_indptr, &b_indices, &b_values, &alpha, &beta, &c_indptr,
               &c_indices, &c_values, &index_set, &c_idx, &a_v, &b_v, &a_v_idx, &b_v_idx](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      size_t max_mask_len = a_indptr[i + 1] - a_indptr[i] + b_indptr[i + 1] - b_indptr[i];
      // Masks for recording the valid location.
      std::vector<bool> mask_a(max_mask_len, false);
      std::vector<bool> mask_b(max_mask_len, false);
      for (size_t j = static_cast<size_t>(a_indptr[i]); j < static_cast<size_t>(a_indptr[i + 1]); j++) {
        (void)index_set.insert(a_indices[j]);
        mask_a[a_indices[j]] = true;
      }
      for (size_t k = static_cast<size_t>(b_indptr[i]); k < static_cast<size_t>(b_indptr[i + 1]); k++) {
        (void)index_set.insert(b_indices[k]);
        mask_b[b_indices[k]] = true;
      }
      // index_set.size() are the valid numbers to set indptr.
      c_indptr[i + 1] = c_indptr[i] + static_cast<T>(index_set.size());
      for (auto it = index_set.begin(); it != index_set.end(); it++) {
        if (mask_a[*it]) {
          // Indepent cursor for indeices to get value. Increase the cursor once used.
          a_v = a_values[a_v_idx];
          a_v_idx++;
        }
        if (mask_b[*it]) {
          b_v = b_values[b_v_idx];
          b_v_idx++;
        }
        c_values[c_idx] = alpha[0] * a_v + beta[0] * b_v;
        c_indices[c_idx] = *it;
        c_idx++;
        b_v = 0;  // Reset the tmp value, real number or zero.
        a_v = 0;
      }
      index_set.clear();
    }
  };
  ParallelLaunchAutoSearch(task, row_, this, &parallel_search_info_);
  // Update output shape and type
  if (!node_wpt_.expired()) {
    MS_LOG(INFO) << "Update output for " << kernel_name_;
    auto node_ = node_wpt_.lock();
    if (!node_) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', node_wpt_(kernel_node) is expired. Error no: " << node_;
    }
    std::vector<size_t> out_indptr_shape;
    std::vector<size_t> out_indices_shape;
    std::vector<size_t> out_values_shape;
    (void)out_indptr_shape.emplace_back(row_ + 1);
    (void)out_indices_shape.emplace_back(c_idx);
    (void)out_values_shape.emplace_back(c_idx);
    common::AnfAlgo::SetOutputInferTypeAndShape(types_, {out_indptr_shape, out_indices_shape, out_values_shape},
                                                node_.get());
  }
  return true;
}

std::vector<std::pair<KernelAttr, SparseMatirxAddCpuKernelMod::SparseMatrixAddFunc>>
  SparseMatirxAddCpuKernelMod::func_list_ = {
    // float values
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt16)      // a_indptr
       .AddInputAttr(kNumberTypeInt16)      // a_indices
       .AddInputAttr(kNumberTypeFloat32)    // a_values
       .AddInputAttr(kNumberTypeInt16)      // b_indptr
       .AddInputAttr(kNumberTypeInt16)      // b_indices
       .AddInputAttr(kNumberTypeFloat32)    // v_vaules
       .AddInputAttr(kNumberTypeFloat32)    // alpha
       .AddInputAttr(kNumberTypeFloat32)    // beta
       .AddOutputAttr(kNumberTypeInt16)     // c_indptr
       .AddOutputAttr(kNumberTypeInt16)     // c_indices
       .AddOutputAttr(kNumberTypeFloat32),  // c_values
     &SparseMatirxAddCpuKernelMod::LaunchKernel<int16_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)      // a_indptr
       .AddInputAttr(kNumberTypeInt32)      // a_indices
       .AddInputAttr(kNumberTypeFloat32)    // a_values
       .AddInputAttr(kNumberTypeInt32)      // b_indptr
       .AddInputAttr(kNumberTypeInt32)      // b_indices
       .AddInputAttr(kNumberTypeFloat32)    // v_vaules
       .AddInputAttr(kNumberTypeFloat32)    // alpha
       .AddInputAttr(kNumberTypeFloat32)    // beta
       .AddOutputAttr(kNumberTypeInt32)     // c_indptr
       .AddOutputAttr(kNumberTypeInt32)     // c_indices
       .AddOutputAttr(kNumberTypeFloat32),  // c_values
     &SparseMatirxAddCpuKernelMod::LaunchKernel<int32_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)      // a_indptr
       .AddInputAttr(kNumberTypeInt64)      // a_indices
       .AddInputAttr(kNumberTypeFloat32)    // a_values
       .AddInputAttr(kNumberTypeInt64)      // b_indptr
       .AddInputAttr(kNumberTypeInt64)      // b_indices
       .AddInputAttr(kNumberTypeFloat32)    // v_vaules
       .AddInputAttr(kNumberTypeFloat32)    // alpha
       .AddInputAttr(kNumberTypeFloat32)    // beta
       .AddOutputAttr(kNumberTypeInt64)     // c_indptr
       .AddOutputAttr(kNumberTypeInt64)     // c_indices
       .AddOutputAttr(kNumberTypeFloat32),  // c_values
     &SparseMatirxAddCpuKernelMod::LaunchKernel<int64_t, float>},
    // double values
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt16)      // a_indptr
       .AddInputAttr(kNumberTypeInt16)      // a_indices
       .AddInputAttr(kNumberTypeFloat64)    // a_values
       .AddInputAttr(kNumberTypeInt16)      // b_indptr
       .AddInputAttr(kNumberTypeInt16)      // b_indices
       .AddInputAttr(kNumberTypeFloat64)    // v_vaules
       .AddInputAttr(kNumberTypeFloat64)    // alpha
       .AddInputAttr(kNumberTypeFloat64)    // beta
       .AddOutputAttr(kNumberTypeInt16)     // c_indptr
       .AddOutputAttr(kNumberTypeInt16)     // c_indices
       .AddOutputAttr(kNumberTypeFloat64),  // c_values
     &SparseMatirxAddCpuKernelMod::LaunchKernel<int16_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)      // a_indptr
       .AddInputAttr(kNumberTypeInt32)      // a_indices
       .AddInputAttr(kNumberTypeFloat64)    // a_values
       .AddInputAttr(kNumberTypeInt32)      // b_indptr
       .AddInputAttr(kNumberTypeInt32)      // b_indices
       .AddInputAttr(kNumberTypeFloat64)    // v_vaules
       .AddInputAttr(kNumberTypeFloat64)    // alpha
       .AddInputAttr(kNumberTypeFloat64)    // beta
       .AddOutputAttr(kNumberTypeInt32)     // c_indptr
       .AddOutputAttr(kNumberTypeInt32)     // c_indices
       .AddOutputAttr(kNumberTypeFloat64),  // c_values
     &SparseMatirxAddCpuKernelMod::LaunchKernel<int32_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)      // a_indptr
       .AddInputAttr(kNumberTypeInt64)      // a_indices
       .AddInputAttr(kNumberTypeFloat64)    // a_values
       .AddInputAttr(kNumberTypeInt64)      // b_indptr
       .AddInputAttr(kNumberTypeInt64)      // b_indices
       .AddInputAttr(kNumberTypeFloat64)    // v_vaules
       .AddInputAttr(kNumberTypeFloat64)    // alpha
       .AddInputAttr(kNumberTypeFloat64)    // beta
       .AddOutputAttr(kNumberTypeInt64)     // c_indptr
       .AddOutputAttr(kNumberTypeInt64)     // c_indices
       .AddOutputAttr(kNumberTypeFloat64),  // c_values
     &SparseMatirxAddCpuKernelMod::LaunchKernel<int64_t, float>}};

std::vector<KernelAttr> SparseMatirxAddCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseMatrixAddFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseMatrixAdd, SparseMatirxAddCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
