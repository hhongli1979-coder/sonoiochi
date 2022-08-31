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

#include <algorithm>
#include <cstdio>
#include <vector>
#include <map>
#include "utils/ms_utils.h"
#include "plugin/device/cpu/kernel/sparse_bincount_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "ops/sparse_bincount.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseBincountInputsNum = 3;
constexpr size_t kSparseBincountOutputsNum = 3;
}  // namespace

static int kMaxBatches = std::numeric_limits<int>::max();

template <class T>
using BatchedMap = std::vector<std::map<int64_t, T>>;

bool SparseBincountCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                               const std::vector<KernelTensorPtr> &inputs,
                                               const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  if (inputs.size() != kSparseBincountInputsNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input size must be " << kSparseBincountInputsNum
                  << ", but got " << inputs.size();
    return false;
  }
  outputs_ = outputs;
  size_t output_num = outputs.size();
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kSparseBincountOutputsNum, kernel_name_);

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "For op " << kernel_name_
                      << "SparseBincount does not support this kernel data type: " << kernel_attr
                      << "support kernel input type and format: " << GetOpSupport();
  }
  kernel_func_ = func_list_[index].second;
  auto kernel_ptr = std::make_shared<ops::SparseBincount>(base_operator->GetPrim());
  binary_output_ = kernel_ptr->get_binary_output();
  minlength_ = kernel_ptr->get_minlength();
  maxlength_ = kernel_ptr->get_maxlength();

  (void)types_.emplace_back(TypeId::kNumberTypeInt64);
  (void)types_.emplace_back(inputs[1]->GetDtype());
  (void)types_.emplace_back(TypeId::kNumberTypeInt64);
  is_need_retrieve_output_shape_ = true;
  return true;
}

int SparseBincountCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                const std::vector<KernelTensorPtr> &inputs,
                                                const std::vector<KernelTensorPtr> &outputs,
                                                const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  values_shape_ = inputs[0]->GetShapeVector();
  weights_shape_ = inputs[1]->GetShapeVector();
  axis_shape_ = inputs[2]->GetShapeVector();
  values_size_ = LongToSize(values_shape_[0]);
  auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret == KRET_UNKNOWN_OUT_SHAPE) {
    if (input_size_list_.size() != kSparseBincountInputsNum) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', Input size list should be " << kSparseBincountInputsNum
                    << ", but got " << input_size_list_.size() << ".";
      return KRET_RESIZE_FAILED;
    }
    output_size_list_.clear();
    auto max_out_size = values_shape_[0] * values_shape_[1];
    (void)output_size_list_.emplace_back(max_out_size * 2 * GetTypeByte(TypeIdToType(types_[kIndex0])));
    (void)output_size_list_.emplace_back(max_out_size * GetTypeByte(TypeIdToType(types_[kIndex1])));
    (void)output_size_list_.emplace_back(2 * GetTypeByte(TypeIdToType(types_[kIndex2])));
  }
  return ret;
}

template <typename I, typename T>
bool SparseBincountCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                       const std::vector<kernel::AddressPtr> & /*workspace*/,
                                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseBincountInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseBincountOutputsNum, kernel_name_);
  if (outputs[0]->size == 0) {
    MS_LOG(WARNING) << "For '" << kernel_name_ << "', output memory size must be greater than 0, but got 0.";
    return true;
  }

  const auto *values_addr = reinterpret_cast<I *>(inputs[0]->addr);
  const auto *weights = reinterpret_cast<T *>(inputs[1]->addr);
  const auto *axis_addr = reinterpret_cast<int32_t *>(inputs[2]->addr);
  auto *output_indices = reinterpret_cast<int64_t *>(outputs[0]->addr);
  auto *output_values = reinterpret_cast<T *>(outputs[1]->addr);
  auto *output_shape = reinterpret_cast<int64_t *>(outputs[2]->addr);
  bool use_weights = inputs[2]->size > 0;
  bool is_1d = values_shape_[0] == 1;
  size_t rank = is_1d ? 1 : values_shape_[1];

  // Check all the values should be non-negative
  for (size_t i = 0; i < values_size_; ++i) {
    if (values_addr[i] < 0) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the input values must be non-negative";
    }
  }

  const auto axis = axis_addr[0];
  if (axis != 0 || axis != -1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the input values must be either 0 or -1";
  }

  if (use_weights) {
    if (weights_shape_[0] != values_shape_[0]) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', weights and values must have the same shape";
    }
  }

  int64_t n_batches = is_1d ? 1 : values_shape_[0];
  if (n_batches <= 0 || n_batches > kMaxBatches) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', cannot allocate " << n_batches
                      << " batches, dense shape too wide";
  }

  int64_t max_val = 0;
  auto per_batch_counts = BatchedMap<T>(values_shape_[0]);
  for (size_t i = 0; i < values_size_; ++i) {
    int64_t batch = is_1d ? 0 : values_addr[i * rank];
    if (batch > n_batches) {
      MS_LOG(EXCEPTION)
        << "For '" << kernel_name_
        << "', Indices value along the first dimension must be lower than the first index of the shape. Got " << batch
        << " as batch and" << n_batches << " as the first dimension of the shape.";
    }
    const auto value = values_addr[i];
    if (maxlength_ < 0 || value < maxlength_) {
      if (binary_output_) {
        per_batch_counts[batch][value] = 1;
      } else if (use_weights) {
        per_batch_counts[batch][value] += weights[i];
      } else {
        per_batch_counts[batch][value]++;
      }
      if (value > max_val) {
        max_val = value;
      }
    }
  }

  // Calculate the size of the output
  auto out_size = maxlength_ >= 0 ? maxlength_ : std::max((max_val + 1), minlength_);

  int64_t value_pos = 0;
  for (size_t i = 0; i < per_batch_counts.size(); ++i) {
    const auto &per_batch_count = per_batch_counts[i];
    std::vector<std::pair<int64_t, T>> ind_val_pairs(per_batch_count.begin(), per_batch_count.end());
    sort(ind_val_pairs.begin(), ind_val_pairs.end());
    for (const auto &x : ind_val_pairs) {
      if (is_1d) {
        output_indices[value_pos] = x.first;
      } else {
        output_indices[value_pos * rank] = i;
        output_indices[value_pos * rank + 1] = x.first;
      }
      output_values[value_pos] = x.second;
      ++value_pos;
    }
  }

  if (is_1d) {
    output_shape[0] = out_size;
  } else {
    output_shape[0] = per_batch_counts.size();
    output_shape[1] = out_size;
  }

  // Update output shape based on number of dimensions
  int64_t num_dim = static_cast<int64_t>(rank);
  std::vector<int64_t> out_indices_shape = {value_pos, num_dim};
  std::vector<int64_t> out_values_shape = {value_pos};
  std::vector<int64_t> out_dense_shape_shape = {num_dim};
  outputs_[kIndex0]->SetShapeVector(out_indices_shape);
  outputs_[kIndex1]->SetShapeVector(out_values_shape);
  outputs_[kIndex2]->SetShapeVector(out_dense_shape_shape);
  return true;
}

std::vector<std::pair<KernelAttr, SparseBincountCpuKernelMod::SparseBincountFunc>>
  SparseBincountCpuKernelMod::func_list_ = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int32_t, int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int64_t, int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int32_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int64_t, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int32_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int64_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int32_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseBincountCpuKernelMod::LaunchKernel<int32_t, double>},
};

std::vector<KernelAttr> SparseBincountCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)transform(func_list_.begin(), func_list_.end(), back_inserter(support_list),
                  [](const std::pair<KernelAttr, SparseBincountFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseBincount, SparseBincountCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore