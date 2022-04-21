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

#include "plugin/device/cpu/kernel/cum_op_cpu_kernel.h"
#include <algorithm>
#include <utility>
#include <mindspore/core/ops/cosh.h>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kCumInputsNum = 1;
constexpr size_t kCumOutputsNum = 2;
constexpr size_t kMaxBlocksNum = 128;
template <typename T, typename S>
using CumMinMaxComputeFunc = std::function<std::pair<T, S>(const T &, const S &, const T &, const S &)>;

template <typename T, typename S>
std::pair<T, S> cummax(const T &a_val, const S &a_idx, const T &b_val, const S &b_idx) {
  return a_val > b_val ? std::make_pair(a_val, a_idx) : std::make_pair(b_val, b_idx);
}

template <typename T, typename S>
std::pair<T, S> cummin(const T &a_val, const S &a_idx, const T &b_val, const S &b_idx) {
  return a_val < b_val ? std::make_pair(a_val, a_idx) : std::make_pair(b_val, b_idx);
}

std::vector<size_t> MyParallelFor(const CTask &task, size_t count, size_t block_size) {
  // The computation core is same as ccsrc/include/common/thread_pool.h:ParallelFor,
  // but return start index of each task.
  auto max_thread_num = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  max_thread_num = std::min(kMaxBlocksNum, max_thread_num);
  size_t thread_num = count < block_size * max_thread_num ? std::ceil(1.0 * count / block_size) : max_thread_num;
  std::vector<common::Task> tasks;
  std::vector<size_t> start_indices;
  size_t start = 0;
  size_t once_compute_size = (count + thread_num - 1) / thread_num;
  while (start < count) {
    size_t end = (start + once_compute_size) > count ? count : (start + once_compute_size);
    auto block = [&, start, end]() {
      task(start, end);
      return common::SUCCESS;
    };
    (void)tasks.emplace_back(block);
    (void)start_indices.emplace_back(start);
    start += once_compute_size;
  }
  (void)common::ThreadPool::GetInstance().SyncRun(tasks);
  return start_indices;
}

}  // namespace

bool CumOpCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->GetPrim()->name();
  if (kernel_name_ != kernel_type_) {
    MS_LOG(EXCEPTION) << "Need to be " << kernel_type_ << ", but got kernel name as " << kernel_name_;
  }

  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kCumInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kCumOutputsNum, kernel_name_);
  InitInputOutputSize(inputs, outputs);

  auto input_shape = inputs.at(kIndex0)->GetShapeVector();
  auto rank = SizeToLong(input_shape.size());
  auto axis_input = GetValue<int64_t>(base_operator->GetAttr(AXIS));
  auto axis = axis_input < 0 ? LongToSize(axis_input + rank) : LongToSize(axis_input);
  for (size_t i = 0; i < input_shape.size(); i++) {
    if (i < axis) {
      outer_size_ *= input_shape.at(i);
    } else if (i > axis) {
      inner_size_ *= input_shape.at(i);
    } else {
      axis_size_ = input_shape.at(i);
    }
  }
  outer_inner_size_ = outer_size_ * inner_size_;
  axis_inner_size_ = axis_size_ * inner_size_;

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << kernel_name_ << " does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

size_t CumOpCpuKernelMod::GetRealIndex(size_t index) {
  auto batch_idx = index / outer_inner_size_;
  auto axis_idx = index - batch_idx * outer_inner_size_;
  auto outer_idx = batch_idx / inner_size_;
  auto inner_idx = batch_idx - outer_idx * inner_size_;
  return outer_idx * axis_inner_size_ + axis_idx * inner_size_ + inner_idx;
}

template <typename T, typename S>
bool CumOpCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kCumInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kCumOutputsNum, kernel_name_);

  // Select the minimum/maximum computation function
  static const std::map<std::string, CumMinMaxComputeFunc<T, S>> cum_compute_func_map{
    {prim::kPrimCummax->name(), &cummax<T, S>}, {prim::kPrimCummin->name(), &cummin<T, S>}};
  if (cum_compute_func_map.find(kernel_name_) == cum_compute_func_map.end()) {
    MS_LOG(EXCEPTION) << "For CumMinMaxOp', the current kernel only support this operator in "
                      << Map2Str(cum_compute_func_map) << ", but got " << kernel_name_ << ".";
  }
  auto compute_func = cum_compute_func_map.at(kernel_name_);

  auto input_ptr = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  auto value_ptr = reinterpret_cast<T *>(outputs[kIndex0]->addr);
  auto index_ptr = reinterpret_cast<S *>(outputs[kIndex1]->addr);

  auto task1 = [this, &compute_func, &input_ptr, &value_ptr, &index_ptr](size_t start, size_t end) {
    auto real_idx = GetRealIndex(start);
    auto pre_val = value_ptr[real_idx] = input_ptr[real_idx];
    auto pre_idx = index_ptr[real_idx] = start % outer_inner_size_;
    for (size_t i = start + 1; i < end; i++) {
      real_idx = GetRealIndex(i);
      auto idx = i % outer_inner_size_;
      auto val = input_ptr[real_idx];
      if (idx) {
        auto val_and_idx = compute_func(val, idx, pre_val, pre_idx);
        pre_val = value_ptr[real_idx] = val_and_idx.first;
        pre_idx = index_ptr[real_idx] = static_cast<S>(val_and_idx.second);
      } else {
        pre_val = value_ptr[real_idx] = input_ptr[real_idx];
        pre_idx = index_ptr[real_idx] = idx;
      }
    }
  };
  auto element_size = outer_inner_size_ * axis_size_;
  const auto &start_indices = MyParallelFor(task1, element_size, element_size);

  for (size_t i : start_indices) {
    auto real_idx = GetRealIndex(i);
    auto idx = i % outer_inner_size_;
    auto val = input_ptr[real_idx];
    if (idx) {
      auto real_pre_idx = GetRealIndex(i - 1);
      auto pre_val = value_ptr[real_pre_idx];
      auto val_and_idx = compute_func(val, idx, pre_val, idx - 1);
      value_ptr[real_idx] = val_and_idx.first;
      index_ptr[real_idx] = static_cast<S>(val_and_idx.second);
    }
  }

  auto task2 = [this, &compute_func, &input_ptr, &value_ptr, &index_ptr](size_t start, size_t end) {
    auto real_idx = GetRealIndex(start);
    auto pre_val = input_ptr[real_idx];
    auto pre_idx = start % outer_inner_size_;
    for (size_t i = start + 1; i < end; i++) {
      real_idx = GetRealIndex(i);
      auto idx = i % outer_inner_size_;
      auto val = input_ptr[real_idx];
      if (idx) {
        auto val_and_idx = compute_func(val, idx, pre_val, pre_idx);
        pre_val = value_ptr[real_idx] = val_and_idx.first;
        pre_idx = index_ptr[real_idx] = static_cast<S>(val_and_idx.second);
      } else {
        break;
      }
    }
  };
  (void)MyParallelFor(task2, element_size, element_size);
  return true;
}

std::vector<std::pair<KernelAttr, CumOpCpuKernelMod::CumMinMaxLaunchFunc>> CumOpCpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   &CumOpCpuKernelMod::LaunchKernel<int32_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &CumOpCpuKernelMod::LaunchKernel<int64_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
   &CumOpCpuKernelMod::LaunchKernel<uint32_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
   &CumOpCpuKernelMod::LaunchKernel<uint64_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &CumOpCpuKernelMod::LaunchKernel<float, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &CumOpCpuKernelMod::LaunchKernel<double, int32_t>}};

std::vector<KernelAttr> CumOpCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, CumMinMaxLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG_WITH_NAME_PARAM(NativeCpuKernelMod, Cummin, CumOpCpuKernelMod);
// MS_KERNEL_FACTORY_REG_WITH_NAME_PARAM(NativeCpuKernelMod, Cummax, CumOpCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
