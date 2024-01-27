/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/group_norm_backward_cpu_kernel.h"
#include <algorithm>
#include "kernel/common_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kGroupNormBackwardInputsNum = 10;
constexpr size_t kGroupNormBackwardOutputsNum = 3;
}  // namespace

bool GroupNormBackwardCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  if (!primitive()->HasAttr(ops::kEpsilon)) {
    MS_LOG(WARNING) << "LayerNormGrad should have attr 'epsilon'.";
  } else {
    eps_ = GetValue<float>(primitive()->GetAttr(ops::kEpsilon));
  }
  return true;
}

int GroupNormBackwardCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &outputs) {
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != 0) {
    return ret;
  }

  if (inputs.empty()) {
    MS_LOG(EXCEPTION) << "Invalid input size!";
  }

  rank_ = inputs[kIndex5]->GetValueWithCheck<int64_t>();
  num_channel_ = inputs[kIndex6]->GetValueWithCheck<int64_t>();
  HxW_ = inputs[kIndex7]->GetValueWithCheck<int64_t>();
  num_groups_ = inputs[kIndex8]->GetValueWithCheck<int64_t>();
  inner_size_ = LongToSize(num_channel_ * HxW_ / num_groups_);
  auto output_mask = inputs[kIndex9]->GetValueWithCheck<std::vector<uint8_t>>();

  return ret;
}

bool GroupNormBackwardCpuKernelMod::Launch(const std::vector<kernel::KernelTensor *> &inputs,
                                       const std::vector<kernel::KernelTensor *> &,
                                       const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kGroupNormBackwardInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kGroupNormBackwardOutputsNum, kernel_name_);
  kernel_func_(this, inputs, outputs);
  return true;
}

template <typename T>
void GroupNormBackwardCpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
  auto *dy = reinterpret_cast<T *>(inputs[kIndex0]->device_ptr());
  auto *x = reinterpret_cast<T *>(inputs[kIndex1]->device_ptr());
  auto *mean = reinterpret_cast<float *>(inputs[kIndex2]->device_ptr());
  auto *rstd = reinterpret_cast<float *>(inputs[kIndex3]->device_ptr());
  auto *gamma = reinterpret_cast<T *>(inputs[kIndex4]->device_ptr());
  auto *dx = reinterpret_cast<T *>(outputs[kIndex0]->device_ptr());
  auto *d_gamma = reinterpret_cast<T *>(outputs[kIndex1]->device_ptr());
  auto *d_beta = reinterpret_cast<T *>(outputs[kIndex2]->device_ptr());
  auto x_shape = rank_ * num_channel_ * HxW_;
  
  for (size_t param_index = 0; param_index < LongToSize(num_channel_); ++param_index) {
    float dg = 0.0f;
    float db = 0.0f;
    for (size_t j = param_index; j < LongToSize(x_shape); j += LongToSize(num_channel_)) {
      auto norm_shift = static_cast<size_t>(std::floor(j / inner_size_));
      dg += static_cast<float>(dy[j]) * rstd[norm_shift] * (static_cast<float>(x[j]) - mean[norm_shift]);
      db += static_cast<float>(dy[j]);
    }
    d_gamma[param_index] = static_cast<T>(dg);
    d_beta[param_index] = static_cast<T>(db);
  }

  auto task = [this, &dy, &x, &mean, &rstd, &dx, &gamma](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      float sum1 = 0.0f;
      float sum2 = 0.0f;
      float sum3 = 0.0f;
      for (size_t j = i * inner_size_; j < (i + 1) * inner_size_; ++j) {
        auto param_index = j % num_channel_;
        auto dxm = static_cast<float>(x[j]) - mean[i];
        auto dyg = static_cast<float>(dy[j] * gamma[param_index]);
        sum1 += dyg * dxm;
        sum2 += dyg;
        sum3 += dxm;
      }
      sum1 *= -0.5f * std::pow(rstd[i], 3.0f);
      sum3 *= -2.0f;

      auto inv_inner_size = 1.0f / inner_size_;
      auto dx3 = 2.0f * sum1 * inv_inner_size;
      auto dx4 = (-1.0f * rstd[i] * sum2 + inv_inner_size * sum1 * sum3) * inv_inner_size;
      for (size_t j = i * inner_size_; j < (i + 1) * inner_size_; ++j) {
        auto param_index = j % num_channel_;
        auto dx1 = static_cast<float>(dy[j] * gamma[param_index]);
        auto dx2 = static_cast<float>(x[j]) - mean[i];
        dx[j] = static_cast<T>(dx1 * rstd[i] + dx2 * dx3 + dx4);
      }
    }
  };
  auto outter_size = LongToSize(rank_ * num_groups_);
  ParallelLaunchAutoSearch(task, outter_size, this, &parallel_search_info_);
}

std::vector<std::pair<KernelAttr, GroupNormBackwardCpuKernelMod::KernelFunc>> GroupNormBackwardCpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat16)
     .AddOutputAttr(kNumberTypeFloat16)
     .AddOutputAttr(kNumberTypeFloat16),
   &GroupNormBackwardCpuKernelMod::LaunchKernel<float16>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32),
   &GroupNormBackwardCpuKernelMod::LaunchKernel<float>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64),
   &GroupNormBackwardCpuKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> GroupNormBackwardCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, KernelFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, GroupNormBackward, GroupNormBackwardCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
