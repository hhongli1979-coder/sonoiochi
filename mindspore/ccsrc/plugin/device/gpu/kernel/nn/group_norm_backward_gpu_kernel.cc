/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/nn/group_norm_backward_gpu_kernel.h"
#include <algorithm>
#include <functional>
#include <numeric>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/group_norm_backward_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kGroupNormBackwardInputsNum = 10;
constexpr size_t kGroupNormBackwardOutputsNum = 3;
}  // namespace

bool GroupNormBackwardGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For GPU '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  if (!primitive()->HasAttr(ops::kEpsilon)) {
    MS_LOG(WARNING) << "GroupNormBackward should have attr 'epsilon'.";
  } else {
    epsilon_ = GetValue<float>(primitive()->GetAttr(ops::kEpsilon));
  }

  return true;
}

int GroupNormBackwardGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &outputs) {
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != 0) {
    return ret;
  }
  if (inputs.empty()) {
    MS_LOG(EXCEPTION) << "Invalid GroupNormBackwardGpuKernelMod input size!";
  }

  auto rank = inputs[kIndex5]->GetValueWithCheck<int64_t>();
  auto num_channel = inputs[kIndex6]->GetValueWithCheck<int64_t>();
  auto HxW = inputs[kIndex7]->GetValueWithCheck<int64_t>();
  auto output_mask = inputs[kIndex9]->GetValueWithCheck<std::vector<uint8_t>>();

  num_groups_ = inputs[kIndex8]->GetValueWithCheck<int64_t>();
  outter_size_ = LongToSize(rank * num_groups_);
  inner_size_ = LongToSize(num_channel * HxW / num_groups_);

  return ret;
}

bool GroupNormBackwardGpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                       const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kGroupNormBackwardInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kGroupNormBackwardOutputsNum, kernel_name_);
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  kernel_func_(this, inputs, outputs);
  return true;
}

template <typename T>
void GroupNormBackwardGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
  auto dy = GetDeviceAddress<T>(inputs, kIndex0);
  auto x = GetDeviceAddress<T>(inputs, kIndex1);
  auto mean = GetDeviceAddress<T>(inputs, kIndex2);
  auto rstd = GetDeviceAddress<T>(inputs, kIndex3);
  auto gamma = GetDeviceAddress<T>(inputs, kIndex4);
  auto dx = GetDeviceAddress<T>(outputs, kIndex0);
  auto dg = GetDeviceAddress<T>(outputs, kIndex1);
  auto db = GetDeviceAddress<T>(outputs, kIndex2);

  auto status =
    GroupNormBackward(outter_size_, inner_size_, LongToSize(num_groups_), dy, x, mean, rstd, gamma, dx, dg, db, cuda_stream_);
  CHECK_CUDA_STATUS(status, kernel_name_);
}

std::vector<std::pair<KernelAttr, GroupNormBackwardGpuKernelMod::KernelFunc>> GroupNormBackwardGpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat16)
     .AddOutputAttr(kNumberTypeFloat16)
     .AddOutputAttr(kNumberTypeFloat16),
   &GroupNormBackwardGpuKernelMod::LaunchKernel<half>},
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
   &GroupNormBackwardGpuKernelMod::LaunchKernel<float>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
     .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64),
   &GroupNormBackwardGpuKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> GroupNormBackwardGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, KernelFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, GroupNormBackward, GroupNormBackwardGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
