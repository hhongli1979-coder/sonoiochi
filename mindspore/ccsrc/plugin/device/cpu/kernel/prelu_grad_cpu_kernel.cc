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

#include "plugin/device/cpu/kernel/prelu_grad_cpu_kernel.h"
#include <algorithm>
#include <functional>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore::kernel {
constexpr auto kPReluGrad = "PReluGrad";
constexpr const size_t kPReluGradInputsNum = 3;
constexpr const size_t kPReluGradOutputsNum = 2;

template <typename T>
bool PReluGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                          const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kPReluGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kPReluGradOutputsNum, kernel_name_);
  auto *dy = reinterpret_cast<T *>(inputs[0]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(dy, false);
  auto *x = reinterpret_cast<T *>(inputs[1]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(dy, false);
  auto *w = reinterpret_cast<T *>(inputs[2]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(w, false);
  auto *dx = reinterpret_cast<T *>(outputs[0]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(dx, false);
  auto *dw = reinterpret_cast<T *>(outputs[1]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(dw, false);

  size_t lens = outputs[0]->size > 0 ? static_cast<size_t>(outputs[0]->size / sizeof(T)) : 1;
  auto task = [this, dy, x, w, dx, dw](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
	  size_t channel_id = weight_length_ == 1 ? 0 : (i / per_channel_length_ ) % weight_length_;
      T threshold = static_cast<T>(0);
	  dx[i] = x[i] <= threshold ? w[channel_id] * dy[i] : dy[i];
	  if (x[i] < threshold) {
		dw[channel_id] += static_cast<float>(x[i] * dy[i]);
	  }
    }
  };
  ParallelLaunchAutoSearch(task, lens, this, &parallel_search_info_);
  return true;
}

std::vector<std::pair<KernelAttr, PReluGradCpuKernelMod::PReluGradLaunchFunc>> PReluGradCpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeFloat16),
   &PReluGradCpuKernelMod::LaunchKernel<float16>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeFloat32),
   &PReluGradCpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeFloat64),
   &PReluGradCpuKernelMod::LaunchKernel<double>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt8),
   &PReluGradCpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt16),
   &PReluGradCpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt32),
   &PReluGradCpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64),
   &PReluGradCpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
   &PReluGradCpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt16),
   &PReluGradCpuKernelMod::LaunchKernel<uint16_t>}};

std::vector<KernelAttr> PReluGradCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, PReluGradLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

bool PReluGradCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::PReluGrad>(base_operator);
  MS_ERROR_IF_NULL_W_RET_VAL(kernel_ptr, false);

  kernel_name_ = kernel_ptr->name();
  if (inputs.size() != kPReluGradInputsNum || outputs.size() != kPReluGradOutputsNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input and output size must be " << kPReluGradInputsNum << " and "
                  << kPReluGradOutputsNum << ", but got " << inputs.size() << " and " << outputs.size();
    return false;
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto pair = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!pair.first) {
    MS_LOG(ERROR) << "'" << kernel_name_ << "' does not support this kernel data type: " << kernel_attr;
    return false;
  }

  kernel_func_ = func_list_[pair.second].second;
  
  auto x_shape = inputs[1]->GetShapeVector();
  auto weight_shape = inputs[2]->GetShapeVector();
  size_t x_rank = x_shape.size();
  size_t channel_num;
  if (x_rank == 0) {
	channel_num = 1;
	per_channel_length_ = 1;
  } else if (x_rank == 1) {
	channel_num = 1;
    per_channel_length_ = LongToSizeClipNeg(x_shape[0]);
  } else {
    channel_num = LongToSizeClipNeg(x_shape[1]);
    per_channel_length_ = std::accumulate(x_shape.begin() + 2, x_shape.end(), size_t(1), std::multiplies<>());
  }
  if (weight_shape.size() != 1 || (weight_shape[0] != 1 && LongToSizeClipNeg(weight_shape[0]) != channel_num)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of weight must be equal to 1 and "
                      << "weight.shape[0] must be equal to 1 or the channel number, but got the dimension of "
                      << "weight: " << weight_shape.size() << ", weight.shape[0]: " << weight_shape[0]
                      << ", the channel num: " << channel_num;
  }
  weight_length_ = LongToSizeClipNeg(weight_shape[0]);
  return true;
}

int PReluGradCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs,
                                   const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = 0;
  if ((ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost)) != 0) {
    return ret;
  }
  auto input_shape = inputs[0]->GetShapeVector();
  if (input_shape.size() != kDim4) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dims of input shape must be 4, but got " << input_shape.size();
    return KRET_RESIZE_FAILED;
  }
  return 0;
}

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeCpuKernelMod, PReluGrad,
                                 []() { return std::make_shared<PReluGradCpuKernelMod>(kPReluGrad); });
}  // namespace mindspore::kernel
