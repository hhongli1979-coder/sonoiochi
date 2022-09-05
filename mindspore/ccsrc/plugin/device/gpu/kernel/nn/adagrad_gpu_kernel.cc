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

#include "plugin/device/gpu/kernel/nn/adagrad_gpu_kernel.h"

namespace mindspore {
namespace kernel {
bool AdagradGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }

  return true;
}

int AdagradGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs,
                                const std::map<uint32_t, tensor::TensorPtr> &) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs);
  if (ret != 0)
    return ret;
  ResetResource();

  return 0;
}

void AdagradGpuKernelMod::ResetResource() noexcept {
  variable_size_ = 0;
  accumulation_size_ = 0;
  learning_rate_size_ = 0;
  gradient_size_ = 0;
  update_slots = true;
  is_null_input_ = false;
  //input_size_list_.clear();
  //output_size_list_.clear();
  workspace_size_list_.clear();
}

template <typename T, typename S, typename G>
bool AdagradGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                       const std::vector<AddressPtr> &outputs) {
    if (is_null_input_) {
      return true;
    }
    T *variable = GetDeviceAddress<T>(inputs, 0);
    T *accumulation = GetDeviceAddress<T>(inputs, 1);
    S *learning_rate = GetDeviceAddress<S>(inputs, 2);
    G *gradient = GetDeviceAddress<G>(inputs, 3);
    // T *variable_out = GetDeviceAddress<T>(outputs, 0);
    // T *accumulation_out = GetDeviceAddress<T>(outputs, 1);
    ApplyAdagrad(inputs[0]->size / sizeof(T), update_slots, learning_rate, gradient, variable, accumulation,
                 reinterpret_cast<cudaStream_t>(cuda_stream_));
    return true;
}

const std::vector<std::pair<KernelAttr, AdagradGpuKernelMod::KernelRunFunc>> &AdagradGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, AdagradGpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AdagradGpuKernelMod::LaunchKernel<float, float, float>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<half, half, half>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat16)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<half, float, half>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat32)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<half, half, float>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AdagradGpuKernelMod::LaunchKernel<float, half, half>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat16)
                 .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AdagradGpuKernelMod::LaunchKernel<float, float, half>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat32)
                 .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AdagradGpuKernelMod::LaunchKernel<float, half, float>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<half, float, float>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &AdagradGpuKernelMod::LaunchKernel<double, double, double>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat32)
                 .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &AdagradGpuKernelMod::LaunchKernel<double, double, float>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &AdagradGpuKernelMod::LaunchKernel<double, float, double>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AdagradGpuKernelMod::LaunchKernel<float, double, double>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AdagradGpuKernelMod::LaunchKernel<float, float, double>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &AdagradGpuKernelMod::LaunchKernel<double, float, float>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
                 .AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat32)
                 .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AdagradGpuKernelMod::LaunchKernel<float, double, float>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<half, double, double>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &AdagradGpuKernelMod::LaunchKernel<double, half, double>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat16)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<double, double, half>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64)
                 .AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &AdagradGpuKernelMod::LaunchKernel<double, half, half>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat16)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<half, double, half>},

    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16)
                 .AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat64)
                 .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AdagradGpuKernelMod::LaunchKernel<half, half, double>},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, ApplyAdagrad, AdagradGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore