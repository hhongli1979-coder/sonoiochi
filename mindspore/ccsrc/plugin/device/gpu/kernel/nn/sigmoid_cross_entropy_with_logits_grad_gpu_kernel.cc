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

#include "plugin/device/gpu/kernel/nn/sigmoid_cross_entropy_with_logits_grad_gpu_kernel.h"
#include <algorithm>

namespace mindspore {
namespace kernel {
template <typename T, typename S>
bool SigmoidCrossEntropyWithLogitsGradGpuKernelMod::Execute(const std::vector<AddressPtr> &inputs,
                                                            const std::vector<AddressPtr> &workspace,
                                                            const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  T *logits_addr = GetDeviceAddress<T>(inputs, 0);
  S *labels_addr = GetDeviceAddress<S>(inputs, 1);
  T *dout_addr = GetDeviceAddress<T>(inputs, 2);
  T *outputs_addr = GetDeviceAddress<T>(outputs, 0);

  SigmoidCrossEntropyWithLogitsGrad(inputs[0]->size / sizeof(T), logits_addr, labels_addr, dout_addr, outputs_addr,
                                    reinterpret_cast<cudaStream_t>(stream_ptr));
  return true;
}

std::vector<KernelAttr> SigmoidCrossEntropyWithLogitsGradGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, ExecuteFunc> &pair) { return pair.first; });
  return support_list;
}

std::vector<std::pair<KernelAttr, SigmoidCrossEntropyWithLogitsGradGpuKernelMod::ExecuteFunc>>
  SigmoidCrossEntropyWithLogitsGradGpuKernelMod::func_list_ = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeFloat64),
     &SigmoidCrossEntropyWithLogitsGradGpuKernelMod::Execute<double, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32),
     &SigmoidCrossEntropyWithLogitsGradGpuKernelMod::Execute<float, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeFloat16),
     &SigmoidCrossEntropyWithLogitsGradGpuKernelMod::Execute<half, half>},
};
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SigmoidCrossEntropyWithLogitsGrad,
                      SigmoidCrossEntropyWithLogitsGradGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
