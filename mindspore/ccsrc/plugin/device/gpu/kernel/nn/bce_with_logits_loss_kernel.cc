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

#include "plugin/device/gpu/kernel/nn/bce_with_logits_loss_kernel.h"
#include <algorithm>

namespace mindspore {
namespace kernel {
bool BCEWithLogitsLossKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                        const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  return execute_func_(this, inputs, workspace, outputs, stream_ptr);
}

template <typename T>
bool BCEWithLogitsLossKernelMod::Execute(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  T *predict = GetDeviceAddress<T>(inputs, 0);
  T *target = GetDeviceAddress<T>(inputs, 1);
  T *weight = GetDeviceAddress<T>(inputs, 2);
  T *pos_weight = GetDeviceAddress<T>(inputs, 3);
  size_t *input_shape = GetDeviceAddress<size_t>(workspace, 0);
  size_t *weight_shape = GetDeviceAddress<size_t>(workspace, 1);
  size_t *pos_weight_shape = GetDeviceAddress<size_t>(workspace, 2);
  T *shape_broadcasted = GetDeviceAddress<T>(workspace, 3);
  T *output = GetDeviceAddress<T>(outputs, 0);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(input_shape, &input_shape_[0], input_shape_.size() * sizeof(size_t), cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr)),
    "cudaMemcpyAsync input_shape_ failed");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(weight_shape, &weight_shape_[0], weight_shape_.size() * sizeof(size_t), cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr)),
    "cudaMemcpyAsync weight_shape_ failed");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(pos_weight_shape, &pos_weight_shape_[0], pos_weight_shape_.size() * sizeof(size_t),
                    cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
    "cudaMemcpyAsync pos_weight_shape_ failed");
  CalBCEWithLogitsLoss(input_size_, predict, target, input_shape, input_shape_.size(), weight, weight_shape,
                       weight_need_broadcast_, pos_weight, pos_weight_shape, pos_weight_need_broadcast_,
                       shape_broadcasted, output, reinterpret_cast<cudaStream_t>(stream_ptr));
  return true;
}

std::vector<KernelAttr> BCEWithLogitsLossKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, ExecuteFunc> &pair) { return pair.first; });
  return support_list;
}

std::vector<std::pair<KernelAttr, BCEWithLogitsLossKernelMod::ExecuteFunc>> BCEWithLogitsLossKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32),
   &BCEWithLogitsLossKernelMod::Execute<float>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeFloat16)
     .AddOutputAttr(kNumberTypeFloat16),
   &BCEWithLogitsLossKernelMod::Execute<half>},
};
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, BCEWithLogitsLoss, BCEWithLogitsLossKernelMod);
}  // namespace kernel
}  // namespace mindspore
