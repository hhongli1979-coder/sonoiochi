/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/nn/sparse_softmax_cross_entropy_with_logits_gpu_kernel.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
bool SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                                   const std::vector<AddressPtr> &workspace,
                                                                   const std::vector<AddressPtr> &outputs,
                                                                   void *stream_ptr) {
  T *logits_addr = GetDeviceAddress<T>(inputs, 0);
  S *labels_addr = GetDeviceAddress<S>(inputs, 1);
  T *output_addr = GetDeviceAddress<T>(outputs, 0);
  T *softmax_output_logits = GetDeviceAddress<T>(workspace, 0);

  const float alpha = 1;
  const float beta = 0;
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
    cudnnSoftmaxForward(cudnn_handle_, algo_, mode_, &alpha, logits_descriptor_, logits_addr, &beta,
                        softmax_output_descriptor_, softmax_output_logits),
    "cudnnSoftmaxForward failed.");

  if (is_grad_) {
    CrossEntropyGradWithSparse(softmax_output_logits, labels_addr, batch_size_, channel_size_, output_addr,
                               reinterpret_cast<cudaStream_t>(stream_ptr));
  } else {
    CrossEntropyWithSparse(softmax_output_logits, labels_addr, batch_size_, channel_size_, output_addr,
                           reinterpret_cast<cudaStream_t>(stream_ptr));
  }
  return true;
}

std::vector<std::pair<
  KernelAttr, SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod::SparseSoftmaxCrossEntropyWithLogitsGpuLaunchFunc>>
  SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod::func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
     &SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod::LaunchKernel<float, float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
     &SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod::LaunchKernel<float, float>},
};

std::vector<KernelAttr> SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](
      const std::pair<KernelAttr,
                      SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod::SparseSoftmaxCrossEntropyWithLogitsGpuLaunchFunc>
        &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseSoftmaxCrossEntropyWithLogits,
                      SparseSoftmaxCrossEntropyWithLogitsGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
