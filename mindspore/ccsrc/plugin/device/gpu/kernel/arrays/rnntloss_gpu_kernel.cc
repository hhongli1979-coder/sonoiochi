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
#include "plugin/device/gpu/kernel/arrays/rnntloss_gpu_kernel.h"

#include <utility>
#include <functional>
#include <memory>

namespace mindspore {
namespace kernel {

bool RnntLossGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (kernel_name_ != prim::kPrimRNNTLoss->name()) {
    MS_LOG(ERROR) << "The node is not RNNTLoss, but got " << kernel_name_;
    return false;
  }
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }

  auto kernel_ptr = std::make_shared<ops::RNNTLoss>(base_operator->GetPrim());
  blank_label_ = kernel_ptr->get_blank_label();  // 待实现，mindspore/core/ops/rnnt_loss.h/cc

  // need resize()?

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  if (!states_init_) {
    CHECK_CURAND_RET_WITH_EXCEPT(curandCreateGenerator(&cu_rand_generator_, CURAND_RNG_PSEUDO_DEFAULT),
                                 "Failed to create generator");
    MS_EXCEPTION_IF_NULL(cu_rand_generator_);
    CHECK_CURAND_RET_WITH_EXCEPT(curandSetPseudoRandomGeneratorSeed(cu_rand_generator_, time(NULL)),
                                 "Failed to SetPseudoRandomGeneratorSeed");
    states_init_ = true;
  }
  cudnn_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();
  return true;
}

int RnntLossGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs,
                                 const std::map<uint32_t, tensor::TensorPtr> &) {
  ResetResource();
  for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_INVALID_SHAPE;
    }
  }
  // shape:[B,T,U,V]
  auto input_shape = inputs.at(kIndex0)->GetShapeVector();
  if (input_shape.size() != 4) {
    MS_LOG(ERROR) << "The shape size of input 0 is wrong, expect have 4 dims.";
    return false;
  }
  size_t input_size0 = std::accumulate(input_shape.begin(), input_shape.end(), 1, multiplies<size_t>());
  input_size_list_.push_back(input_size0 * unit_size_);
  input_size_list_.push_back(input_shape[kIndex0] * (input_shape[kIndex2] - 1) * sizeof(int32_t));
  input_size_list_.push_back(input_shape[kIndex0] * sizeof(int32_t));
  input_size_list_.push_back(input_shape[kIndex0] * sizeof(int32_t));

  output_size_list_.push_back(input_shape[kIndex0] * sizeof(int32_t));
  output_size_list_.push_back(input_size0 * unit_size_);
  // workspace: alphas[maxB, maxT, maxU], llForward[maxB],  betas[maxB, maxT, maxU], llBackward[maxB]
  workspace_size_list_.push_back(input_shape[kIndex0] * input_shape[kIndex1] * input_shape[kIndex2] * unit_size_);
  workspace_size_list_.push_back(input_shape[kIndex0] * unit_size_);
  workspace_size_list_.push_back(input_shape[kIndex0] * input_shape[kIndex1] * input_shape[kIndex2] * unit_size_);
  workspace_size_list_.push_back(input_shape[kIndex0] * unit_size_);
  return KRET_OK;
}

template <typename T>
bool RnntLossGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs) {
  T *input = GetDeviceAddress<T>(inputs, kIndex0);
  T *output = GetDeviceAddress<T>(outputs, kIndex0);
  bool *mask = GetDeviceAddress<bool>(outputs, kIndex1);
  auto *rand_f = GetDeviceAddress<float>(workspace, kIndex0);
  
  CHECK_CURAND_RET_WITH_EXCEPT(curandSetStream(cu_rand_generator_, reinterpret_cast<cudaStream_t>(cuda_stream_)),
                               "For DropoutNDGpuKernelMod failed to set stream for generator");
  // For cu_rand_generator only supports float or double.
  // To generate random float data for every channel.
  CHECK_CURAND_RET_WITH_EXCEPT(curandGenerateUniform(cu_rand_generator_, rand_f, channels_),
                               "For DropoutNDGpuKernelMod failed to generate uniform");
  DropoutNDForward(input, mask, output, rand_f, input_elements_, keep_prob_, num_per_channel_, device_id_,
                   reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

std::vector<std::pair<KernelAttr, RnntLossGpuKernelMod::RNNTLossFunc>> RnntLossGpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt32)
     .AddOutputAttr(kNumberTypeInt32)
     .AddOutputAttr(kNumberTypeFloat16),
   &RnntLossGpuKernelMod::LaunchKernel<half>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt32)
     .AddOutputAttr(kNumberTypeInt32)
     .AddOutputAttr(kNumberTypeFloat32),
   &RnntLossGpuKernelMod::LaunchKernel<float>}};
std::vector<KernelAttr> RnntLossGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, RNNTLossFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, RNNTLoss, RnntLossGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
