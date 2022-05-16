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
#include "mindspore/core/ops/rnntloss.h"
#include "abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/rnntloss_impl.cuh"

namespace mindspore {
namespace kernel {
bool RnntLossGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_name_ = base_operator->name();
  if (kernel_name_ != prim::kPrimRNNTLoss->name()) {
    MS_LOG(ERROR) << "The node is not RNNTLoss, but got " << kernel_name_;
    return false;
  }
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }

  auto kernel_ptr = std::make_shared<ops::RNNTLoss>(base_operator->GetPrim());
  auto blank_label = kernel_ptr->get_blank_label();
  (void)std::transform(blank_label.begin(), blank_label.end(), std::back_inserter(blank_label_),
                       [](const int64_t &value) { return LongToInt(value); });

  // need resize()?

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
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
  auto input_shape_ = inputs.at(kIndex0)->GetShapeVector();
  if (input_shape_.size() != 4) {
    MS_LOG(ERROR) << "The shape size of input 0 is wrong, expect have 4 dims.";
    return false;
  }
  size_t input_size0 = std::accumulate(input_shape_.begin(), input_shape_.end(), 1, std::multiplies<size_t>());
  input_size_list_.push_back(input_size0 * unit_size_);
  input_size_list_.push_back(input_shape_[kIndex0] * (input_shape_[kIndex2] - 1) * sizeof(int32_t));
  input_size_list_.push_back(input_shape_[kIndex0] * sizeof(int32_t));
  input_size_list_.push_back(input_shape_[kIndex0] * sizeof(int32_t));

  output_size_list_.push_back(input_shape_[kIndex0] * sizeof(int32_t));
  output_size_list_.push_back(input_size0 * unit_size_);
  // workspace: alphas[maxB, maxT, maxU], llForward[maxB],  betas[maxB, maxT, maxU], llBackward[maxB]
  workspace_size_list_.push_back(input_shape_[kIndex0] * input_shape_[kIndex1] * input_shape_[kIndex2] * unit_size_);
  workspace_size_list_.push_back(input_shape_[kIndex0] * unit_size_);
  workspace_size_list_.push_back(input_shape_[kIndex0] * input_shape_[kIndex1] * input_shape_[kIndex2] * unit_size_);
  workspace_size_list_.push_back(input_shape_[kIndex0] * unit_size_);
  return KRET_OK;
}

template <typename T>
bool RnntLossGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                        const std::vector<AddressPtr> &outputs) {
  T *acts = GetDeviceAddress<T>(inputs, kIndex0);
  int32_t *labels = GetDeviceAddress<int32_t>(inputs, kIndex1);
  int32_t *input_lengths = GetDeviceAddress<int32_t>(inputs, kIndex2);
  int32_t *label_lengths = GetDeviceAddress<int32_t>(inputs, kIndex3);

  int32_t *costs = GetDeviceAddress<int32_t>(outputs, kIndex0);
  T *grads = GetDeviceAddress<T>(outputs, kIndex1);

  T *alphas = GetDeviceAddress<T>(workspace, kIndex0);
  T *llforward = GetDeviceAddress<T>(workspace, kIndex1);
  T *betas = GetDeviceAddress<T>(workspace, kIndex2);
  T *llbackward = GetDeviceAddress<T>(workspace, kIndex3);

  RnntLossForward(acts, labels, input_lengths, label_lengths, blank_label_, input_shape_, costs, grads, alphas,
                  llforward, betas, llbackward, device_id_, reinterpret_cast<cudaStream_t>(cuda_stream_));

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
