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

#include "plugin/device/cpu/kernel/sparse_apply_momentum_cpu_kernel.h"

#include <algorithm>
#include <utility>

#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseApplyMomentumInputsNum = 6;
constexpr size_t kSparseApplyMomentumOutputsNum = 1;
}  // namespace

void SparseApplyMomentumCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  const int VAR_NO = 0, ACCUM_NO = 1, LR_NO = 2, GRAD_NO = 3, INDICES_NO = 4, MOMENTUM_NO = 5;
  std::vector<size_t> var_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, VAR_NO);
  std::vector<size_t> accum_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, ACCUM_NO);
  std::vector<size_t> lr_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, LR_NO);
  std::vector<size_t> grad_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, GRAD_NO);
  std::vector<size_t> indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, INDICES_NO);
  std::vector<size_t> momentum_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, MOMENTUM_NO);
  if (var_shape.empty()) {
    MS_LOG(EXCEPTION) << "var must be at least 1D";
  } else {
    var_first_dim_size_ = var_shape[0];
  }
  if (!IsSameShape(var_shape, accum_shape)) {
    MS_LOG(EXCEPTION) << "var and accum should have the same shape";
  }
  if (var_shape.size() != grad_shape.size()) {
    MS_LOG(EXCEPTION) << "var and grad should have the same shape size";
  }
  for (size_t i = 1; i < var_shape.size(); ++i) {
    if (var_shape[i] != grad_shape[i]) {
      MS_LOG(EXCEPTION) << "The shape of var and grad must equal in dimension " << i;
    }
    var_outer_dim_size_ *= var_shape[i];
  }
  if (indices_shape.size() != 1) {
    MS_LOG(EXCEPTION) << "indices must be a 1D vector";
  }
  indices_size_ = indices_shape[0];
  if (grad_shape[0] != indices_size_) {
    MS_LOG(EXCEPTION) << "The first dimension of grad shape must be equal to indices";
  }
  if (!lr_shape.empty()) {
    MS_LOG(EXCEPTION) << "lr is not a scalar";
  }
  if (!momentum_shape.empty()) {
    MS_LOG(EXCEPTION) << "momentum is not a scalar";
  }
  if (common::AnfAlgo::HasNodeAttr(USE_NESTEROV, kernel_node)) {
    use_nesterov_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, USE_NESTEROV);
  }

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "SparseApplyMomentum does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}

template <typename I, typename T>
bool SparseApplyMomentumCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                   const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseApplyMomentumInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseApplyMomentumOutputsNum, kernel_name_);

  auto var = reinterpret_cast<T *>(inputs[0]->addr);
  auto accum = reinterpret_cast<T *>(inputs[1]->addr);
  auto lr = reinterpret_cast<T *>(inputs[2]->addr)[0];
  auto grad = reinterpret_cast<T *>(inputs[3]->addr);
  auto indices = reinterpret_cast<I *>(inputs[4]->addr);
  auto momentum = reinterpret_cast<T *>(inputs[5]->addr)[0];
  auto output = reinterpret_cast<T *>(outputs[0]->addr);

  for (size_t i = 0; i < indices_size_; ++i) {
    I index = indices[i];
    if (index < 0 || LongToSize(index) >= var_first_dim_size_) {
      MS_LOG(EXCEPTION) << "Index" << index << " in indices is out of range after unique process";
    }
    size_t start_index = var_outer_dim_size_ * static_cast<size_t>(index);
    size_t end_index = start_index + var_outer_dim_size_;
    for (size_t j = start_index, k = var_outer_dim_size_ * i; j < end_index; ++j, ++k) {
      accum[j] = accum[j] * momentum + grad[k];
      if (use_nesterov_) {
        var[j] -= lr * grad[k] + lr * momentum * accum[j];
      } else {
        var[j] -= lr * accum[j];
      }
    }
  }
  size_t copy_size = var_first_dim_size_ * var_outer_dim_size_ * sizeof(T);
  auto ret = memcpy_s(output, copy_size, var, copy_size);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "memcpy_s error, errorno" << ret;
  }
  return true;
}

std::vector<std::pair<KernelAttr, SparseApplyMomentumCpuKernelMod::SparseApplyMomentumFunc>>
  SparseApplyMomentumCpuKernelMod::func_list_ = {{KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddOutputAttr(kNumberTypeInt8),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, int8_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddOutputAttr(kNumberTypeInt16),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, int16_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddOutputAttr(kNumberTypeInt32),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, int32_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddOutputAttr(kNumberTypeInt64),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, int64_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddOutputAttr(kNumberTypeUInt8),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, uint8_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddOutputAttr(kNumberTypeUInt16),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, uint16_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddOutputAttr(kNumberTypeUInt32),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, uint32_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddOutputAttr(kNumberTypeUInt64),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, uint64_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddOutputAttr(kNumberTypeFloat16),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, float16>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddOutputAttr(kNumberTypeFloat32),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, float>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddOutputAttr(kNumberTypeFloat64),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int32_t, double>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt8)
                                                    .AddOutputAttr(kNumberTypeInt8),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, int8_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt16)
                                                    .AddOutputAttr(kNumberTypeInt16),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, int16_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt32)
                                                    .AddOutputAttr(kNumberTypeInt32),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, int32_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddOutputAttr(kNumberTypeInt64),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, int64_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeUInt8)
                                                    .AddOutputAttr(kNumberTypeUInt8),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, uint8_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeUInt16)
                                                    .AddOutputAttr(kNumberTypeUInt16),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, uint16_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeUInt32)
                                                    .AddOutputAttr(kNumberTypeUInt32),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, uint32_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeUInt64)
                                                    .AddOutputAttr(kNumberTypeUInt64),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, uint64_t>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeFloat16)
                                                    .AddOutputAttr(kNumberTypeFloat16),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, float16>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeFloat32)
                                                    .AddOutputAttr(kNumberTypeFloat32),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, float>},
                                                 {KernelAttr()
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddInputAttr(kNumberTypeInt64)
                                                    .AddInputAttr(kNumberTypeFloat64)
                                                    .AddOutputAttr(kNumberTypeFloat64),
                                                  &SparseApplyMomentumCpuKernelMod::LaunchKernel<int64_t, double>}};

std::vector<KernelAttr> SparseApplyMomentumCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseApplyMomentumFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseApplyMomentum, SparseApplyMomentumCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
