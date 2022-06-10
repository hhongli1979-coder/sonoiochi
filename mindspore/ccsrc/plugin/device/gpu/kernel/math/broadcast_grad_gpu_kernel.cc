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

#include "plugin/device/gpu/kernel/math/broadcast_grad_gpu_kernel.h"
#include <memory>
#include <algorithm>
#include "mindspore/core/ops/grad/maximum_grad.h"
#include "mindspore/core/ops/grad/minimum_grad.h"

namespace mindspore {
namespace kernel {
bool BroadcastOpGradGpuKernelMod::GetOpType() {
  const std::map<std::string, BroadcastGradOpType> kBroadcastTypeMap = {
    {prim::kPrimMaximumGrad->name(), BROADCAST_GRAD_TYPE_MAXIMUM},
    {prim::kPrimMinimumGrad->name(), BROADCAST_GRAD_TYPE_MINIMUM},
  };
  auto iter = kBroadcastTypeMap.find(kernel_name_);
  if (iter == kBroadcastTypeMap.end()) {
    MS_LOG(ERROR) << "For 'MaximumGrad' or 'MinimumGrad', it only support max and min grad, but got " << kernel_name_;
    return false;
  } else {
    op_type_ = iter->second;
  }
  return true;
}

bool BroadcastOpGradGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                       const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  if (!GetOpType()) {
    return false;
  }
  if (op_type_ == BROADCAST_GRAD_TYPE_MAXIMUM) {
    auto kernel_ptr = std::make_shared<ops::MaximumGrad>(base_operator->GetPrim());
    grad_x_ = kernel_ptr->get_grad_x();
    grad_y_ = kernel_ptr->get_grad_y();
  } else {
    auto kernel_ptr = std::make_shared<ops::MinimumGrad>(base_operator->GetPrim());
    grad_x_ = kernel_ptr->get_grad_x();
    grad_y_ = kernel_ptr->get_grad_y();
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int BroadcastOpGradGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                        const std::vector<KernelTensorPtr> &inputs,
                                        const std::vector<KernelTensorPtr> &outputs,
                                        const std::map<uint32_t, tensor::TensorPtr> &) {
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  x1_shape_.clear();
  auto origin_x1_shape = inputs.at(kIndex0)->GetShapeVector();
  (void)std::transform(origin_x1_shape.begin(), origin_x1_shape.end(), std::back_inserter(x1_shape_), LongToSize);

  x2_shape_.clear();
  auto origin_x2_shape1 = inputs.at(kIndex1)->GetShapeVector();
  (void)std::transform(origin_x2_shape1.begin(), origin_x2_shape1.end(), std::back_inserter(x2_shape_), LongToSize);

  dy_shape_.clear();
  auto origin_dy_shape = inputs.at(kIndex2)->GetShapeVector();
  (void)std::transform(origin_dy_shape.begin(), origin_dy_shape.end(), std::back_inserter(dy_shape_), LongToSize);

  is_null_input_ = CHECK_SHAPE_NULL(x1_shape_, kernel_name_, "x1") || CHECK_SHAPE_NULL(x2_shape_, kernel_name_, "x2") ||
                   CHECK_SHAPE_NULL(dy_shape_, kernel_name_, "dy");
  if (is_null_input_) {
    return KRET_OK;
  }
  need_broadcast_ = broadcast_utils::IsBroadcast(x1_shape_, x2_shape_);
  if (!need_broadcast_) {
    return KRET_OK;
  }
  if (!broadcast_utils::AlignedBroadCastShape(dy_shape, &x1_shape, &x2_shape)) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it's dimension of input x1 and x2 can not broadcast:  " << x1_shape
                  << " vs " << x2_shape;
    return KRET_RESIZE_FAILED;
  }
  return KRET_OK;
}

template <typename T>
bool BroadcastOpGradGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,

                                               const std::vector<AddressPtr> &outputs) {
  auto x1 = GetDeviceAddress<T>(inputs, kIndex0);
  auto x2 = GetDeviceAddress<T>(inputs, kIndex1);
  auto dy = GetDeviceAddress<T>(inputs, kIndex2);
  auto dx1 = GetDeviceAddress<T>(outputs, kIndex0);
  auto dx2 = GetDeviceAddress<T>(outputs, kIndex1);

  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(dx1, 0, outputs[kIndex0]->size, reinterpret_cast<cudaStream_t>(cuda_stream_)),
    "BroadcastOpGradGpuKernelMod cudaMemSet Failed");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(dx2, 0, outputs[kIndex1]->size, reinterpret_cast<cudaStream_t>(cuda_stream_)),
    "BroadcastOpGradGpuKernelMod cudaMemSet Failed");
  if (need_broadcast_) {
    BroadcastGrad(x1_shape_[kIndex0], x1_shape_[kIndex1], x1_shape_[kIndex2], x1_shape_[kIndex3], x1_shape_[kIndex4],
                  x1_shape_[kIndex5], x1_shape_[kIndex6], x2_shape_[kIndex0], x2_shape_[kIndex1], x2_shape_[kIndex2],
                  x2_shape_[kIndex3], x2_shape_[kIndex4], x2_shape_[kIndex5], x2_shape_[kIndex6], dy_shape_[kIndex0],
                  dy_shape_[kIndex1], dy_shape_[kIndex2], dy_shape_[kIndex3], dy_shape_[kIndex4], dy_shape_[kIndex5],
                  dy_shape_[kIndex6], grad_x_, grad_y_, op_type_, x1, x2, dy, dx1, dx2, device_id_,
                  reinterpret_cast<cudaStream_t>(cuda_stream_));
  } else {
    output_num_ = outputs[kIndex0]->size / sizeof(T);
    NoBroadcastGrad(output_num_, grad_x_, grad_y_, op_type_, x1, x2, dy, dx1, dx2, device_id_,
                    reinterpret_cast<cudaStream_t>(cuda_stream_));
  }
  return true;
}

const std::vector<std::pair<KernelAttr, BroadcastOpGradGradGpuKernelMod::KernelRunFunc>>
  &BroadcastOpGradGradGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, BroadcastOpGradGradGpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt32),
     &BroadcastOpGradGpuKernelMod::LaunchKernel<int>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &BroadcastOpGradGpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeFloat16),
     &BroadcastOpGradGpuKernelMod::LaunchKernel<half>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32),
     &BroadcastOpGradGpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeFloat64),
     &BroadcastOpGradGpuKernelMod::LaunchKernel<double>},
  };
  return func_list;
}

std::vector<KernelAttr> BroadcastOpGradGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, BroadCastFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, MinimumGrad, BroadcastOpGradGpuKernelMod);
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, MaximumGrad, BroadcastOpGradGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
