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

#include "plugin/device/cpu/kernel/deformable_offsets_cpu_kernel.h"
#include <algorithm>
#include <random>
#include <utility>
#include <set>
#include <map>
#include <functional>
#include "ops/deformable_offsets.h"
#include "abstract/utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t inputs_size = 2;
constexpr size_t outputs_size = 1;
constexpr size_t strides_size = 4;
constexpr size_t pads_size = 4;
constexpr size_t kernel_size_size = 2;
constexpr size_t dilations_size = 4;
constexpr size_t x_shape_size = 4;
constexpr size_t output_shape_size = 4;
}  // namespace
bool DeformableOffsetsCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (inputs.size() != inputs_size || outputs.size() != outputs_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it should get " << inputs_size << " inputs and " << outputs_size
                  << " outputs, but got " << inputs.size() << " inputs and " << outputs.size() << " outputs.";
    return false;
  }
  auto kernel_ptr = std::make_shared<ops::DeformableOffsets>(base_operator->GetPrim());
  // Check args.
  data_format_ = kernel_ptr->get_data_format();
  if (data_format_ != kOpFormat_NCHW && data_format_ != kOpFormat_NHWC) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the inputs only support format NCHW and NHWC, but got "
                  << data_format_;
  }
  const uint64_t n_axis = 0;
  uint64_t c_axis = 1;
  if (data_format_ == kOpFormat_NHWC) {
    c_axis = 3;
  }
  strides_ = kernel_ptr->get_strides();
  if (strides_.size() != strides_size || strides_[n_axis] != 1 || strides_[c_axis] != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the 'strides' should be a vector with size " << strides_size
                  << " and the values according to N and C dimensions must be set to 1. But got 'strides': "
                  << strides_;
    return false;
  }
  pads_ = kernel_ptr->get_pads();
  if (pads_.size() != pads_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the 'pads' should be a vector with size " << pads_size
                  << ". But got 'pads': " << pads_;
    return false;
  }
  kernel_size_ = kernel_ptr->get_kernel_size();
  if (kernel_size_.size() != kernel_size_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the 'kernel_size' should be a vector with size " << kernel_size_size
                  << ". But got 'kernel_size': " << kernel_size_;
    return false;
  }
  dilations_ = kernel_ptr->get_dilations();
  if (dilations_.size() != dilations_size || dilations_[n_axis] != 1 || dilations_[c_axis] != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the 'dilations' should be a vector with size " << dilations_size
                  << " and the values according to N and C dimensions must be set to 1. But got 'dilations': "
                  << dilations_;
    return false;
  }
  deformable_groups_ = kernel_ptr->get_deformable_groups();
  modulated_ = kernel_ptr->get_modulated();
  if (!modulated_) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the value of 'modulated' only support to be set to True.";
    return false;
  }

  return MatchKernelFunc(base_operator, inputs, outputs);
}

int DeformableOffsetsCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs,
                                          const std::map<uint32_t, tensor::TensorPtr> &) {
  auto ret = KernelMod::Resize(base_operator, inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  auto x_shape = inputs.at(kIndex0)->GetShapeVector();
  if (x_shape.size() != x_shape_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the shape size of input 'x' should be " << x_shape_size
                  << ", but got " << x_shape.size();
  }
  n_ = x_shape[0];
  c_ = x_shape[1];
  x_h_ = x_shape[2];
  x_w_ = x_shape[3];

  auto output_shape = outputs.at(kIndex0)->GetShapeVector();
  if (output_shape.size() != output_shape_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the shape size of output 'y' should be " << output_shape_size
                  << ", but got " << output_shape.size();
  }
  output_h_ = output_shape[2];
  output_w_ = output_shape[3];
  position_grid_size_ = output_h_ * output_w_;
  workspace_size_list_.emplace_back(sizeof(size_t) * position_grid_size_ * 2);
  return KRET_OK;
}

template <typename T>
bool DeformableOffsetsCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                 const std::vector<AddressPtr> &workspaces,
                                                 const std::vector<AddressPtr> &outputs) {
  return true;
}

using KernelAttrAndDeformableOffsetsFuncList =
  std::vector<std::pair<KernelAttr, DeformableOffsetsCpuKernelMod::KernelRunFunc>>;
const KernelAttrAndDeformableOffsetsFuncList &DeformableOffsetsCpuKernelMod::GetFuncList() const {
  static const KernelAttrAndDeformableOffsetsFuncList func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &DeformableOffsetsCpuKernelMod::LaunchKernel<float16>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &DeformableOffsetsCpuKernelMod::LaunchKernel<float>}};
  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, DeformableOffsets, DeformableOffsetsCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
