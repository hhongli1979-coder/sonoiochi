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

#include <mindspore/core/abstract/utils.h>
#include "abstract/utils.h"
#include "plugin/device/gpu/kernel/nn/deformable_offsets_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/deformable_offsets_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kPadSize = 4;
constexpr size_t kTopPadIndex = 0;
constexpr size_t kBottomPadIndex = 1;
constexpr size_t kLeftPadIndex = 2;
constexpr size_t kRightPadIndex = 3;
}  // namespace

bool DeformableOffsetsGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &workspace,
                                           const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  return kernel_func_(this, inputs, workspace, outputs, stream_ptr);
}

bool DeformableOffsetsGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::DeformableOffsets>(base_operator);
  kernel_name_ = kernel_ptr->name();
  if (inputs.size() != 2 || outputs.size() != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it should get two inputs and one output, but got " << inputs.size()
                  << "inputs and " << outputs.size() << " outputs";
    return false;
  }
  auto tensor_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(tensor_attr, GetOpSupport());
  if (!is_match) {
    return false;
  }
  kernel_func_ = func_list_[index].second;
  type_size_ = abstract::TypeIdSize(inputs[0]->GetDtype());

  if (!CheckParam(kernel_ptr)) {
    return false;
  }
  Resize(base_operator, inputs, outputs);
  return true;
}

bool DeformableOffsetsGpuKernelMod::CheckParam(const std::shared_ptr<ops::DeformableOffsets> &kernel) {
  strides_ = kernel->get_strides();
  if (strides_.size() != 4 || strides_[0] != 1 || strides_[1] != 1) {
    MS_LOG(ERROR) << "Get invalid strides attr form " << kernel_name_
                  << ", strides should be a vector constructed by 4 integer and n&c dim should be 1, but got"
                  << strides_;
    return false;
  }
  pads_ = kernel->get_pads();
  if (pads_.size() != 4) {
    MS_LOG(ERROR) << "Get invalid pads attr form " << kernel_name_
                  << ", padding should be a vector constructed by 4 integer, but got" << pads_;
    return false;
  }
  kernel_size_ = kernel->get_kernel_size();
  if (kernel_size_.size() != 2) {
    MS_LOG(ERROR) << "Get invalid ksize attr form " << kernel_name_
                  << ", ksize should be a vector constructed by 2 integer, but got" << kernel_size_;
    return false;
  }
  dilations_ = kernel->get_dilations();
  if (dilations_.size() != 4 || dilations_[0] != 1 || dilations_[1] != 1) {
    MS_LOG(ERROR) << "Get invalid dilations attr form " << kernel_name_
                  << ", dilations should be a vector constructed by 4 integer and n&c dim should be 1, but got"
                  << dilations_;
    return false;
  }
  data_format_ = kernel->get_data_format();
  if (data_format_ != kOpFormat_NCHW && data_format_ != kOpFormat_NHWC) {
    MS_LOG(ERROR) << kernel_name_ << " only supports input with format NCHW or NHWC, but got format " << data_format_;
    return false;
  }
  deformable_groups_ = kernel->get_deformable_groups();
  modulated_ = kernel->get_modulated();
  if (!modulated_) {
    MS_LOG(ERROR) << kernel_name_ << "only support v2, and the modulated should be true, but got false";
    return false;
  }
  return true;
}

int DeformableOffsetsGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs,
                                          const std::map<uint32_t, tensor::TensorPtr> &) {
  if (KernelMod::Resize(base_operator, inputs, outputs) == KRET_UNKNOWN_SHAPE) {
    return KRET_UNKNOWN_SHAPE;
  }
  const auto &x_shape = inputs[0]->GetShapeVector();
  n_ = x_shape[0];
  c_ = x_shape[1];
  x_h_ = x_shape[2];
  x_w_ = x_shape[3];
  output_h_ = outputs[0]->GetShapeVector()[2];
  output_w_ = outputs[0]->GetShapeVector()[3];
  position_grid_num_ = output_w_ * output_h_;
  auto position_grid_size = position_grid_num_ * 2 * sizeof(int);
  workspace_size_list_.emplace_back(position_grid_size);
  return KRET_OK;
}

template <class T>
bool DeformableOffsetsGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                 const std::vector<AddressPtr> &workspace,
                                                 const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  int *position_addr = GetDeviceAddress<int>(workspace, 0);
  const int num = output_h_ * output_w_;
  GenPositionGrid(kernel_size_[0], kernel_size_[1], strides_[2], strides_[3], dilations_[2], dilations_[3], output_w_,
                  pads_[2], pads_[0], num, position_addr, device_id_, reinterpret_cast<cudaStream_t>(stream_ptr));

  T *x_addr = GetDeviceAddress<T>(inputs, 0);
  T *offsets_addr = GetDeviceAddress<T>(inputs, 1);
  T *output_addr = GetDeviceAddress<T>(outputs, 0);
  DeformableOffsets(x_addr, offsets_addr, position_addr, n_, c_, x_h_, x_w_, deformable_groups_, kernel_size_[0],
                    kernel_size_[1], output_h_, output_w_, output_addr, device_id_,
                    reinterpret_cast<cudaStream_t>(stream_ptr));
  return true;
}

std::vector<std::pair<KernelAttr, DeformableOffsetsGpuKernelMod::LaunchKernelFunc>>
  DeformableOffsetsGpuKernelMod::func_list_ = {{KernelAttr()
                                                  .AddInputAttr(kNumberTypeFloat32, kOpFormat_NCHW)
                                                  .AddInputAttr(kNumberTypeFloat32, kOpFormat_NCHW)
                                                  .AddOutputAttr(kNumberTypeFloat32, kOpFormat_NCHW),
                                                &DeformableOffsetsGpuKernelMod::LaunchKernel<float>},
                                               {KernelAttr()
                                                  .AddInputAttr(kNumberTypeFloat16, kOpFormat_NCHW)
                                                  .AddInputAttr(kNumberTypeFloat16, kOpFormat_NCHW)
                                                  .AddOutputAttr(kNumberTypeFloat16, kOpFormat_NCHW),
                                                &DeformableOffsetsGpuKernelMod::LaunchKernel<half>}};

std::vector<KernelAttr> DeformableOffsetsGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, LaunchKernelFunc> &item) { return item.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, DeformableOffsets, DeformableOffsetsGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
