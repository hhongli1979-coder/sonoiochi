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

#include "plugin/device/gpu/kernel/arrays/extract_volume_patches_gpu_kernel.h"
#include <utility>
#include <string>
#include <algorithm>
#include <memory>
#include "mindapi/base/type_id.h"
#include "Eigen/Core"
#include "unsupported/Eigen/CXX11/Tensor"
#include "unsupported/Eigen/CXX11/src/Tensor/TensorDeviceDefault.h"

namespace mindspore {
namespace kernel {
namespace {
Eigen::PaddingType String2EigenPadding(const std::string &padding) {
  if (padding == "VALID") {
    return Eigen::PADDING_VALID;
  } else if (padding == "SAME") {
    return Eigen::PADDING_SAME;
  }
  return Eigen::PADDING_SAME;
}
}  // namespace

bool ExtractVolumePatchesGpuKernelMod::Init(const BaseOperatorPtr &base_operator, 
                                            const std::vector<KernelTensorPtr> &inputs,
                                            const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::ExtractVolumePatches>(base_operator);
  if (!kernel_ptr) {
    MS_LOG(EXCEPTION) << "cast ExtractVolumePatches ops failed!";
    return false;
  }  
  kernel_name_ = kernel_ptr->name();
  kernel_size_ = kernel_ptr->get_kernel_size();
  strides_ = kernel_ptr->get_strides();
  padding_ = kernel_ptr->get_padding();
  input_shape_ = inputs[0]->GetShapeVector();
  output_shape_ = outputs[0]->GetShapeVector();
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  return true;
}

int ExtractVolumePatchesGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, 
                                             const std::vector<KernelTensorPtr> &inputs,
                                             const std::vector<KernelTensorPtr> &outputs,
                                             const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  ResetResource();
  int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != KRET_OK) {
    return ret;
  }
  auto input_shape = inputs.at(kIndex0)->GetShapeVector();
  (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(input_shape_), LongToSize);
  input_elements_ = std::accumulate(input_shape_.begin(), input_shape_.end(), size_t(1), std::multiplies<size_t>());
  // Check if the shape of inputs is correct.
  if (!CheckShapeOfInputs(inputs)) {
    return KRET_RESIZE_FAILED;
  }
  // Check if <ops::ExtractVolumePatches> infer output shape correctly.
  if (!CheckShapeOfOutputs(outputs)) {
    return KRET_RESIZE_FAILED;
  }
  return KRET_OK;
}

void ExtractVolumePatchesGpuKernelMod::ResetResource() noexcept {
  is_null_input_ = false;
  input_elements_ = 0;
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

template <typename T>
bool ExtractVolumePatchesGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                    const std::vector<AddressPtr> &workspace, 
                                                    const std::vector<AddressPtr> &outputs) {
  constexpr size_t kd = 2, kh = 3, kw = 4;
  constexpr size_t sd = 2, sh = 3, sw = 4;
  T *input_ptr = GetDeviceAddress<T>(inputs, kIndex0);
  T *output_ptr = GetDeviceAddress<T>(outputs, kIndex0);
  kernel_d = kernel_size_[kd];
  kernel_h = kernel_size_[kh];
  kernel_w = kernel_size_[kw];
  strides_d = strides_[sd];
  strides_h = strides_[sh];
  strides_w = strides_[sw];
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemset(output, 0, outputs.at(kIndex0)->size),
                                      "For ExtractVolumePatchesGpuKernelMod failed to cudaMemset");
  CalExtractVolumePatches(input_ptr,kernel_d, kernel_h, kernel_w, 
                                    strides_d, strides_h,strides_w,
                                    padding_, input_elements_,output_ptr, device_id_, reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

const std::vector<std::pair<KernelAttr, ExtractVolumePatchesGpuKernelMod::KernelRunFunc>> &ExtractVolumePatchesGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, ExtractVolumePatchesPtrCreatorFunc>> func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64), CreateExtractVolumePatchesKernelPtr<double>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32), CreateExtractVolumePatchesKernelPtr<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16), CreateExtractVolumePatchesKernelPtr<half>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64), CreateExtractVolumePatchesKernelPtr<int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32), CreateExtractVolumePatchesKernelPtr<int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16), CreateExtractVolumePatchesKernelPtr<int16_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8), CreateExtractVolumePatchesKernelPtr<int8_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),CreateExtractVolumePatchesKernelPtr<uint64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),CreateExtractVolumePatchesKernelPtr<uint32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),CreateExtractVolumePatchesKernelPtr<uint16_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8), CreateExtractVolumePatchesKernelPtr<uint8_t>}
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, ExtractVolumePatches, ExtractVolumePatchesGpuKernelMod);                              
}  // namespace kernel
}  // namespace mindspore
