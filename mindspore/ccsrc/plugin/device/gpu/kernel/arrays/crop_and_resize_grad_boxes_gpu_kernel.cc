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

#include "plugin/device/gpu/kernel/arrays/crop_and_resize_grad_boxes_gpu_kernel.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include <memory>
#include <map>
#include "include/curand.h"
#include "mindspore/core/ops/crop_and_resize_grad_boxes.h"
#include "mindspore/ccsrc/kernel/kernel.h"
#include "abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/crop_and_resize_grad_boxes_impl.cuh"
namespace mindspore {
namespace kernel {
bool CropAndResizeGradBoxesGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                              const std::vector<KernelTensorPtr> &inputs,
                                              const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  if (kernel_name_ != prim::kPrimCropAndResizeGradBoxes->name()) {
    MS_LOG(ERROR) << "For 'CropAndResizeGradBoxesGpuKernelMod' should get"
                  << "CropAndResizeGradBoxes but get invalid kernel name : " << kernel_name_;
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  cudnn_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();
  return true;
}

int CropAndResizeGradBoxesGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                               const std::vector<KernelTensorPtr> &inputs,
                                               const std::vector<KernelTensorPtr> &outputs,
                                               const std::map<uint32_t, tensor::TensorPtr> &) {
  kernel_name_ = base_operator->name();
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs) != KRET_OK) {
    return ret;
  }
  for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  grads_shape_ = std::vector<int64_t>(inputs.at(kGrads)->GetDeviceShapeAdaptively().begin(),
                                      inputs.at(kGrads)->GetDeviceShapeAdaptively().end());
  image_shape_ = std::vector<int64_t>(inputs.at(kImages)->GetDeviceShapeAdaptively().begin(),
                                      inputs.at(kImages)->GetDeviceShapeAdaptively().end());
  boxes_shape_ = std::vector<int64_t>(inputs.at(kBoxes)->GetDeviceShapeAdaptively().begin(),
                                      inputs.at(kBoxes)->GetDeviceShapeAdaptively().end());
  box_in_shape_ = std::vector<int64_t>(inputs.at(kBoxIndex)->GetDeviceShapeAdaptively().begin(),
                                       inputs.at(kBoxIndex)->GetDeviceShapeAdaptively().end());
  output_shape_ = std::vector<int64_t>(outputs.at(kOutputIndex)->GetDeviceShapeAdaptively().begin(),
                                       outputs.at(kOutputIndex)->GetDeviceShapeAdaptively().end());
  grads_elements_ = std::accumulate(grads_shape_.begin(), grads_shape_.end(), 1, std::multiplies<int64_t>());
  image_elements_ = std::accumulate(image_shape_.begin(), image_shape_.end(), 1, std::multiplies<int64_t>());
  boxes_elements_ = std::accumulate(boxes_shape_.begin(), boxes_shape_.end(), 1, std::multiplies<int64_t>());
  box_in_elements_ = std::accumulate(box_in_shape_.begin(), box_in_shape_.end(), 1, std::multiplies<int64_t>());
  output_elements_ = std::accumulate(output_shape_.begin(), output_shape_.end(), 1, std::multiplies<int64_t>());
  grads_unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kGrads).first);
  image_unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kImages).first);
  boxes_unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kBoxes).first);
  box_in_unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kBoxIndex).first);
  output_unit_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(kOutputIndex).first);
  ResetResource();
  int64_t input_grads_shape_len = grads_shape_.size();
  if (input_grads_shape_len != kGradsShapeLen) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', CropAndResizeGradBoxes supports only" << kGradsShapeLen
                  << "-D for grads tensor, but got " << input_grads_shape_len << "-D.";
  }
  num_boxes_ = grads_shape_[kNumBoxes];
  crop_height_ = grads_shape_[kHeight];
  crop_width_ = grads_shape_[kWidth];
  crop_depth_ = grads_shape_[kDepth];
  //  input image
  int64_t input_image_shape_len = image_shape_.size();
  if (input_image_shape_len != kImageShapeLen) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', CropAndResizeGradBoxes supports only" << kImageShapeLen
                  << "-D for images tensor, but got " << input_image_shape_len << "-D.";
  }
  image_batch_ = image_shape_[kBatch];
  image_height_ = image_shape_[kHeight];
  image_width_ = image_shape_[kWidth];
  depth_ = image_shape_[kDepth];
  //  input boxes
  int64_t input_boxes_shape_len = boxes_shape_.size();
  if (input_boxes_shape_len != kBoxesShapeLen) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', CropAndResizeGradBoxes supports only" << kBoxesShapeLen
                  << "-D for boxes tensor, but got " << input_boxes_shape_len << "-D.";
  }
  if (boxes_shape_[1] != kCoordinateLen) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', CropAndResizeGradBoxes supports the size of " << kCoordinateLen
                  << " for boxes, but got " << boxes_shape_[1] << "for boxes.";
  }
  //  input box_index
  int64_t input_box_index_shape_len = box_in_shape_.size();
  if (input_box_index_shape_len != kBoxIndexShapeLen) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', CropAndResizeGradBoxes supports only" << kBoxIndexShapeLen
                  << "-D for box_index tensor, but got " << input_box_index_shape_len << "-D.";
  }
  //  output
  int64_t output_shape_len = output_shape_.size();
  if (output_shape_len != kOutputShapeLen) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', CropAndResizeGradBoxes supports only" << kOutputShapeLen
                  << "-D for output tensor, but got " << output_shape_len << "-D.";
  }
  return KRET_OK;
}

void CropAndResizeGradBoxesGpuKernelMod::ResetResource() noexcept {
  input_size_list_.clear();
  output_size_list_.clear();
  input_size_list_.push_back(grads_elements_ * grads_unit_size_);
  input_size_list_.push_back(image_elements_ * image_unit_size_);
  input_size_list_.push_back(boxes_elements_ * boxes_unit_size_);
  input_size_list_.push_back(box_in_elements_ * box_in_unit_size_);
  output_size_list_.push_back(output_elements_ * output_unit_size_);
}

template <typename T, typename G>
bool CropAndResizeGradBoxesGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                      const std::vector<AddressPtr> &workspace,
                                                      const std::vector<AddressPtr> &outputs) {
  G *grads = GetDeviceAddress<G>(inputs, kGrads);
  T *images = GetDeviceAddress<T>(inputs, kImages);
  G *boxes = GetDeviceAddress<G>(inputs, kBoxes);
  int *box_ind = GetDeviceAddress<int>(inputs, kBoxIndex);
  G *outputDatas = GetDeviceAddress<G>(outputs, kOutputIndex);
  const int64_t size = num_boxes_ * crop_height_ * crop_width_ * crop_depth_;
  CropAndResizeGradBoxesForward(size, grads, images, boxes, box_ind, num_boxes_, image_batch_, image_height_,
                                image_width_, crop_height_, crop_width_, depth_, outputDatas, device_id_,
                                reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

std::vector<std::pair<KernelAttr, CropAndResizeGradBoxesGpuKernelMod::CropAndResizeGradBoxesFunc>>
  CropAndResizeGradBoxesGpuKernelMod::func_list_ = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<uint8_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<uint16_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int8_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int16_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int32_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int64_t, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<half, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<float, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<double, float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<uint8_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<uint16_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int8_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int16_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int32_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<int64_t, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<half, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<float, double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &CropAndResizeGradBoxesGpuKernelMod::LaunchKernel<double, double>}};

std::vector<KernelAttr> CropAndResizeGradBoxesGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, CropAndResizeGradBoxesFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, CropAndResizeGradBoxes, CropAndResizeGradBoxesGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
