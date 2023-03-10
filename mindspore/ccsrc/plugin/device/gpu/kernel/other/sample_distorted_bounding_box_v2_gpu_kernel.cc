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

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <functional>
#include <utility>
#include <vector>
#include "kernel/kernel.h"
#include "ops/sample_distorted_bounding_box_v2.h"
#include "plugin/device/gpu/hal/device/gpu_common.h"
#include "plugin/device/gpu/kernel/other/sample_distorted_bounding_box_v2_gpu_kernel.h"
#include "targets/x86_64-linux/include/cuda_runtime_api.h"
#include "targets/x86_64-linux/include/curand_kernel.h"
#include "targets/x86_64-linux/include/driver_types.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sample_distorted_bounding_box_v2_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
using KernelRunFunc = SampleDistortedBoundingBoxV2GpuKernelMod::KernelRunFunc;
#define ADD_KERNEL(image_size_dtype)  \
  KernelAttr()                        \
    .AddInputAttr(image_size_dtype)   \
    .AddInputAttr(kNumberTypeFloat32) \
    .AddInputAttr(kNumberTypeFloat32) \
    .AddOutputAttr(image_size_dtype)  \
    .AddOutputAttr(image_size_dtype)  \
    .AddOutputAttr(kNumberTypeFloat32)

constexpr size_t kOutputSize = 3;
constexpr size_t kInputSize = 3;
constexpr size_t kIndex0 = 0;
constexpr size_t kIndex1 = 1;
constexpr size_t kIndex2 = 2;
constexpr size_t kIndex3 = 3;
constexpr size_t kBBoxesDimension = 3;
constexpr size_t kShapeSize1 = 1;
constexpr size_t kShapeSize2 = 2;
constexpr size_t kShapeSize3 = 3;
constexpr size_t kShapeSize4 = 4;
constexpr size_t kNumber0 = 0;
constexpr float kFloatNum0 = 0.0;
constexpr float kFloatNum1 = 1.0;
}  // namespace

bool SampleDistortedBoundingBoxV2GpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                    const std::vector<KernelTensorPtr> &inputs,
                                                    const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();

  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  dtype_ = kernel_attr.GetInputAttr(kIndex0).first;
  unit_dtype_size_ = abstract::TypeIdSize(dtype_);

  auto kernel_ptr = std::make_shared<ops::SampleDistortedBoundingBoxV2>(base_operator->GetPrim());
  seed_ = static_cast<int64_t>(GetValue<int64_t>(kernel_ptr->GetAttr("seed")));
  seed2_ = static_cast<int64_t>(GetValue<int64_t>(kernel_ptr->GetAttr("seed2")));
  aspect_ratio_range_ = GetValue<std::vector<float>>(kernel_ptr->GetAttr("aspect_ratio_range"));
  area_range_ = GetValue<std::vector<float>>(kernel_ptr->GetAttr("area_range"));
  max_attempts_ = static_cast<int64_t>(GetValue<int64_t>(kernel_ptr->GetAttr("max_attempts")));
  use_image_if_no_bounding_boxes_ =
    static_cast<bool>(GetValue<bool>(kernel_ptr->GetAttr("use_image_if_no_bounding_boxes")));

  return true;
}

int SampleDistortedBoundingBoxV2GpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                     const std::vector<KernelTensorPtr> &inputs,
                                                     const std::vector<KernelTensorPtr> &outputs,
                                                     const std::map<uint32_t, tensor::TensorPtr> &) {
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }

  std::vector<int64_t> shape_image_size = std::vector<int64_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                                               inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  std::vector<int64_t> shape_bounding_boxes = std::vector<int64_t>(
    inputs.at(kIndex1)->GetDeviceShapeAdaptively().begin(), inputs.at(kIndex1)->GetDeviceShapeAdaptively().end());
  bounding_boxes_elements_ =
    std::accumulate(shape_bounding_boxes.begin(), shape_bounding_boxes.end(), 1, std::multiplies<int64_t>());
  size_t shape_dim_image_size = shape_image_size.size();
  size_t shape_dim_bounding_boxes = shape_bounding_boxes.size();
  if (shape_dim_image_size != kShapeSize1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', image_size must be 1-dimensional, got: ["
                      << shape_dim_image_size << "].";
  }
  if (shape_image_size[kIndex0] != kShapeSize3) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', image_size must contain 3 elements, got: ["
                      << shape_image_size[kIndex0] << "].";
  }
  if (shape_dim_bounding_boxes != kBBoxesDimension) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', bounding_boxes must be 3-dimensional"
                      << " [batch, num_boxes, coords], got: [" << shape_dim_bounding_boxes << "].";
  }
  if (shape_bounding_boxes[shape_dim_bounding_boxes - 1] != kShapeSize4) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', bounding_boxes must have shape [4], got: ["
                      << shape_bounding_boxes[shape_dim_bounding_boxes - 1] << "].";
  }
  if (max_attempts_ <= SizeToLong(kNumber0)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', max_attempts must be positive: [" << max_attempts_ << "].";
  }
  if (aspect_ratio_range_[kIndex1] <= kFloatNum0 || aspect_ratio_range_[kIndex0] <= kFloatNum0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', aspect_ratio_range must be positive: ["
                      << aspect_ratio_range_[kIndex0] << "], [" << aspect_ratio_range_[kIndex1] << "].";
  }
  if (area_range_[kIndex1] <= kFloatNum0 || area_range_[kIndex0] <= kFloatNum0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', area_range must be positive: [" << area_range_[kIndex0]
                      << "], [" << area_range_[kIndex1] << "].";
  }
  if (area_range_[kIndex1] > kFloatNum1 || area_range_[kIndex0] > kFloatNum1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', area_range must be less then or equal to 1.0: ["
                      << area_range_[kIndex0] << "], [" << area_range_[kIndex1] << "].";
  }
  if (aspect_ratio_range_.size() != kShapeSize2) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', aspect_ratio_range field must specify 2 dimensions.";
  }
  if (area_range_.size() != kShapeSize2) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', area_range field must specify 2 dimensions.";
  }

  is_null_input_ = false;
  workspace_size_list_.clear();
  workspace_size_list_.push_back(kShapeSize1 * kShapeSize1 * kShapeSize4 * max_attempts_ * sizeof(int32_t));
  workspace_size_list_.push_back(kShapeSize1 * kShapeSize1 * kShapeSize4 * max_attempts_ * sizeof(curandState));
  return KRET_OK;
}

bool SampleDistortedBoundingBoxV2GpuKernelMod::SatisfiesOverlapConstraints(const Region *crop,
                                                                           float minimum_object_covered,
                                                                           const std::vector<Region> &bounding_boxes) {
  const float kMinArea = 1.0;
  if (crop->Area() < kMinArea) {
    return false;
  }

  bool is_object_covered = false;
  for (const auto &bbox : bounding_boxes) {
    const float object_area = bbox.Area();
    if (object_area < kMinArea) {
      continue;
    }

    const float object_covered = object_area != 0 ? crop->Intersect(bbox).Area() / object_area : 0;
    if (object_covered >= minimum_object_covered) {
      is_object_covered = true;
      break;
    }
  }
  return is_object_covered;
}

template <typename T>
void SampleDistortedBoundingBoxV2GpuKernelMod::SyncDataFromDeviceToHost(
  const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace, std::vector<T> *image_size,
  std::vector<float> *bounding_boxes, std::vector<float> *min_object_covered, std::vector<int32_t> *generated_boxes) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);

  T *image_size_addr = GetDeviceAddress<T>(inputs, kIndex0);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(image_size->data(), image_size_addr,
                                                     kShapeSize3 * unit_dtype_size_, cudaMemcpyDeviceToHost, stream),
                                     "cudaMemcpy failed.");
  if (bounding_boxes_elements_ > 0) {
    float *bounding_boxes_addr = GetDeviceAddress<float>(inputs, kIndex1);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(bounding_boxes->data(), bounding_boxes_addr,
                      bounding_boxes_elements_ * abstract::TypeIdSize(kNumberTypeFloat32), cudaMemcpyDeviceToHost,
                      stream),
      "cudaMemcpy failed.");
  }
  float *min_object_covered_addr = GetDeviceAddress<float>(inputs, kIndex2);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(min_object_covered->data(), min_object_covered_addr,
                    kShapeSize1 * abstract::TypeIdSize(kNumberTypeFloat32), cudaMemcpyDeviceToHost, stream),
    "cudaMemcpy failed.");

  int32_t *workspace_ptr = GetDeviceAddress<int32_t>(workspace, kIndex0);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(generated_boxes->data(), workspace_ptr, generated_boxes->size() * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream),
    "cudaMemcpy failed.");
}

void SampleDistortedBoundingBoxV2GpuKernelMod::CheckAndGetBoxes(int32_t height, int32_t width,
                                                                float min_object_covered_val,
                                                                const std::vector<float> &bounding_boxes,
                                                                std::vector<Region> *boxes,
                                                                const Region &ms_image_rect) {
  if (!(height > 0 && width > 0)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', image height and width must be positive, got: [" << height
                      << "] and [" << width << "].";
  }

  if (min_object_covered_val < 0.0 || min_object_covered_val > 1.0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', min_object_covered must be in [0.0, 1.0], got: ["
                      << min_object_covered_val << "].";
  }

  for (size_t b = 0; b < bounding_boxes.size() / kShapeSize4; ++b) {
    for (size_t i = 0; i < kShapeSize4; ++i) {
      if (bounding_boxes[b * kShapeSize4 + i] < 0.0 || bounding_boxes[b * kShapeSize4 + i] > 1.0) {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', all bounding box coordinates must in [0.0, 1.0], got: ["
                          << bounding_boxes[b * kShapeSize4 + i] << "].";
      }
    }
    if (!(bounding_boxes[b * kShapeSize4 + kIndex1] < bounding_boxes[b * kShapeSize4 + kIndex3])) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', x_min of bounding box must be less than x_max, got: ["
                        << bounding_boxes[b * kShapeSize4 + kIndex1] << "] and ["
                        << bounding_boxes[b * kShapeSize4 + kIndex3] << "].";
    }
    if (!(bounding_boxes[b * kShapeSize4 + kIndex0] < bounding_boxes[b * kShapeSize4 + kIndex2])) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', y_min of bounding box must be less than y_max, got: ["
                        << bounding_boxes[b * kShapeSize4 + kIndex0] << "] and ["
                        << bounding_boxes[b * kShapeSize4 + kIndex2] << "].";
    }
    const int32_t x_min = static_cast<int32_t>(bounding_boxes[b * kShapeSize4 + 1] * width);
    const int32_t y_min = static_cast<int32_t>(bounding_boxes[b * kShapeSize4 + 0] * height);
    const int32_t x_max = static_cast<int32_t>(bounding_boxes[b * kShapeSize4 + 3] * width);
    const int32_t y_max = static_cast<int32_t>(bounding_boxes[b * kShapeSize4 + 2] * height);
    boxes->push_back(Region(x_min, y_min, x_max, y_max));
  }

  if (boxes->empty()) {
    if (!use_image_if_no_bounding_boxes_) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', no bounding boxes provided as input. One must enable use_image_if_no_bounding_boxes "
                           "if you wish to not provide any bounding boxes.";
    }
    boxes->push_back(ms_image_rect);
  }
}

template <typename T>
void SampleDistortedBoundingBoxV2GpuKernelMod::SyncDataFromHostToDevice(const std::vector<AddressPtr> &outputs,
                                                                        const std::vector<T> &begin,
                                                                        const std::vector<T> &size,
                                                                        const std::vector<float> &bboxes) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  T *begin_addr = GetDeviceAddress<T>(outputs, kIndex0);
  T *size_addr = GetDeviceAddress<T>(outputs, kIndex1);
  float *bboxes_addr = GetDeviceAddress<float>(outputs, kIndex2);

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(begin_addr, begin.data(), kShapeSize3 * unit_dtype_size_, cudaMemcpyHostToDevice, stream),
    "cudaMemcpy failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(size_addr, size.data(), kShapeSize3 * unit_dtype_size_, cudaMemcpyHostToDevice, stream),
    "cudaMemcpy failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(bboxes_addr, bboxes.data(), bboxes.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
    "cudaMemcpy failed.");
}

void SampleDistortedBoundingBoxV2GpuKernelMod::FindBox(int32_t height, int32_t width, float min_object_covered_val,
                                                       const Region &ms_image_rect, Region *ms_crop_rect,
                                                       const std::vector<int32_t> &generated_boxes,
                                                       const std::vector<Region> &boxes) {
  bool ms_sample_generated = false;
  for (size_t i = 0; i < LongToSize(max_attempts_); ++i) {
    const int32_t x_min = generated_boxes[i * kShapeSize4 + 0];
    const int32_t y_min = generated_boxes[i * kShapeSize4 + 1];
    const int32_t x_max = generated_boxes[i * kShapeSize4 + 2];
    const int32_t y_max = generated_boxes[i * kShapeSize4 + 3];
    if (width < x_max || height < y_max) {
      continue;
    }
    ms_crop_rect->SetPoint(x_min, y_min, x_max, y_max);
    if (SatisfiesOverlapConstraints(ms_crop_rect, min_object_covered_val, boxes)) {
      ms_sample_generated = true;
      break;
    }
  }

  if (!ms_sample_generated) {
    *ms_crop_rect = ms_image_rect;
  }

  if (width < ms_crop_rect->max_x_) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', width must be >= target_width + offset_width: [" << width
                      << "] vs [" << ms_crop_rect->max_x_ - ms_crop_rect->min_x_ << "] + [" << ms_crop_rect->min_x_
                      << "]";
  }

  if (height < ms_crop_rect->max_y_) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', height must be >= target_height + offset_height: [" << height
                      << "] vs [" << ms_crop_rect->max_y_ - ms_crop_rect->min_y_ << "] + [" << ms_crop_rect->min_y_
                      << "]";
  }
}

template <typename T>
void SampleDistortedBoundingBoxV2GpuKernelMod::SelectBox(const std::vector<AddressPtr> &inputs,
                                                         const std::vector<AddressPtr> &workspace,
                                                         const std::vector<AddressPtr> &outputs) {
  std::vector<T> image_size(kShapeSize3);
  std::vector<float> bounding_boxes(bounding_boxes_elements_);
  std::vector<float> min_object_covered(kShapeSize1);
  size_t boxes_elements_count = kShapeSize1 * kShapeSize1 * kShapeSize4 * max_attempts_;
  std::vector<int32_t> generated_boxes(boxes_elements_count);
  SyncDataFromDeviceToHost(inputs, workspace, &image_size, &bounding_boxes, &min_object_covered, &generated_boxes);

  std::vector<T> begin(kShapeSize3);
  std::vector<T> size(kShapeSize3);
  size_t bboxes_elements_count = kShapeSize1 * kShapeSize1 * kShapeSize4;
  std::vector<float> bboxes(bboxes_elements_count);

  const int32_t height = static_cast<int32_t>(image_size[kIndex0]);
  const int32_t width = static_cast<int32_t>(image_size[kIndex1]);
  float min_object_covered_val = min_object_covered[kIndex0];
  std::vector<Region> boxes;
  Region ms_image_rect(0, 0, width, height);
  CheckAndGetBoxes(height, width, min_object_covered_val, bounding_boxes, &boxes, ms_image_rect);

  Region ms_crop_rect;
  FindBox(height, width, min_object_covered_val, ms_image_rect, &ms_crop_rect, generated_boxes, boxes);

  begin[kIndex0] = static_cast<T>(ms_crop_rect.min_y_);
  size[kIndex0] = static_cast<T>(ms_crop_rect.max_y_ - ms_crop_rect.min_y_);
  begin[kIndex1] = static_cast<T>(ms_crop_rect.min_x_);
  size[kIndex1] = static_cast<T>(ms_crop_rect.max_x_ - ms_crop_rect.min_x_);

  bboxes[kIndex0] = static_cast<float>(ms_crop_rect.min_y_) / static_cast<float>(height);
  bboxes[kIndex1] = static_cast<float>(ms_crop_rect.min_x_) / static_cast<float>(width);
  bboxes[kIndex2] = static_cast<float>(ms_crop_rect.max_y_) / static_cast<float>(height);
  bboxes[kIndex3] = static_cast<float>(ms_crop_rect.max_x_) / static_cast<float>(width);

  begin[kIndex2] = static_cast<T>(0);
  size[kIndex2] = static_cast<T>(-1);

  SyncDataFromHostToDevice(outputs, begin, size, bboxes);
  return;
}

template <typename T>
bool SampleDistortedBoundingBoxV2GpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                            const std::vector<AddressPtr> &workspace,
                                                            const std::vector<AddressPtr> &outputs) {
  if (is_null_input_) {
    return true;
  }
  T *image_size_addr = GetDeviceAddress<T>(inputs, kIndex0);
  int32_t *workspace_addr = GetDeviceAddress<int32_t>(workspace, kIndex0);

  void *curandState_addr = GetDeviceAddress<void *>(workspace, kIndex1);
  curandState *devStates = reinterpret_cast<curandState *>(curandState_addr);
  SampleDistortedBoundingBoxV2(image_size_addr, seed_, seed2_, aspect_ratio_range_[kIndex0],
                               aspect_ratio_range_[kIndex1], area_range_[kIndex0], area_range_[kIndex1], max_attempts_,
                               use_image_if_no_bounding_boxes_, workspace_addr, devStates,
                               reinterpret_cast<cudaStream_t>(cuda_stream_));
  SelectBox<T>(inputs, workspace, outputs);
  return true;
}

const std::vector<std::pair<KernelAttr, KernelRunFunc>> &SampleDistortedBoundingBoxV2GpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, KernelRunFunc>> func_list = {
    {ADD_KERNEL(kNumberTypeUInt8), &SampleDistortedBoundingBoxV2GpuKernelMod::LaunchKernel<uint8_t>},
    {ADD_KERNEL(kNumberTypeInt8), &SampleDistortedBoundingBoxV2GpuKernelMod::LaunchKernel<int8_t>},
    {ADD_KERNEL(kNumberTypeInt16), &SampleDistortedBoundingBoxV2GpuKernelMod::LaunchKernel<int16_t>},
    {ADD_KERNEL(kNumberTypeInt32), &SampleDistortedBoundingBoxV2GpuKernelMod::LaunchKernel<int32_t>},
    {ADD_KERNEL(kNumberTypeInt64), &SampleDistortedBoundingBoxV2GpuKernelMod::LaunchKernel<int64_t>},
  };
  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SampleDistortedBoundingBoxV2, SampleDistortedBoundingBoxV2GpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
