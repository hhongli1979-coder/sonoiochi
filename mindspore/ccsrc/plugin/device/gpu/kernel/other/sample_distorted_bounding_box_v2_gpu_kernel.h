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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SAMPLE_DISTORTED_BOUNDING_BOX_V2_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SAMPLE_DISTORTED_BOUNDING_BOX_V2_H_

#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>
#include "kernel/common_utils.h"
#include "mindapi/base/type_id.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class Region {
 public:
  Region() { SetPoint(0, 0, 0, 0); }
  Region(int xmin, int ymin, int xmax, int ymax) { SetPoint(xmin, ymin, xmax, ymax); }

  void SetPoint(int xmin, int ymin, int xmax, int ymax) {
    min_x_ = xmin;
    min_y_ = ymin;
    max_x_ = xmax;
    max_y_ = ymax;
  }

  float Area() const { return static_cast<float>((max_x_ - min_x_) * (max_y_ - min_y_)); }

  Region Intersect(const Region &r) const {
    const int pmin_x = std::max(min_x_, r.min_x_);
    const int pmin_y = std::max(min_y_, r.min_y_);
    const int pmax_x = std::min(max_x_, r.max_x_);
    const int pmax_y = std::min(max_y_, r.max_y_);
    if (pmin_x > pmax_x || pmin_y > pmax_y) {
      return Region();
    } else {
      return Region(pmin_x, pmin_y, pmax_x, pmax_y);
    }
  }
  int min_x_;
  int min_y_;
  int max_x_;
  int max_y_;
};

class SampleDistortedBoundingBoxV2GpuKernelMod : public NativeGpuKernelMod,
                                                 public MatchKernelHelper<SampleDistortedBoundingBoxV2GpuKernelMod> {
 public:
  SampleDistortedBoundingBoxV2GpuKernelMod() = default;
  ~SampleDistortedBoundingBoxV2GpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *cuda_stream) override {
    if (is_null_input_) {
      return true;
    }
    cuda_stream_ = cuda_stream;
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  const std::vector<std::pair<KernelAttr, KernelRunFunc>> &GetFuncList() const override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }

 private:
  bool SatisfiesOverlapConstraints(const Region *crop, float minimum_object_covered,
                                   const std::vector<Region> &bounding_boxes);

  template <typename T>
  void SyncDataFromDeviceToHost(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                std::vector<T> *image_size, std::vector<float> *bounding_boxes,
                                std::vector<float> *min_object_covered, std::vector<int32_t> *generated_boxes);

  void CheckAndGetBoxes(int32_t height, int32_t width, float min_object_covered_val,
                        const std::vector<float> &bounding_boxes, std::vector<Region> *boxes,
                        const Region &ms_image_rect);

  void FindBox(int32_t height, int32_t width, float min_object_covered_val, const Region &ms_image_rect,
               Region *ms_crop_rect, const std::vector<int32_t> &generated_boxes, const std::vector<Region> &boxes);

  template <typename T>
  void SyncDataFromHostToDevice(const std::vector<AddressPtr> &outputs, const std::vector<T> &begin,
                                const std::vector<T> &size, const std::vector<float> &bboxes);

  template <typename T>
  void SelectBox(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                 const std::vector<kernel::AddressPtr> &outputs);

  template <typename T>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs);

  TypeId dtype_{kTypeUnknown};
  int64_t unit_dtype_size_{0};
  int64_t bounding_boxes_elements_{0};
  bool is_null_input_{false};
  void *cuda_stream_{nullptr};

  int64_t seed_{0};
  int64_t seed2_{0};
  std::vector<float> aspect_ratio_range_;
  std::vector<float> area_range_;
  int64_t max_attempts_{100};
  bool use_image_if_no_bounding_boxes_{false};
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SAMPLE_DISTORTED_BOUNDING_BOX_V2_H_
