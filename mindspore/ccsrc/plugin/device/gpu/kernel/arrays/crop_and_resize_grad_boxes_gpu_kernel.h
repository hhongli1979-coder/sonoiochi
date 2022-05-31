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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_CROP_AND_RESIZE_GRAD_BOXES_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_CROP_AND_RESIZE_GRAD_BOXES_GPU_KERNEL_H_

#include <vector>
#include <string>
#include <map>
#include <utility>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/crop_and_resize_grad_boxes_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr size_t kInputNums = 4;
constexpr size_t kOutNum = 1;
constexpr size_t kGrads = 0;
constexpr size_t kGradsShapeLen = 4;
constexpr size_t kNumBoxes = 0;
constexpr size_t kHeight = 1;
constexpr size_t kWidth = 2;
constexpr size_t kDepth = 3;
constexpr size_t kBatch = 0;
constexpr size_t kImages = 1;
constexpr size_t kImageShapeLen = 4;
constexpr size_t kBoxes = 2;
constexpr size_t kCoordY1 = 0;
constexpr size_t kCoordX1 = 1;
constexpr size_t kCoordY2 = 2;
constexpr size_t kCoordX2 = 3;
constexpr size_t kBoxesShapeLen = 2;
constexpr size_t kCoordinateLen = 4;
constexpr size_t kBoxIndex = 3;
constexpr size_t kBoxIndexShapeLen = 1;
constexpr size_t kOutputIndex = 0;
constexpr size_t kOutputShapeLen = 2;

class CropAndResizeGradBoxesGpuKernelMod : public NativeGpuKernelMod {
 public:
  CropAndResizeGradBoxesGpuKernelMod() = default;
  ~CropAndResizeGradBoxesGpuKernelMod() override = default;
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

  std::vector<KernelAttr> GetOpSupport() override;

 private:
  void ResetResource() noexcept;

  template <typename T, typename G>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);
  using CropAndResizeGradBoxesFunc =
    std::function<bool(CropAndResizeGradBoxesGpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;

 private:
  bool is_null_input_{false};
  std::vector<int64_t> grads_shape_;
  std::vector<int64_t> image_shape_;
  std::vector<int64_t> boxes_shape_;
  std::vector<int64_t> box_in_shape_;
  std::vector<int64_t> output_shape_;
  int64_t image_batch_;
  int64_t image_height_;
  int64_t image_width_;
  int64_t depth_;
  int64_t num_boxes_;
  int64_t crop_height_;
  int64_t crop_width_;
  int64_t crop_depth_;
  size_t grads_elements_;
  size_t image_elements_;
  size_t boxes_elements_;
  size_t box_in_elements_;
  size_t output_elements_;
  size_t grads_unit_size_;
  size_t image_unit_size_;
  size_t boxes_unit_size_;
  size_t box_in_unit_size_;
  size_t output_unit_size_;
  void *cuda_stream_{nullptr};
  cudnnHandle_t cudnn_handle_{};
  CropAndResizeGradBoxesFunc kernel_func_{};
  static std::vector<std::pair<KernelAttr, CropAndResizeGradBoxesFunc>> func_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_CROP_AND_RESIZE_GRAD_BOXES_GPU_KERNEL_H_
