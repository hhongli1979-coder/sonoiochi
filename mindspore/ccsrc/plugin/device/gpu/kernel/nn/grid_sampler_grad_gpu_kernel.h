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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_GRIDSAMPLER_GRAD_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_GRIDSAMPLER_GRAD_GPU_KERNEL_H_

#include <vector>
#include <string>
#include <functional>
#include <algorithm>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/grid_sampler_grad_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class GridSampler2DGradKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  GridSampler2DGradKernelMod() { ResetResource(); }
  ~GridSampler2DGradKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    T *grad_addr = GetDeviceAddress<T>(inputs, 0);
    T *x_addr = GetDeviceAddress<T>(inputs, 1);
    T *grid_addr = GetDeviceAddress<T>(inputs, 2);
    T *dx_addr = GetDeviceAddress<T>(outputs, 0);
    T *dgrid_addr = GetDeviceAddress<T>(outputs, 1);

    GridSampler2DGrad(size_, grad_addr, x_addr, grid_addr, dx_addr, dgrid_addr, grad_shape_, x_shape_, grid_shape_,
                      dx_shape_, dgrid_shape_, grad_stride_, x_stride_, grid_stride_, dx_stride_, dgrid_stride_,
                      interpolation_mode_, padding_mode_, align_corners_, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    auto kernel_name = common::AnfAlgo::GetCNodeName(kernel_node);
    kernel_node_ = kernel_node;

    size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 3) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 3, but got " << input_num;
    }
    size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
    if (output_num != 2) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be 2, but got " << output_num;
    }

    grad_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    x_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    grid_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
    dx_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    dgrid_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 1);
    is_null_input_ =
      CHECK_SHAPE_NULL(grad_shape_, kernel_name, "grad") || CHECK_SHAPE_NULL(x_shape_, kernel_name, "x") ||
      CHECK_SHAPE_NULL(grid_shape_, kernel_name, "grid") || CHECK_SHAPE_NULL(dx_shape_, kernel_name, "dx") ||
      CHECK_SHAPE_NULL(dgrid_shape_, kernel_name, "dgrid");

    if (is_null_input_) {
      InitSizeLists();
      return true;
    }

    size_t stride_tmp = 1;
    auto stride_compute = [&](std::vector<size_t> &stride, std::vector<size_t> shape) {
      for (int i = 3; i > -static_cast<int>(1); i--) {
        stride.insert(stride.begin(), stride_tmp);
        stride_tmp *= shape[i];
      }
      stride_tmp = 1;
    };
    stride_compute(grad_stride_, grad_shape_);
    stride_compute(x_stride_, x_shape_);
    stride_compute(grid_stride_, grid_shape_);
    stride_compute(dx_stride_, dx_shape_);
    stride_compute(dgrid_stride_, dgrid_shape_);
    size_ = x_shape_[0] * grid_shape_[1] * grid_shape_[2] * grid_shape_[3];
    SetInterpolationMode(common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "interpolation_mode"));
    SetPaddingMode(common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "padding_mode"));
    align_corners_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "align_corners");
    InitSizeLists();
    return true;
  }

  void SetInterpolationMode(const std::string &interpolation_mode) {
    if (interpolation_mode == "bilinear") {
      interpolation_mode_ = 0;
    } else if (interpolation_mode == "nearest") {
      interpolation_mode_ = 1;
    } else if (interpolation_mode == "bicubic") {
      interpolation_mode_ = 2;
    }
  }

  void SetPaddingMode(const std::string &padding_mode) {
    if (padding_mode == "zeros") {
      padding_mode_ = 0;
    } else if (padding_mode == "border") {
      padding_mode_ = 1;
    } else if (padding_mode == "reflection") {
      padding_mode_ = 2;
    }
  }

  void ResetResource() noexcept override {
    grad_shape_.clear();
    x_shape_.clear();
    grid_shape_.clear();
    dx_shape_.clear();
    dgrid_shape_.clear();
    grad_stride_.clear();
    x_stride_.clear();
    grid_stride_.clear();
    dx_stride_.clear();
    dgrid_stride_.clear();
    interpolation_mode_ = 0;
    padding_mode_ = 0;
    align_corners_ = false;
    is_null_input_ = false;
    size_ = 0;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(std::accumulate(grad_shape_.begin(), grad_shape_.end(), 1, std::multiplies<size_t>()) *
                               sizeof(T));
    input_size_list_.push_back(std::accumulate(x_shape_.begin(), x_shape_.end(), 1, std::multiplies<size_t>()) *
                               sizeof(T));
    input_size_list_.push_back(std::accumulate(grid_shape_.begin(), grid_shape_.end(), 1, std::multiplies<size_t>()) *
                               sizeof(T));
    output_size_list_.push_back(std::accumulate(dx_shape_.begin(), dx_shape_.end(), 1, std::multiplies<size_t>()) *
                                sizeof(T));
    output_size_list_.push_back(
      std::accumulate(dgrid_shape_.begin(), dgrid_shape_.end(), 1, std::multiplies<size_t>()) * sizeof(T));
  }

 private:
  std::vector<size_t> grad_shape_;
  std::vector<size_t> x_shape_;
  std::vector<size_t> grid_shape_;
  std::vector<size_t> dx_shape_;
  std::vector<size_t> dgrid_shape_;
  std::vector<size_t> grad_stride_;
  std::vector<size_t> x_stride_;
  std::vector<size_t> grid_stride_;
  std::vector<size_t> dx_stride_;
  std::vector<size_t> dgrid_stride_;
  int8_t interpolation_mode_;
  int8_t padding_mode_;
  bool align_corners_;
  bool is_null_input_;
  size_t size_;
};

template <typename T>
class GridSampler3DGradKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  GridSampler3DGradKernelMod() { ResetResource(); }
  ~GridSampler3DGradKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    T *grad_addr = GetDeviceAddress<T>(inputs, 0);
    T *x_addr = GetDeviceAddress<T>(inputs, 1);
    T *grid_addr = GetDeviceAddress<T>(inputs, 2);
    T *dx_addr = GetDeviceAddress<T>(outputs, 0);
    T *dgrid_addr = GetDeviceAddress<T>(outputs, 1);
    GridSampler3DGrad(size_, grad_addr, x_addr, grid_addr, dx_addr, dgrid_addr, grad_shape_, x_shape_, grid_shape_,
                      dx_shape_, dgrid_shape_, grad_stride_, x_stride_, grid_stride_, dx_stride_, dgrid_stride_,
                      interpolation_mode_, padding_mode_, align_corners_, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    auto kernel_name = common::AnfAlgo::GetCNodeName(kernel_node);
    kernel_node_ = kernel_node;

    size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 3) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 3, but got " << input_num;
    }
    size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
    if (output_num != 2) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be 2, but got " << output_num;
    }

    grad_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    x_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    grid_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
    dx_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    dgrid_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 1);

    is_null_input_ =
      CHECK_SHAPE_NULL(grad_shape_, kernel_name, "grad") || CHECK_SHAPE_NULL(x_shape_, kernel_name, "x") ||
      CHECK_SHAPE_NULL(grid_shape_, kernel_name, "grid") || CHECK_SHAPE_NULL(dx_shape_, kernel_name, "dx") ||
      CHECK_SHAPE_NULL(dgrid_shape_, kernel_name, "dgrid");

    if (is_null_input_) {
      InitSizeLists();
      return true;
    }

    size_t stride_tmp = 1;
    auto stride_compute = [&](std::vector<size_t> &stride, std::vector<size_t> shape) {
      for (int i = 4; i > -static_cast<int>(1); i--) {
        stride.insert(stride.begin(), stride_tmp);
        stride_tmp *= shape[i];
      }
      stride_tmp = 1;
    };
    stride_compute(grad_stride_, grad_shape_);
    stride_compute(x_stride_, x_shape_);
    stride_compute(grid_stride_, grid_shape_);
    stride_compute(dx_stride_, dx_shape_);
    stride_compute(dgrid_stride_, dgrid_shape_);
    size_ = x_shape_[0] * grid_shape_[1] * grid_shape_[2] * grid_shape_[3];
    SetInterpolationMode(common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "interpolation_mode"));
    SetPaddingMode(common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "padding_mode"));
    align_corners_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "align_corners");
    InitSizeLists();
    return true;
  }

  void SetInterpolationMode(const std::string &interpolation_mode) {
    if (interpolation_mode == "bilinear") {
      interpolation_mode_ = 0;
    } else if (interpolation_mode == "nearest") {
      interpolation_mode_ = 1;
    } else if (interpolation_mode == "bicubic") {
      interpolation_mode_ = 2;
    }
  }

  void SetPaddingMode(const std::string &padding_mode) {
    if (padding_mode == "zeros") {
      padding_mode_ = 0;
    } else if (padding_mode == "border") {
      padding_mode_ = 1;
    } else if (padding_mode == "reflection") {
      padding_mode_ = 2;
    }
  }

  void ResetResource() noexcept override {
    grad_shape_.clear();
    x_shape_.clear();
    grid_shape_.clear();
    dx_shape_.clear();
    dgrid_shape_.clear();
    grad_stride_.clear();
    x_stride_.clear();
    grid_stride_.clear();
    dx_stride_.clear();
    dgrid_stride_.clear();
    interpolation_mode_ = 0;
    padding_mode_ = 0;
    align_corners_ = false;
    is_null_input_ = false;
    size_ = 0;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(std::accumulate(grad_shape_.begin(), grad_shape_.end(), 1, std::multiplies<size_t>()) *
                               sizeof(T));
    input_size_list_.push_back(std::accumulate(x_shape_.begin(), x_shape_.end(), 1, std::multiplies<size_t>()) *
                               sizeof(T));
    input_size_list_.push_back(std::accumulate(grid_shape_.begin(), grid_shape_.end(), 1, std::multiplies<size_t>()) *
                               sizeof(T));
    output_size_list_.push_back(std::accumulate(dx_shape_.begin(), dx_shape_.end(), 1, std::multiplies<size_t>()) *
                                sizeof(T));
    output_size_list_.push_back(
      std::accumulate(dgrid_shape_.begin(), dgrid_shape_.end(), 1, std::multiplies<size_t>()) * sizeof(T));
  }

 private:
  std::vector<size_t> grad_shape_;
  std::vector<size_t> x_shape_;
  std::vector<size_t> grid_shape_;
  std::vector<size_t> dx_shape_;
  std::vector<size_t> dgrid_shape_;
  std::vector<size_t> grad_stride_;
  std::vector<size_t> x_stride_;
  std::vector<size_t> grid_stride_;
  std::vector<size_t> dx_stride_;
  std::vector<size_t> dgrid_stride_;
  int8_t interpolation_mode_;
  int8_t padding_mode_;
  bool align_corners_;
  bool is_null_input_;
  size_t size_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_GRIDSAMPLER_GRAD_GPU_KERNEL_H_
