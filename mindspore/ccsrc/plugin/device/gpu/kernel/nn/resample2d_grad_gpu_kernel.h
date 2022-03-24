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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_RESAMPLE2D_GRAD_GPU_KERNEL_H
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_RESAMPLE2D_GRAD_GPU_KERNEL_H

#include <cuda_runtime_api.h>
#include <vector>
#include <algorithm>
#include <memory>
#include <string>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/resample2d_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr int INPUT_SHAPE_SIZE = 4;
constexpr int OUTPUT_SHAPE_SIZE = 4;
constexpr int BATCH_DIM = 0;
constexpr int CHANNEL_DIM = 1;
constexpr int HEIGHT_DIM = 2;
constexpr int WIDTH_DIM = 3;
template <typename T>
class Resample2dGradGpuKernelMod : public NativeGpuKernelMod {
 public:
  Resample2dGradGpuKernelMod() { ResetResource(); }
  ~Resample2dGradGpuKernelMod() override = default;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    T *x1 = GetDeviceAddress<T>(inputs, 0);
    T *x2 = GetDeviceAddress<T>(inputs, 1);
    T *dout = GetDeviceAddress<T>(inputs, 2);

    T *dx1 = GetDeviceAddress<T>(outputs, 0);
    T *dx2 = GetDeviceAddress<T>(outputs, 1);

    Resample2dGrad(x1, x2, dx1, dx2, dout, batch_x1_, channel_x1_, height_x1_, width_x1_, batch_x2_, channel_x2_,
                   height_x2_, width_x2_, batch_dout_, channel_dout_, height_dout_, width_dout_, kernel_size_,
                   bilinear_, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  void CheckSize(const size_t value, const size_t expect_value, const string arg_name) {
    if (value != expect_value) {
      MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", the dimension of " << arg_name << " should be " << expect_value
                        << ", but got " << value;
    }
  }

  bool Init(const CNodePtr &kernel_node) override {
    kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
    // Get the input shapes
    auto x1_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    auto x2_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    auto dout_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);

    auto dx1_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    auto dx2_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 1);
    is_null_input_ = CHECK_NULL_INPUT(x1_shape) || CHECK_NULL_INPUT(x2_shape) || CHECK_NULL_INPUT(dout_shape);
    if (is_null_input_) {
      MS_LOG(WARNING) << "For " << kernel_name_ << ", input is null.";
      InitSizeLists();
      return true;
    }

    (void)CheckSize(x1_shape.size(), INPUT_SHAPE_SIZE, "input1");
    (void)CheckSize(x2_shape.size(), INPUT_SHAPE_SIZE, "input2");
    (void)CheckSize(dout_shape.size(), OUTPUT_SHAPE_SIZE, "output");

    kernel_size_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "kernel_size"));
    bilinear_ = static_cast<bool>(GetAttr<bool>(kernel_node, "bilinear"));

    batch_x1_ = x1_shape[BATCH_DIM];
    channel_x1_ = x1_shape[CHANNEL_DIM];
    height_x1_ = x1_shape[HEIGHT_DIM];
    width_x1_ = x1_shape[WIDTH_DIM];
    x1_size_ = batch_x1_ * channel_x1_ * height_x1_ * width_x1_ * sizeof(T);

    batch_x2_ = x2_shape[BATCH_DIM];
    channel_x2_ = x2_shape[CHANNEL_DIM];
    height_x2_ = x2_shape[HEIGHT_DIM];
    width_x2_ = x2_shape[WIDTH_DIM];
    x2_size_ = batch_x2_ * channel_x2_ * height_x2_ * width_x2_ * sizeof(T);

    batch_dx1_ = dx1_shape[BATCH_DIM];
    channel_dx1_ = dx1_shape[CHANNEL_DIM];
    height_dx1_ = dx1_shape[HEIGHT_DIM];
    width_dx1_ = dx1_shape[WIDTH_DIM];
    dx1_size_ = batch_dx1_ * channel_dx1_ * height_dx1_ * width_dx1_ * sizeof(T);

    batch_dx2_ = dx2_shape[BATCH_DIM];
    channel_dx2_ = dx2_shape[CHANNEL_DIM];
    height_dx2_ = dx2_shape[HEIGHT_DIM];
    width_dx2_ = dx2_shape[WIDTH_DIM];
    dx2_size_ = batch_dx2_ * channel_dx2_ * height_dx2_ * width_dx2_ * sizeof(T);

    batch_dout_ = dout_shape[BATCH_DIM];
    channel_dout_ = dout_shape[CHANNEL_DIM];
    height_dout_ = dout_shape[HEIGHT_DIM];
    width_dout_ = dout_shape[WIDTH_DIM];
    dout_size_ = batch_dout_ * channel_dout_ * height_dout_ * width_dout_ * sizeof(T);

    InitSizeLists();
    return true;
  }

  void ResetResource() noexcept override {
    kernel_name_ = "Resample2dGrad";
    bilinear_ = false;
    kernel_size_ = 0;
    batch_x1_ = 0;
    channel_x1_ = 0;
    height_x1_ = 0;
    width_x1_ = 0;
    batch_x2_ = 0;
    channel_x2_ = 0;
    height_x2_ = 0;
    width_x2_ = 0;
    batch_dx1_ = 0;
    channel_dx1_ = 0;
    height_dx1_ = 0;
    width_dx1_ = 0;
    batch_dx2_ = 0;
    channel_dx2_ = 0;
    height_dx2_ = 0;
    width_dx2_ = 0;
    batch_dout_ = 0;
    channel_dout_ = 0;
    height_dout_ = 0;
    width_dout_ = 0;
    is_null_input_ = false;
    x1_size_ = 0;
    x2_size_ = 0;
    dx1_size_ = 0;
    dx2_size_ = 0;
    dout_size_ = 0;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(x1_size_);
    input_size_list_.push_back(x2_size_);
    input_size_list_.push_back(dout_size_);
    output_size_list_.push_back(dx1_size_);
    output_size_list_.push_back(dx2_size_);
  }

 private:
  std::string kernel_name_;
  bool bilinear_;
  int kernel_size_;

  int batch_x1_;
  int channel_x1_;
  int height_x1_;
  int width_x1_;

  int batch_x2_;
  int channel_x2_;
  int height_x2_;
  int width_x2_;

  int batch_dx1_;
  int channel_dx1_;
  int height_dx1_;
  int width_dx1_;

  int batch_dx2_;
  int channel_dx2_;
  int height_dx2_;
  int width_dx2_;

  int batch_dout_;
  int channel_dout_;
  int height_dout_;
  int width_dout_;

  bool is_null_input_;

  size_t x1_size_;
  size_t x2_size_;
  size_t dx1_size_;
  size_t dx2_size_;
  size_t dout_size_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};  // namespace kernel
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_KERNEL_GPU_RESAMPLE2D_GRAD_GPU_KERNEL_H
