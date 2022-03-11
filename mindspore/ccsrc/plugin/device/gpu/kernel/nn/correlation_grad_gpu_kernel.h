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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_CORRELATION_GRAD_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_CORRELATION_GRAD_GPU_KERNEL_H_

#include <cuda_runtime_api.h>
#include <string>
#include <algorithm>
#include <memory>
#include <vector>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/correlation_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr int INPUT_SHAPE_SIZE = 4;
constexpr int OUTPUT_SHAPE_SIZE = 4;
constexpr int BATCH_DIM = 0;
constexpr int CHANNEL_DIM = 1;
constexpr int HEIGHT_DIM = 2;
constexpr int WIDTH_DIM = 3;

template <typename T>
class CorrelationGradGpuKernelMod : public NativeGpuKernelMod {
 public:
  CorrelationGradGpuKernelMod() { ResetResource(); }
  ~CorrelationGradGpuKernelMod() override = default;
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
    T *padded_x1 = GetDeviceAddress<T>(workspace, 0);
    T *padded_x2 = GetDeviceAddress<T>(workspace, 1);

    NCHW2NHWAndpad(x1, padded_x1, batch_input_, channel_input_, height_input_, width_input_, pad_size_,
                   reinterpret_cast<cudaStream_t>(stream_ptr));
    NCHW2NHWAndpad(x2, padded_x2, batch_input_, channel_input_, height_input_, width_input_, pad_size_,
                   reinterpret_cast<cudaStream_t>(stream_ptr));

    correlationGradInput1(dout, batch_dout_, channel_dout_, height_dout_, width_dout_, dx1, padded_x2, channel_input_,
                          padded_height_, padded_width_, pad_size_, kernel_size_, max_displacement_, stride1_, stride2_,
                          reinterpret_cast<cudaStream_t>(stream_ptr));
    correlationGradInput2(dout, batch_dout_, channel_dout_, height_dout_, width_dout_, dx2, padded_x1, channel_input_,
                          padded_height_, padded_width_, pad_size_, kernel_size_, max_displacement_, stride1_, stride2_,
                          reinterpret_cast<cudaStream_t>(stream_ptr));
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

    // Get primitive args
    kernel_size_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "kernel_size"));
    pad_size_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "pad_size"));
    max_displacement_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "max_displacement"));
    stride1_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "stride1"));
    stride2_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "stride2"));

    batch_input_ = SizeToInt(x1_shape[BATCH_DIM]);
    channel_input_ = SizeToInt(x1_shape[CHANNEL_DIM]);
    height_input_ = SizeToInt(x1_shape[HEIGHT_DIM]);
    width_input_ = SizeToInt(x1_shape[WIDTH_DIM]);

    x1_size_ = batch_input_ * channel_input_ * height_input_ * width_input_ * sizeof(T);

    x2_size_ = batch_input_ * channel_input_ * height_input_ * width_input_ * sizeof(T);
    padded_height_ = height_input_ + pad_size_ + pad_size_;
    padded_width_ = width_input_ + pad_size_ + pad_size_;
    padded_size_ = batch_input_ * padded_height_ * padded_width_ * channel_input_ * sizeof(T);

    batch_dx1_ = batch_input_;
    channel_dx1_ = channel_input_;
    height_dx1_ = height_input_;
    width_dx1_ = width_input_;
    dx1_size_ = batch_dx1_ * channel_dx1_ * height_dx1_ * width_dx1_ * sizeof(T);

    batch_dx2_ = batch_input_;
    channel_dx2_ = channel_input_;
    height_dx2_ = height_input_;
    width_dx2_ = width_input_;
    dx2_size_ = batch_dx2_ * channel_dx2_ * height_dx2_ * width_dx2_ * sizeof(T);

    batch_dout_ = SizeToInt(dout_shape[BATCH_DIM]);
    channel_dout_ = SizeToInt(dout_shape[CHANNEL_DIM]);
    height_dout_ = SizeToInt(dout_shape[HEIGHT_DIM]);
    width_dout_ = SizeToInt(dout_shape[WIDTH_DIM]);
    dout_size_ = batch_dout_ * channel_dout_ * height_dout_ * width_dout_ * sizeof(T);

    InitSizeLists();
    return true;
  }
  void ResetResource() noexcept override {
    pad_size_ = 0;
    kernel_size_ = 0;
    max_displacement_ = 0;
    stride1_ = 0;
    stride2_ = 0;
    batch_input_ = 0;
    channel_input_ = 0;
    height_input_ = 0;
    width_input_ = 0;
    padded_height_ = 0;
    padded_width_ = 0;
    batch_dout_ = 0;
    channel_dout_ = 0;
    height_dout_ = 0;
    width_dout_ = 0;
    batch_dx1_ = 0;
    channel_dx1_ = 0;
    height_dx1_ = 0;
    width_dx1_ = 0;
    kernel_name_ = "CorrelationGrad";
    batch_dx2_ = 0;
    channel_dx2_ = 0;
    height_dx2_ = 0;
    width_dx2_ = 0;
    x1_size_ = 0;
    x2_size_ = 0;
    dout_size_ = 0;
    padded_size_ = 0;

    dx1_size_ = 0;
    dx2_size_ = 0;
    is_null_input_ = false;

    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(x1_size_);
    input_size_list_.push_back(x2_size_);
    input_size_list_.push_back(dout_size_);
    workspace_size_list_.push_back(padded_size_);
    workspace_size_list_.push_back(padded_size_);
    output_size_list_.push_back(dx1_size_);
    output_size_list_.push_back(dx2_size_);
  }

 private:
  std::string kernel_name_;
  int pad_size_;
  int kernel_size_;
  int max_displacement_;
  int stride1_;
  int stride2_;

  int batch_input_;
  int channel_input_;
  int height_input_;
  int width_input_;

  int padded_height_;
  int padded_width_;

  int batch_dout_;
  int channel_dout_;
  int height_dout_;
  int width_dout_;

  int batch_dx1_;
  int channel_dx1_;
  int height_dx1_;
  int width_dx1_;

  int batch_dx2_;
  int channel_dx2_;
  int height_dx2_;
  int width_dx2_;

  size_t x1_size_;
  size_t x2_size_;
  size_t dout_size_;
  size_t padded_size_;

  size_t dx1_size_;
  size_t dx2_size_;

  bool is_null_input_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_CORRELATION_GRAD_GPU_KERNEL_H_
