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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_CORRELATION_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_CORRELATION_GPU_KERNEL_H_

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
constexpr int OUTPUTS_SHAPE_SIZE = 4;
constexpr int BATCH_DIM = 0;
constexpr int CHANNEL_DIM = 1;
constexpr int HEIGHT_DIM = 2;
constexpr int WIDTH_DIM = 3;

template <typename T>
class CorrelationGpuKernelMod : public NativeGpuKernelMod {
 public:
  CorrelationGpuKernelMod() { ResetResource(); }
  ~CorrelationGpuKernelMod() override = default;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return false;
    }
    T *x1 = GetDeviceAddress<T>(inputs, 0);
    T *x2 = GetDeviceAddress<T>(inputs, 1);
    T *out_data = GetDeviceAddress<T>(outputs, 0);
    T *pad_x1 = GetDeviceAddress<T>(workspace, 0);
    T *pad_x2 = GetDeviceAddress<T>(workspace, 1);
    NCHW2NHWAndpad(x1, pad_x1, batch_input_, channel_input_, height_input_, width_input_, pad_size_,
                   reinterpret_cast<cudaStream_t>(stream_ptr));
    NCHW2NHWAndpad(x2, pad_x2, batch_input_, channel_input_, height_input_, width_input_, pad_size_,
                   reinterpret_cast<cudaStream_t>(stream_ptr));

    correlation(out_data, batch_output_, channel_output_, height_output_, width_output_, channel_input_, padded_height_,
                padded_width_, pad_x1, pad_x2, kernel_size_, max_displacement_, stride1_, stride2_,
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
    is_null_input_ = CHECK_NULL_INPUT(x1_shape) || CHECK_NULL_INPUT(x2_shape);
    if (is_null_input_) {
      MS_LOG(WARNING) << "For " << kernel_name_ << ", input is null.";
      InitSizeLists();
      return true;
    }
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
    auto output_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    (void)CheckSize(output_shape.size(), OUTPUTS_SHAPE_SIZE, "output");
    batch_output_ = output_shape[BATCH_DIM];
    channel_output_ = output_shape[CHANNEL_DIM];
    height_output_ = output_shape[HEIGHT_DIM];
    width_output_ = output_shape[WIDTH_DIM];

    output_size_ = batch_output_ * channel_output_ * height_output_ * width_output_ * sizeof(T);
    InitSizeLists();
    return true;
  }

  void ResetResource() noexcept override {
    pad_size_ = 0;
    kernel_size_ = 0;
    max_displacement_ = 0;
    stride1_ = 0;
    stride2_ = 0;
    is_null_input_ = false;
    batch_input_ = 0;
    channel_input_ = 0;
    height_input_ = 0;
    width_input_ = 0;
    padded_height_ = 0;
    padded_width_ = 0;
    batch_output_ = 0;
    channel_output_ = 0;
    height_output_ = 0;
    width_output_ = 0;
    kernel_name_ = "Correlation";
    x1_size_ = 0;
    x2_size_ = 0;
    output_size_ = 0;
    padded_size_ = 0;

    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(x1_size_);
    input_size_list_.push_back(x2_size_);
    output_size_list_.push_back(output_size_);
    workspace_size_list_.push_back(padded_size_);
    workspace_size_list_.push_back(padded_size_);
  }

 private:
  std::string kernel_name_;
  int pad_size_;
  int kernel_size_;
  int max_displacement_;
  int stride1_;
  int stride2_;
  bool is_null_input_;

  int batch_input_;
  int channel_input_;
  int height_input_;
  int width_input_;

  int padded_height_;
  int padded_width_;

  int batch_output_;
  int channel_output_;
  int height_output_;
  int width_output_;

  size_t x1_size_;
  size_t x2_size_;
  size_t output_size_;
  size_t padded_size_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_CORRELATION_GPU_KERNEL_H_
