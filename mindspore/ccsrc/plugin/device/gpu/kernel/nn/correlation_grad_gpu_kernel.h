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
template <typename T>
class CorrelationGradGpuKernelMod : public NativeGpuKernelMod{
 public:
  CorrelationGradGpuKernelMod() { ResetResource(); }
  ~CorrelationGradGpuKernelMod() override =  default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }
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
    T *padded_x1 =  GetDeviceAddress<T>(workspace, 0);
    T *padded_x2 =  GetDeviceAddress<T>(workspace, 1);

    NCHW2NHWAndpad(x1, padded_x1, batch_input, channel_input, height_input, width_input,
                    pad_size_,  reinterpret_cast<cudaStream_t>(stream_ptr));
    NCHW2NHWAndpad(x2, padded_x2, batch_input, channel_input, height_input, width_input,
                    pad_size_,  reinterpret_cast<cudaStream_t>(stream_ptr));

    int padded_h = height_input + pad_size_ + pad_size_;
    int padded_w = width_input + pad_size_ + pad_size_;
    /**
    correlationGrad(dout, batch_dout, channel_dout, height_dout, width_dout,
              padded_x1, padded_x2, channel_input, padded_h, padded_w, dx1, dx2,
              pad_size_, kernel_size_, max_displacement_, stride1_, stride2_,
               reinterpret_cast<cudaStream_t>(stream_ptr));
    **/
    correlationGradInput1(dout, batch_dout, channel_dout, height_dout, width_dout,
              dx1, padded_x2, channel_input, padded_h, padded_w,
              pad_size_, kernel_size_, max_displacement_, stride1_, stride2_,
               reinterpret_cast<cudaStream_t>(stream_ptr));
    correlationGradInput2(dout, batch_dout, channel_dout, height_dout, width_dout,
              dx2, padded_x1, channel_input, padded_h, padded_w,
              pad_size_, kernel_size_, max_displacement_, stride1_, stride2_,
               reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    constexpr int INPUT_SHAPE_SIZE = 4;

     // Get the input shapes
     auto x1_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
     auto x2_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
     auto dout_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);

     auto dx1_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
     auto dx2_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 1);
     is_null_input_ = CHECK_NULL_INPUT(x1_shape) || CHECK_NULL_INPUT(x2_shape)|| CHECK_NULL_INPUT(dout_shape);
     if (is_null_input_) {
       MS_LOG(WARNING) << "For 'CorrelationGpuGradKernel', input is null.";
       InitSizeLists();
       return true;
     }

    auto x1_shape_size = x1_shape.size();
    if (x1_shape_size != INPUT_SHAPE_SIZE) {
      MS_LOG(ERROR) << "x1 shape size is " << x1_shape_size << ", but should be 4.";
      return false;
    }
    auto x2_shape_size = x2_shape.size();
    if (x2_shape_size != INPUT_SHAPE_SIZE) {
      MS_LOG(ERROR) << "x2 shape size is " << x2_shape_size << ", but should be 4.";
      return false;
    }

    auto dout_shape_size = dout_shape.size();
    if (dout_shape_size != INPUT_SHAPE_SIZE) {
      MS_LOG(ERROR) << "dout shape size is " << dout_shape_size << ", but should be 4.";
      return false;
    }
     // Get primitive args
    kernel_size_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "kernel_size"));
    pad_size_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "pad_size"));
    max_displacement_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "max_displacement"));
    stride1_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "stride1"));
    stride2_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "stride2"));

    constexpr int BATCH_DIM = 0;
    constexpr int CHANNEL_DIM = 1;
    constexpr int HEIGHT_DIM = 2;
    constexpr int WIDTH_DIM = 3;

    batch_input = SizeToInt(x1_shape[BATCH_DIM]);
    channel_input = SizeToInt(x1_shape[CHANNEL_DIM]);
    height_input = SizeToInt(x1_shape[HEIGHT_DIM]);
    width_input = SizeToInt(x1_shape[WIDTH_DIM]);

    x1_size_ = batch_input * channel_input * height_input * width_input * sizeof(T);

    x2_size_ = batch_input * channel_input * height_input * width_input * sizeof(T);

    padded_size_ = batch_input * (height_input + pad_size_ + pad_size_) *
            (width_input + pad_size_ + pad_size_) * channel_input * sizeof(T);

    batch_dx1 = batch_input;
    channel_dx1 = channel_input;
    height_dx1 = height_input;
    width_dx1 = width_input;
    dx1_size_ = batch_dx1 * channel_dx1 * height_dx1 * width_dx1 * sizeof(T);

    batch_dx2 = batch_input;
    channel_dx2 = channel_input;
    height_dx2 = height_input;
    width_dx2 =  width_input;
    dx2_size_ = batch_dx2 * channel_dx2 * height_dx2 * width_dx2 * sizeof(T);

    batch_dout = SizeToInt(dout_shape[BATCH_DIM]);
    channel_dout = SizeToInt(dout_shape[CHANNEL_DIM]);
    height_dout = SizeToInt(dout_shape[HEIGHT_DIM]);
    width_dout = SizeToInt(dout_shape[WIDTH_DIM]);
    dout_size_ = batch_dout * channel_dout * height_dout * width_dout * sizeof(T);

    InitSizeLists();
    return true;
  }
  void ResetResource() noexcept override {
    pad_size_ = 0;
    kernel_size_ = 0;
    max_displacement_ = 0;
    stride1_ = 0;
    stride2_ = 0;
    batch_input = 0;
    channel_input = 0;
    height_input = 0;
    width_input = 0;
    batch_dout = 0;
    channel_dout = 0;
    height_dout = 0;
    width_dout = 0;
    batch_dx1 = 0;
    channel_dx1 = 0;
    height_dx1 = 0;
    width_dx1 = 0;

    batch_dx2 = 0;
    channel_dx2 = 0;
    height_dx2 = 0;
    width_dx2 = 0;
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
  int pad_size_;
  int kernel_size_;
  int max_displacement_;
  int stride1_;
  int stride2_;

  int batch_input;
  int channel_input;
  int height_input;
  int width_input;

  int batch_dout;
  int channel_dout;
  int height_dout;
  int width_dout;

  int batch_dx1;
  int channel_dx1;
  int height_dx1;
  int width_dx1;

  int batch_dx2;
  int channel_dx2;
  int height_dx2;
  int width_dx2;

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
