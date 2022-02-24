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
#include "plugin/device/gpu/kernel/cuda_impl/resample2d_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class Resample2dGradGpuKernelMod : public NativeGpuKernelMod {
 public:
  Resample2dGradGpuKernelMod() : x1_size_(0), x2_size_(0), dx1_size_(0), dx2_size_(0), dout_size_(0) {}
  ~Resample2dGradGpuKernelMod() override = default;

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

    Resample2dGrad(x1, x2, dx1, dx2, dout, batch_x1 , channel_x1 , height_x1 , width_x1,
                     batch_x2 , channel_x2 , height_x2 , width_x2,
                     batch_dout , channel_dout , height_dout , width_dout,
                  kernel_size_, bilinear_, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    constexpr int INPUTS_NUM = 3;
    constexpr int INPUT_SHAPE_SIZE = 4;
    // Get the number of input args
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != INPUTS_NUM) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but Resample2dGrad needs 3 input.";
      return false;
    }
     // Get the input shapes
     auto x1_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
     auto x2_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
     auto dout_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);

     auto dx1_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
     auto dx2_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 1);
     is_null_input_ = CHECK_NULL_INPUT(x1_shape) || CHECK_NULL_INPUT(x2_shape)|| CHECK_NULL_INPUT(dout_shape);
     if (is_null_input_) {
       MS_LOG(WARNING) << "For 'Resample2dGpuGradKernel', input is null.";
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

    kernel_size_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "kernel_size"));
    bilinear_ = static_cast<bool>(GetAttr<bool>(kernel_node, "bilinear"));

    constexpr int BATCH_DIM = 0;
    constexpr int CHANNEL_DIM = 1;
    constexpr int HEIGHT_DIM = 2;
    constexpr int WIDTH_DIM = 3;
    batch_x1 = x1_shape[BATCH_DIM];
    channel_x1 = x1_shape[CHANNEL_DIM];
    height_x1 = x1_shape[HEIGHT_DIM];
    width_x1 = x1_shape[WIDTH_DIM];
    x1_size_ = batch_x1 * channel_x1 * height_x1 * width_x1 * sizeof(T);

    batch_x2 = x2_shape[BATCH_DIM];
    channel_x2 = x2_shape[CHANNEL_DIM];
    height_x2 = x2_shape[HEIGHT_DIM];
    width_x2 = x2_shape[WIDTH_DIM];
    x2_size_ = batch_x2 * channel_x2 * height_x2 * width_x2 * sizeof(T);

    batch_dx1 = dx1_shape[BATCH_DIM];
    channel_dx1 = dx1_shape[CHANNEL_DIM];
    height_dx1 = dx1_shape[HEIGHT_DIM];
    width_dx1 = dx1_shape[WIDTH_DIM];
    dx1_size_ = batch_dx1 * channel_dx1 * height_dx1 * width_dx1 * sizeof(T);

    batch_dx2 = dx2_shape[BATCH_DIM];
    channel_dx2 = dx2_shape[CHANNEL_DIM];
    height_dx2 = dx2_shape[HEIGHT_DIM];
    width_dx2 = dx2_shape[WIDTH_DIM];
    dx2_size_ = batch_dx2 * channel_dx2 * height_dx2 * width_dx2 * sizeof(T);

    batch_dout = dout_shape[BATCH_DIM];
    channel_dout = dout_shape[CHANNEL_DIM];
    height_dout = dout_shape[HEIGHT_DIM];
    width_dout = dout_shape[WIDTH_DIM];
    dout_size_ = batch_dout * channel_dout * height_dout * width_dout * sizeof(T);

    InitSizeLists();
    return true;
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
  bool bilinear_;
  int kernel_size_;

  int batch_x1;
  int channel_x1;
  int height_x1;
  int width_x1;

  int batch_x2;
  int channel_x2;
  int height_x2;
  int width_x2;

  int batch_dx1;
  int channel_dx1;
  int height_dx1;
  int width_dx1;

  int batch_dx2;
  int channel_dx2;
  int height_dx2;
  int width_dx2;

  int batch_dout;
  int channel_dout;
  int height_dout;
  int width_dout;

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
