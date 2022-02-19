/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "plugin/device/gpu/kernel/cuda_impl/correlation_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class CorrelationGpuKernelMod : public NativeGpuKernelMod {
 public:
  CorrelationGpuKernelMod() { ResetResource(); }
  ~CorrelationGpuKernelMod() override = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }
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
     
     NCHW2NHWAndpad(x1, pad_x1, batch_input, channel_input, height_input, width_input,
                    pad_size_,  reinterpret_cast<cudaStream_t>(stream_ptr));
     NCHW2NHWAndpad(x2, pad_x2, batch_input, channel_input, height_input, width_input,
                    pad_size_,  reinterpret_cast<cudaStream_t>(stream_ptr));

    int padded_h = height_input + pad_size_ + pad_size_;
    int padded_w = width_input + pad_size_ + pad_size_;
    correlation(out_data,batch_output, channel_output, height_output, width_output, channel_input, padded_h, padded_w,
                      pad_x1, pad_x2, kernel_size_, max_displacement_,
                       stride1_, stride2_,  reinterpret_cast<cudaStream_t>(stream_ptr) );
     return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    constexpr int INPUTS_NUM = 2;
    constexpr int OUTPUTS_NUM = 1;
    constexpr int OUTPUTS_SHAPE_SIZE = 4;
    // Get the number of input args
    kernel_node_ = kernel_node;
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != INPUTS_NUM) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but Correlation needs 2 input.";
      return false;
    }

    // Get the number of output args
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (output_num != OUTPUTS_NUM) {
      MS_LOG(ERROR) << "Output number is " << output_num << ", but Correlation needs 1 output.";
      return false;
    }
    // Get the input shapes
    auto x1_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    auto x2_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    is_null_input_ = CHECK_NULL_INPUT(x1_shape) || CHECK_NULL_INPUT(x2_shape);
    if (is_null_input_) {
      MS_LOG(WARNING) << "For 'CorrelationGpuKernel', input is null.";
      InitSizeLists();
      return true;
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
                (width_input + + pad_size_ + pad_size_) * channel_input * sizeof(T);

    auto output_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    auto output_shape_size = output_shape.size();
    if (output_shape_size != OUTPUTS_SHAPE_SIZE) {
      MS_LOG(ERROR) << "output shape size is " << output_shape_size << ", but should be 4.";
      return false;
    }
    batch_output = output_shape[BATCH_DIM];
    channel_output = output_shape[CHANNEL_DIM];
    height_output =  output_shape[HEIGHT_DIM];
    width_output =  output_shape[WIDTH_DIM];

    output_size_ = batch_output * channel_output * height_output * width_output * sizeof(T);
    InitSizeLists();
    return true;
  }

  void ResetResource() noexcept override {
    pad_size_ = 0;
    kernel_size_= 0;
    max_displacement_= 0;
    stride1_= 0;
    stride2_= 0;
    is_null_input_= false;
    batch_input = 0;
    channel_input= 0;
    height_input= 0;
    width_input= 0;
    batch_output= 0;
    channel_output= 0;
    height_output= 0;
    width_output= 0;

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
  int pad_size_;
  int kernel_size_;
  int max_displacement_;
  int stride1_;
  int stride2_;
  bool is_null_input_;

  int batch_input;
  int channel_input;
  int height_input;
  int width_input;

  int batch_output;
  int channel_output;
  int height_output;
  int width_output;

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
