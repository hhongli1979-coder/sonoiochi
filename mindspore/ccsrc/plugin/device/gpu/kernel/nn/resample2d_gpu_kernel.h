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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_RESAMPLE2D_GPU_KERNEL_H
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_RESAMPLE2D_GPU_KERNEL_H

#include <vector>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/resample2d_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class Resample2dGpuFwdKernelMod : public NativeGpuKernelMod {
   public:
    Resample2dGpuFwdKernelMod() : x1_size_(0), x2_size_(0), output_size_(0) {}
    ~Resample2dGpuFwdKernelMod() override = default;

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

        T *out_data = GetDeviceAddress<T>(outputs, 0);
        Resample2d(x1,x2,out_data, batch_x1_ , channel_x1_ , height_x1_ , width_x1_,
                    batch_x2_ ,channel_x2_ , height_x2_ , width_x2_ ,
                    batch_output_ , channel_output_ , height_output_ , width_output_ ,
                    kernel_size_ , bilinear_ , reinterpret_cast<cudaStream_t>(stream_ptr));
        return true;
    }

    bool Init(const CNodePtr &kernel_node) override {
        constexpr int INPUTS_NUM = 2;
        constexpr int OUTPUTS_NUM = 1;
        constexpr int INPUT_SHAPE_SIZE = 4;
        constexpr int OUTPUTS_SHAPE_SIZE = 4;
        // Get the number of input args
        size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
        if (input_num != INPUTS_NUM) {
          MS_LOG(ERROR) << "Input number is " << input_num << ", but Resample2d needs 2 input.";
          return false;
        }
        // Get the number of output args
        size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
        if (output_num != OUTPUTS_NUM) {
          MS_LOG(ERROR) << "Output number is " << output_num << ", but Resample2d needs 1 output.";
          return false;
        }
        // Get the input shapes
        auto x1_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
        auto x2_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
        auto output_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
        is_null_input_ = CHECK_NULL_INPUT(x1_shape) || CHECK_NULL_INPUT(x2_shape);
        if (is_null_input_) {
          MS_LOG(WARNING) << "For 'Resample2dGpuKernel', input is null.";
          InitSizeLists();
          return true;
        }
        // Get primitive args
        kernel_size_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "kernel_size"));
        bilinear_ = static_cast<bool>(GetAttr<bool>(kernel_node, "bilinear"));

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
        auto output_shape_size = output_shape.size();
        if (output_shape_size != OUTPUTS_SHAPE_SIZE) {
          MS_LOG(ERROR) << "output shape size is " << output_shape_size << ", but should be 4.";
          return false;
        }

        constexpr int BATCH_DIM = 0;
        constexpr int CHANNEL_DIM = 1;
        constexpr int HEIGHT_DIM = 2;
        constexpr int WIDTH_DIM = 3;
        // Get input x1 channels, height & width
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

        batch_output_ = output_shape[BATCH_DIM];
        channel_output_ = output_shape[CHANNEL_DIM];
        height_output_ = output_shape[HEIGHT_DIM];
        width_output_ = output_shape[WIDTH_DIM];
        output_size_ = batch_output_ * channel_output_ * height_output_ * width_output_ * sizeof(T);

        InitSizeLists();
        return true;
    }

   protected:
    void InitSizeLists() override {
        input_size_list_.push_back(x1_size_);
        input_size_list_.push_back(x2_size_);
        output_size_list_.push_back(output_size_);
    }

   private:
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

        int batch_output_;
        int channel_output_;
        int height_output_;
        int width_output_;

        std::vector<size_t> input_size_list_;
        std::vector<size_t> output_size_list_;
        std::vector<size_t> workspace_size_list_;
        
        bool is_null_input_;

        size_t x1_size_;
        size_t x2_size_;
        size_t output_size_;
};
} // namespace kernel
} // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_GPU_RESAMPLE2D_GPU_KERNEL_H