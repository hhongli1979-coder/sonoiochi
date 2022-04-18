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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_FUSED_MASKED_SOFTMAX_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_FUSED_MASKED_SOFTMAX_H_

#include <stdint.h>
#include <vector>
#include <string>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/fused_masked_softmax_impl.cuh"
#include "plugin/device/gpu/kernel/kernel_constants.h"

namespace mindspore {
namespace kernel {
constexpr size_t INPUT_NUM = 2;
constexpr size_t H_IDX = 2;
constexpr size_t W_IDX = 3;
template <typename T, typename S>
class FusedMaskedSoftmaxGpuKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  FusedMaskedSoftmaxGpuKernelMod()
      : cudnn_handle_(nullptr),
        is_null_input_(false),
        kernel_name_("FusedMaskedSoftmaxGpu"),
        score_size_(0),
        mask_size_(0),
        output_size_(0),
        batch_size_(0),
        pad_batch_size_(0),
        channel_size_(0),
        height_(0),
        width_(0) {}
  ~FusedMaskedSoftmaxGpuKernelMod() override {}

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    T *output_addr = GetDeviceAddress<T>(outputs, 0);
    T *score_addr = GetDeviceAddress<T>(inputs, 0);
    S *mask_addr = GetDeviceAddress<S>(inputs, 1);
    masked_softmax_forward<T, S>(output_addr, score_addr, mask_addr, height_, width_, batch_size_, channel_size_,
                                 pad_batch_size_, reinterpret_cast<cudaStream_t>(stream_ptr));

    return true;
  }
  bool Init(const CNodePtr &kernel_node) override {
    kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
    size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != INPUT_NUM) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 2, but got " << input_num;
    }
    size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
    if (output_num != 1) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be 1, but got " << output_num;
    }

    InferInputOutputSize(kernel_node);
    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(score_size_);
    input_size_list_.push_back(mask_size_);
    output_size_list_.push_back(output_size_);
  }

 private:
  void InferInputOutputSize(const CNodePtr &kernel_node) {
    auto score_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    auto mask_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    is_null_input_ =
      CHECK_SHAPE_NULL(score_shape, kernel_name_, "score") || CHECK_SHAPE_NULL(mask_shape, kernel_name_, "mask");
    if (is_null_input_) {
      InitSizeLists();
      return;
    }

    batch_size_ = score_shape[0];
    channel_size_ = score_shape[1];
    height_ = score_shape[H_IDX];
    width_ = score_shape[W_IDX];

    score_size_ = sizeof(T) * batch_size_ * channel_size_ * height_ * width_;

    pad_batch_size_ = mask_shape[0];
    mask_size_ = sizeof(S) * pad_batch_size_ * channel_size_ * height_ * width_;

    output_size_ = score_size_;
  }

  cudnnHandle_t cudnn_handle_;
  bool is_null_input_;
  std::string kernel_name_;

  size_t score_size_;
  size_t mask_size_;
  size_t output_size_;

  size_t batch_size_;
  size_t pad_batch_size_;
  size_t channel_size_;
  size_t height_;
  size_t width_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_FUSED_MASKED_SOFTMAX_H_
