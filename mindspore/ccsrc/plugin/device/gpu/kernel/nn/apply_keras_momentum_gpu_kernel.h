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

#ifndef MINDSPORE_APPLY_KERAS_MOMENTUM_GPU_KERNEL_H
#define MINDSPORE_APPLY_KERAS_MOMENTUM_GPU_KERNEL_H

#include <vector>
#include <string>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/apply_keras_momentum_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr size_t kApplyKasMomentumInputsNum = 5;
constexpr size_t kLearningRateIndex = 2;
constexpr size_t kGradientIndex = 3;
constexpr size_t kMomentumIndex = 4;

template <typename T, typename S>
class ApplyKerasMomentumGpuKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  ApplyKerasMomentumGpuKernelMod()
      : variable_size_(0),
        accumulation_size_(0),
        learning_rate_size_(0),
        gradient_size_(0),
        moment_size_(0),
        use_nesterov_(false),
        is_null_input_(false),
        kernel_name_("ApplyKerasMomentum") {}

  ~ApplyKerasMomentumGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
              void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    T *variable = GetDeviceAddress<T>(inputs, 0);
    T *accumulation = GetDeviceAddress<T>(inputs, 1);
    S *learning_rate = GetDeviceAddress<S>(inputs, kLearningRateIndex);
    T *gradient = GetDeviceAddress<T>(inputs, kGradientIndex);
    S *moment = GetDeviceAddress<S>(inputs, kMomentumIndex);
    ApplyKerasMomentum(inputs[0]->size / sizeof(T), use_nesterov_, variable, accumulation, learning_rate, gradient,
                       moment, reinterpret_cast<cudaStream_t>(stream_ptr));

    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
    size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
    if (common::AnfAlgo::HasNodeAttr("use_nesterov", kernel_node)) {
      use_nesterov_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "use_nesterov");
    }

    kernel_node_ = kernel_node;
    if (input_num != kApplyKasMomentumInputsNum) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 4, but got " << input_num;
    }
    variable_size_ = sizeof(T);
    accumulation_size_ = sizeof(T);
    learning_rate_size_ = sizeof(S);
    gradient_size_ = sizeof(T);
    moment_size_ = sizeof(S);

    auto variable_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    auto accumulation_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    auto gradient_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kGradientIndex);
    is_null_input_ = CHECK_SHAPE_NULL(variable_shape, kernel_name_, "var") ||
                     CHECK_SHAPE_NULL(accumulation_shape, kernel_name_, "accum") ||
                     CHECK_SHAPE_NULL(gradient_shape, kernel_name_, "grad");
    if (is_null_input_) {
      InitSizeLists();
      return true;
    }
    for (size_t i = 0; i < variable_shape.size(); i++) {
      variable_size_ *= variable_shape[i];
    }

    for (size_t i = 0; i < accumulation_shape.size(); i++) {
      accumulation_size_ *= accumulation_shape[i];
    }

    for (size_t i = 0; i < gradient_shape.size(); i++) {
      gradient_size_ *= gradient_shape[i];
    }
    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(variable_size_);
    input_size_list_.push_back(accumulation_size_);
    input_size_list_.push_back(learning_rate_size_);
    input_size_list_.push_back(gradient_size_);
    input_size_list_.push_back(moment_size_);
    output_size_list_.push_back(variable_size_);
    output_size_list_.push_back(accumulation_size_);
  }

 private:
  size_t variable_size_;
  size_t accumulation_size_;
  size_t learning_rate_size_;
  size_t gradient_size_;
  size_t moment_size_;
  bool use_nesterov_;
  bool is_null_input_;
  std::string kernel_name_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_APPLY_KERAS_MOMENTUM_GPU_KERNEL_H
