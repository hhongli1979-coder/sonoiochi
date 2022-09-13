/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_GPU_KERNEL_H_

#include <vector>
#include <map>
#include <utility>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sigmoid_cross_entropy_with_logits_grad_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr size_t INPUT_NUM = 3;
class SigmoidCrossEntropyWithLogitsGradGpuKernelMod : public NativeGpuKernelMod {
 public:
  SigmoidCrossEntropyWithLogitsGradGpuKernelMod() : logits_size_(0), labels_size_(0), outputs_size_(0) {}
  ~SigmoidCrossEntropyWithLogitsGradGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    return execute_func_(this, inputs, workspace, outputs, stream_ptr);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override {
    auto kernel_name = base_operator->name();
    size_t input_num = inputs.size();
    if (input_num != INPUT_NUM) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name << "', the number of inputs must be " << INPUT_NUM << ", but got "
                        << input_num;
    }
    auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
    auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
    if (!is_match) {
      MS_LOG(EXCEPTION) << kernel_name_ << " does not support this kernel data type: " << kernel_attr;
      return false;
    }
    execute_func_ = func_list_[index].second;
    return true;
  }

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs,
             const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) override {
    if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
      return ret;
    }

    auto logits_shape = inputs.at(0)->GetShapeVector();
    auto labels_shape = inputs.at(1)->GetShapeVector();
    auto output_shape = inputs.at(2)->GetShapeVector();
    auto kernel_name = base_operator->name();

    logits_size_ *= SizeOf(logits_shape);
    labels_size_ *= SizeOf(labels_shape);
    outputs_size_ *= SizeOf(output_shape);
    return KRET_OK;
  }

 protected:
  void ResetResource() {
    workspace_size_list_.clear();
    logits_size_ = 0;
    labels_size_ = 0;
    outputs_size_ = 0;
  }

  template <typename T, typename S>
  bool Execute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
               const std::vector<AddressPtr> &outputs, void *stream_ptr);
  using ExecuteFunc =
    std::function<bool(SigmoidCrossEntropyWithLogitsGradGpuKernelMod *, const std::vector<AddressPtr> &,
                       const std::vector<AddressPtr> &, const std::vector<AddressPtr> &, void *)>;
  ExecuteFunc execute_func_{nullptr};
  static std::vector<std::pair<KernelAttr, ExecuteFunc>> func_list_;
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  size_t logits_size_;
  size_t labels_size_;
  size_t outputs_size_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_GPU_KERNEL_H_
