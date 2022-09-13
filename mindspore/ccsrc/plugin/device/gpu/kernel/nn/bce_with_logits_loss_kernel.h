/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BCE_WITH_LOGITS_LOSS_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BCE_WITH_LOGITS_LOSS_KERNEL_H_

#include <vector>
#include <string>
#include <map>
#include <utility>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/bce_with_logits_loss_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr size_t kNumInputs = 4;
constexpr size_t kNumOutputs = 1;
constexpr size_t kInputIndex = 0;
constexpr size_t kWeightIndex = 1;
constexpr size_t kPosWeightIndex = 2;
class BCEWithLogitsLossKernelMod : public NativeGpuKernelMod {
 public:
  BCEWithLogitsLossKernelMod() {}
  ~BCEWithLogitsLossKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override {
    kernel_name_ = base_operator->name();
    if (inputs.size() != kNumInputs) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the number of inputs must be 4, but got " << inputs.size();
      return false;
    }
    if (outputs.size() != kNumOutputs) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the number of outputs must be 1, but got " << outputs.size();
      return false;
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
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override {
    if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
      return ret;
    }
    input_shape_ = inputs.at(kInputIndex)->GetShapeVector();
    weight_shape_ = inputs.at(kWeightIndex)->GetShapeVector();
    pos_weight_shape_ = inputs.at(kPosWeightIndex)->GetShapeVector();
    is_null_input_ = CHECK_SHAPE_NULL(input_shape_, kernel_name_, "logits") ||
                     CHECK_SHAPE_NULL(weight_shape_, kernel_name_, "weight") ||
                     CHECK_SHAPE_NULL(pos_weight_shape_, kernel_name_, "pos_weight");
    if (input_shape_.size() < 1) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of logits cannot be less than 1, but got "
                        << input_shape_.size();
    }
    if (weight_shape_.size() < 1) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of weight cannot be less than 1, but got "
                        << weight_shape_.size();
    }
    if (pos_weight_shape_.size() < 1) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of pos_weight cannot be less than 1, but got "
                        << pos_weight_shape_.size();
    }
    if (input_shape_.size() > MAX_LOGITS_DIMENSION) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of logits cannot be greater than "
                        << MAX_LOGITS_DIMENSION << ", but got " << input_shape_.size();
    }
    input_size_ = SizeOf(input_shape_);
    // weight shape
    weight_size_ = SizeOf(weight_shape_);
    weight_need_broadcast_ = NeedBroadcast(&weight_shape_, input_shape_);
    // pos_weight shape
    pos_weight_size_ = SizeOf(pos_weight_shape_);
    pos_weight_need_broadcast_ = NeedBroadcast(&pos_weight_shape_, input_shape_);
    return KRET_OK;
  }

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  bool NeedBroadcast(ShapeVector *shape, const ShapeVector &result_shape) {
    // result_shape is larger that shape
    // and shape is able to broadcasted to result_shape
    if (shape->size() < result_shape.size()) {
      size_t fill_size = result_shape.size() - shape->size();
      (void)shape->insert(shape->begin(), fill_size, 1);
      return true;
    }
    for (size_t i = 0; i < result_shape.size(); i++) {
      if (shape->at(i) != result_shape[i]) {
        return true;
      }
    }
    return false;
  }

  template <typename T>
  bool Execute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
               const std::vector<AddressPtr> &outputs, void *stream_ptr);
  using ExecuteFunc = std::function<bool(BCEWithLogitsLossKernelMod *, const std::vector<AddressPtr> &,
                                         const std::vector<AddressPtr> &, const std::vector<AddressPtr> &, void *)>;
  ExecuteFunc execute_func_{nullptr};
  static std::vector<std::pair<KernelAttr, ExecuteFunc>> func_list_;

  size_t input_size_;
  size_t weight_size_;
  size_t pos_weight_size_;
  bool weight_need_broadcast_;
  bool pos_weight_need_broadcast_;
  bool is_null_input_;
  std::string kernel_name_;
  ShapeVector input_shape_;
  ShapeVector weight_shape_;
  ShapeVector pos_weight_shape_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BCE_WITH_LOGITS_LOSS_KERNEL_H_
