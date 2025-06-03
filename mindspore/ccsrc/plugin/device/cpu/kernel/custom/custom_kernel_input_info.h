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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_CUSTOM_CUSTOM_KERNEL_INPUT_INFO_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_CUSTOM_CUSTOM_KERNEL_INPUT_INFO_H_

#include <string>
#include <vector>
#include <any>
#include "common/kernel_tensor.h"

namespace mindspore {
class CustomKernelData {
 public:
  CustomKernelData() = default;
  virtual ~CustomKernelData() = default;
};

class KernelInputInfo {
 public:
  KernelInputInfo() = default;
  virtual ~KernelInputInfo() = default;

  template <typename T>
  inline T GetKernelInput(size_t) const {
    return T();
  }

  void SetWorkSpace(const std::vector<size_t> &workspace) { workspace_ = workspace; }
  const std::vector<size_t> &WorkSpace() const { return workspace_; }

  void SetKernelData(CustomKernelData *kernel_data) { kernel_data_ = kernel_data; }
  const CustomKernelData *KernelData() const { return kernel_data_; }

  void DestructKernelData() {
    delete kernel_data_;
    kernel_data_ = nullptr;
  }
  virtual size_t GetInputSize() = 0;
  virtual std::any GetKernelScalarInput(size_t idx) = 0;

 private:
  virtual bool GetBoolInput(size_t idx) = 0;
  virtual int64_t GetIntInput(size_t idx) = 0;
  virtual float GetFloatInput(size_t idx) = 0;
  virtual std::string GetStrInput(size_t idx) = 0;

  virtual std::vector<int64_t> GetIntVecInput(size_t idx) = 0;
  virtual std::vector<float> GetFloatVecInput(size_t idx) = 0;
  virtual std::vector<std::vector<int64_t>> GetInt2DVecInput(size_t idx) = 0;
  virtual std::vector<std::vector<float>> GetFloat2DVecInput(size_t idx) = 0;
  virtual int GetInputTypeId(size_t idx) = 0;
  std::vector<size_t> workspace_;

  CustomKernelData *kernel_data_{nullptr};
};

class KernelInputInfoImpl : public KernelInputInfo {
 public:
  KernelInputInfoImpl() = default;
  virtual ~KernelInputInfoImpl() = default;
  void SetKernelInput(const std::vector<kernel::KernelTensor *> &inputs) { inputs_ = inputs; }
  size_t GetInputSize() { return inputs_.size(); }

  std::any GetKernelScalarInput(size_t idx) {
    auto scalar = inputs_[idx];
    auto type_id = scalar->dtype_id();
    switch (type_id) {
      case kNumberTypeBool:
        return scalar->GetValueWithCheck<bool>();
      case kNumberTypeInt8:
        return scalar->GetValueWithCheck<int8_t>();
      case kNumberTypeInt16:
        return scalar->GetValueWithCheck<int16_t>();
      case kNumberTypeInt32:
        return scalar->GetValueWithCheck<int32_t>();
      case kNumberTypeInt64:
        return scalar->GetValueWithCheck<int64_t>();
      case kNumberTypeUInt8:
        return scalar->GetValueWithCheck<uint8_t>();
      case kNumberTypeUInt16:
        return scalar->GetValueWithCheck<uint16_t>();
      case kNumberTypeUInt32:
        return scalar->GetValueWithCheck<uint32_t>();
      case kNumberTypeUInt64:
        return scalar->GetValueWithCheck<uint64_t>();
      case kNumberTypeFloat32:
        return scalar->GetValueWithCheck<float>();
      case kNumberTypeFloat64:
        return scalar->GetValueWithCheck<double>();
      default:
        MS_LOG(EXCEPTION) << "when convert scalar to tensor, the scalar type: " << static_cast<int>(type_id);
    }
  }

 private:
  bool GetBoolInput(size_t idx) { return inputs_[idx]->GetValueWithCheck<bool>(); }

  int64_t GetIntInput(size_t idx) { return inputs_[idx]->GetValueWithCheck<int64_t>(); }

  float GetFloatInput(size_t idx) { return inputs_[idx]->GetValueWithCheck<float>(); }

  std::string GetStrInput(size_t idx) { return inputs_[idx]->GetValueWithCheck<std::string>(); }

  std::vector<int64_t> GetIntVecInput(size_t idx) { return inputs_[idx]->GetValueWithCheck<std::vector<int64_t>>(); }

  std::vector<float> GetFloatVecInput(size_t idx) { return inputs_[idx]->GetValueWithCheck<std::vector<float>>(); }

  std::vector<std::vector<int64_t>> GetInt2DVecInput(size_t idx) {
    return inputs_[idx]->GetValueWithCheck<std::vector<std::vector<int64_t>>>();
  }

  std::vector<std::vector<float>> GetFloat2DVecInput(size_t idx) {
    return inputs_[idx]->GetValueWithCheck<std::vector<std::vector<float>>>();
  }
  int GetInputTypeId(size_t idx) { return static_cast<int>(inputs_[idx]->dtype_id()); }

  std::vector<kernel::KernelTensor *> inputs_;
};
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_CUSTOM_CUSTOM_KERNEL_INPUT_INFO_H_
