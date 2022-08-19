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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_ADDV2_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_ADDV2_GPU_KERNEL_H_

#include <cuda_runtime_api.h>
#include <vector>
#include <map>
#include <algorithm>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/addv2_impl.cuh"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace kernel {
namespace broadcast{
bool IsBroadcast(const std::vector<size_t> &lhs, const std::vector<size_t> &rhs) {
  if (lhs.size() != rhs.size()) {
    return true;
  }
  for (size_t i = 0; i < lhs.size(); i++) {
    if (lhs[i] != rhs[i]) {
      return true;
    }
  }
  return false;
}
}  // namespace broadcast

constexpr int MAX_DIMS = 7;
constexpr int INPUTS_SIZE = 2;
template <typename T>
class AddV2GpuKernelMod : public NativeGpuKernelMod {
 public:
  AddV2GpuKernelMod() = default;
  ~AddV2GpuKernelMod() override = default;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *input_addr1 = GetDeviceAddress<T>(inputs, 0);
    T *input_addr2 = GetDeviceAddress<T>(inputs, 1);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);
    if (need_broadcast_) {
      CalAddV2(input_elements_, input1_shape_, input2_shape_, output_shape_, input_addr1,
               input_addr2, output_addr, device_id_, reinterpret_cast<cudaStream_t>(stream_ptr));
    } else {
      ElewiseAddV2(output_num_, input_addr1, input_addr2, output_addr, reinterpret_cast<cudaStream_t>(stream_ptr));
    }
    return true;
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) {
    kernel_name_ = base_operator->name();
    if (inputs.empty() || outputs.empty()) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
      return false;
    }

    return true;
  }

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) override {
    int ret = KernelMod::Resize(base_operator, inputs, outputs, others);
    if (ret != 0) {
      return ret;
    }
    if (input_size_list_.size() != INPUTS_SIZE) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "' input size must be equal 2.";
      return KRET_RESIZE_FAILED;
    }

    ResetResource();
    std::vector<size_t> shape1;
    auto shape_1 = inputs.at(kIndex0)->GetShapeVector();
    (void)std::transform(shape_1.begin(), shape_1.end(), std::back_inserter(shape1), LongToSize);
    std::vector<size_t> shape2;
    auto shape_2 = inputs.at(kIndex1)->GetShapeVector();
    (void)std::transform(shape_2.begin(), shape_2.end(), std::back_inserter(shape2), LongToSize);
    auto shape3 = shape1.size() > shape2.size() ? shape1 : shape2;
    need_broadcast_ = broadcast::IsBroadcast(shape1, shape2);
    if (need_broadcast_ && shape3.size() > MAX_DIMS) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of input cannot be greater than " << MAX_DIMS
                        << ", but got " << shape3.size();
    }

    input1_shape_.resize(MAX_DIMS, 1);
    input2_shape_.resize(MAX_DIMS, 1);
    output_shape_.resize(MAX_DIMS, 1);

    for (size_t i = 0; i < shape3.size(); i++) {
      if (need_broadcast_) {
        if (i < MAX_DIMS) {
          output_shape_[i] = shape3[i];
        } else {
          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the index of output should be less than " << MAX_DIMS
                            << ", but got " << i;
        }
      }
      output_num_ *= shape3[i];
    }
    int lhs_offset = shape3.size() - shape1.size();
    for (size_t j = 0; j < shape1.size(); j++) {
      if (need_broadcast_) {
        if ((j + lhs_offset) >= 0 && (j + lhs_offset) < MAX_DIMS) {
          input1_shape_[j + lhs_offset] = shape1[j];
        } else {
          auto index = j + lhs_offset;
          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the index of input cannot be " << index << ", but got "
                            << index;
        }
      }
      input0_num_ *= shape1[j];
    }
    int rhs_offset = shape3.size() - shape2.size();
    for (size_t k = 0; k < shape2.size(); k++) {
      if (need_broadcast_) {
        if ((k + rhs_offset) >= 0 && (k + rhs_offset) < MAX_DIMS) {
          input2_shape_[k + rhs_offset] = shape2[k];
        } else {
          auto index = k + rhs_offset;
          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the index of input cannot be " << index << ", but got "
                            << index;
        }
      }
      input1_num_ *= shape2[k];
    }

    input_elements_ = input_size_list_[0] / sizeof(T);
    InitSizeLists();
    return KRET_OK;
  }
  
  void ResetResource() noexcept {
    need_broadcast_ = false;
    input_elements_ = 0;
    input0_num_ = 1;
    input1_num_ = 1;
    output_num_ = 1;
    input1_shape_.clear();
    input2_shape_.clear();
    output_shape_.clear();
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

  void InitSizeLists() {
    input_size_list_.push_back(input0_num_ * sizeof(T));
    input_size_list_.push_back(input1_num_ * sizeof(T));
    output_size_list_.push_back(output_num_ * sizeof(T));
  }

 private:
  bool need_broadcast_;
  size_t input_elements_;
  size_t input0_num_{1};
  size_t input1_num_{1};
  size_t output_num_{1};
  std::vector<size_t> input1_shape_;
  std::vector<size_t> input2_shape_;
  std::vector<size_t> output_shape_;
};
}  // namespace kernel
}  // namespace mindspore

#endif
