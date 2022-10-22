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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_OTHER_CONCAT_OFFSET_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_OTHER_CONCAT_OFFSET_GPU_KERNEL_H_

#include <vector>
#include <string>
#include <map>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
class ConcatOffsetGpuKernelMod : public NativeGpuKernelMod {
 public:
  ConcatOffsetGpuKernelMod() {}
  ~ConcatOffsetGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    S *output_device_address = GetDeviceAddress<S>(outputs, 0);
    size_t out_size = out_offset_.size() * sizeof(S);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(output_device_address, out_offset_.data(), out_size, cudaMemcpyHostToDevice,
                      reinterpret_cast<cudaStream_t>(stream_ptr)),
      "cudaMemcpyAsync error in ConcatOffsetGpuKernelMod::Launch");
    return true;
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override {
    kernel_name_ = base_operator->name();
    size_t input_num = inputs.size();
    if (input_num == 0) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of input should be greater than 0";
      return false;
    }
    size_t output_num = outputs.size();
    if (output_num != 1) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs must be 1, but got " << output_num;
      return false;
    }
    return true;
  }

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) {
    int ret = KernelMod::Resize(base_operator, inputs, outputs);
    if (ret != 0) {
      return ret;
    }

    size_t input_num = inputs.size();
    auto input_shape = inputs[kIndex0]->GetShapeVector();
    auto rank = input_shape.size();
    auto rank_int = SizeToInt(rank);
    auto axis = static_cast<int>(GetValue<int64_t>(base_operator->GetAttr("axis")));
    if (axis < -rank_int || axis >= rank_int) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the 'axis' should be in the range [-" << rank << "," << rank
                        << "), but got " << axis;
    }
    if (axis < 0) {
      axis += rank_int;
    }
    for (size_t i = 0; i < input_num; i++) {
      int64_t input_size = 1;
      input_shape = inputs[i]->GetShapeVector();
      for (size_t j = 0; j < input_shape.size(); j++) {
        input_size *= input_shape[j];
      }
      input_size_list_.push_back(LongToSizeClipNeg(input_size) * sizeof(T));
    }
    // cal offset
    auto output_shape = outputs[kIndex0]->GetShapeVector();
    int64_t shape_offset = output_shape[axis];
    std::vector<size_t> offset(input_num, 0);
    for (size_t i = 1; i < input_num; i++) {
      input_shape = inputs[i]->GetShapeVector();
      if (input_shape.size() != rank) {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << " the dimension of input should be equal, but got:"
                          << " the dimension of the " << i << "'th input: " << input_shape.size()
                          << " and the dimension of the first input:  " << rank;
      }
      offset[i] = LongToSizeClipNeg(shape_offset);
      shape_offset += input_shape[axis];
    }
    constexpr size_t kConcatOffsetOutputShapeSize = 2;
    auto output_shape_pos = Convert2SizeTClipNeg(output_shape);
    if (output_shape_pos.size() != kConcatOffsetOutputShapeSize) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of output should be "
                        << kConcatOffsetOutputShapeSize << ", but got:" << output_shape_pos.size();
    }
    if (output_shape_pos[0] != input_num) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', the first dimension value of output should be equal to "
                           "the number of input, but got the first dimension value of output: "
                        << output_shape_pos[0] << ", and the number of input: " << input_num;
    }
    if (output_shape_pos[1] != rank) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', the second dimension value of output should be equal to "
                           "the dimension of input, but got the second dimension value of output: "
                        << output_shape_pos[1] << ", and the dimension of input: " << rank;
    }
    auto output_size = input_num * rank;
    out_offset_.assign(output_size, 0);
    for (size_t i = 0; i < input_num; ++i) {
      out_offset_[i * rank + axis] = offset[i];
    }
    output_size_list_.push_back(out_offset_.size() * sizeof(S));
    InitSizeLists();
    return KRET_OK;
  }

  void ResetResource() noexcept { out_offset_.clear(); }

 protected:
  void InitSizeLists() {}

 private:
  std::vector<S> out_offset_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_OTHER_CONCAT_OFFSET_GPU_KERNEL_H_
