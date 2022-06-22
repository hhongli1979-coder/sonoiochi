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

#include "include/curand.h"
#include "kernel/common_utils.h"
#include "plugin/device/gpu/kernel/arrays/extract_glimpse_gpu_kernel.h"
#include "mindspore/core/ops/extract_glimpse.h"
#include <string>
#include <algorithm>
namespace mindspore {
namespace kernel {
constexpr int64_t INPUTS_DIMS = 4;
constexpr int64_t SIZE_DIMS = 1;
constexpr int64_t OFFSETS_DIMS = 2;
constexpr size_t kExtractGlimpseInputsNum = 3;
constexpr size_t kExtractGlimpseOutputsNum = 1;
//constexpr size_t kNoiseZero = 0;
//constexpr size_t kNoiseGaussian = 1;
//constexpr size_t kNoiseUniform = 2;
bool ExtractGlimpseGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                      const std::vector<KernelTensorPtr> &inputs,
                                      const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::ExtractGlimpse>(base_operator);
  if (!kernel_ptr) {
    MS_LOG(ERROR) << "failed!";
    return false;
  }
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kExtractGlimpseInputsNum, kernel_ptr->name());
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kExtractGlimpseOutputsNum, kernel_ptr->name());

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "For '" << kernel_ptr->name()
                      << "', it does not support this kernel data type: " << kernel_attr;
  }
  outputs_ = outputs;
  kernel_func_ = func_list_[index].second;
  is_need_retrieve_output_shape_ = true;
  return true;
  }

int ExtractGlimpseGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                       const std::vector<KernelTensorPtr> &inputs,
                                       const std::vector<KernelTensorPtr> &outputs,
                                       const std::map<uint32_t, tensor::TensorPtr> &others) {
  ResetResource();
  outputs_ = outputs;
  inputs_shape = inputs[kIndex0]->GetShapeVector();
  size_shape = inputs[kIndex1]->GetShapeVector();
  offsets_shape = inputs[kIndex3]->GetShapeVector();
  output_shape = outputs[kIndex0]->GetShapeVector();
  if (!(CHECK_SHAPE_POSITIVE(inputs_shape) && CHECK_SHAPE_POSITIVE(size_shape) &&
        CHECK_SHAPE_POSITIVE(offsets_shape))) {
    is_null_input_ = true;
    InitSizeLists();
    return 0;
  }
  if (offsets_shape[1] != 2) {
    //MS_EXCEPTION(ValueError) << "The second dimension of offsets must be 2, "
    MS_LOG(ERROR) << "The second dimension of offsets must be 2, "
                             << "but got " << offsets_shape[1] << ".";
    return false;
  }
  if (offsets_shape[0] != inputs_shape[0]) {
    //MS_EXCEPTION(ValueError) << "The first dimension of offsets must be consistent with "
    MS_LOG(ERROR) << "The first dimension of offsets must be consistent with "
                             << "the first dimension of x, "
                             << "but got " << offsets_shape[0] << ".";
    return false;
  }
  batch_cnt_ = inputs_shape[0];
  image_height_ = inputs_shape[1];
  image_width_ = inputs_shape[2];
  channels_ = inputs_shape[3];
  inputs_elements_ = batch_cnt_ * image_height_ * image_width_ * channels_;
  size_elements_ = 2;
  offsets_elements_ = batch_cnt_ * 2;
  output_elements_ = output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3];

  auto GetNums = [](const std::vector<int64_t> &shape) {
    size_t res = 1;
    for (const auto &sh : shape) {
      res *= LongToSize(sh);
    }
    return res;
  };
  inputs_size_ =  abstract::TypeIdSize(inputs[kIndex0]->GetDtype()) * GetNums(inputs_shape);
  size_size_ =  abstract::TypeIdSize(inputs[kIndex1]->GetDtype()) * GetNums(size_shape);
  offsets_size_ =  abstract::TypeIdSize(inputs[kIndex2]->GetDtype()) * GetNums(offsets_shape);
  output_size_ =  abstract::TypeIdSize(outputs[kIndex0]->GetDtype()) * GetNums(output_shape);
  InitSizeLists();
  return 0;
}

void ExtractGlimpseGpuKernelMod::ResetResource() noexcept {
  inputs_elements_ = 0;
  size_elements_ = 0;
  offsets_elements_ = 0;
  output_elements_ = 0;
  batch_cnt_ = 0;
  channels_ = 0;
  image_height_ = 0;
  image_width_ = 0;
  centered_ = true;
  normalized_ = true;
  uniform_noise_ = false;
  noise_ = ExtractGlimpsenoiseMode::UNIFORM;
  is_null_input_ = false;
  stream_ptr_ = nullptr;
  input_size_list_.clear();
  output_size_list_.clear();
  //workspace_size_list_.clear();
}

void ExtractGlimpseGpuKernelMod::InitSizeLists() {
  (void)input_size_list_.emplace_back(inputs_size_);
  (void)input_size_list_.emplace_back(size_size_);
  (void)input_size_list_.emplace_back(offsets_size_);
  (void)output_size_list_.emplace_back(output_size_);
  //(void)workspace_size_list_.emplace_back(inputs_size_);
  //(void)workspace_size_list_.emplace_back(size_size_);
  //(void)workspace_size_list_.emplace_back(offsets_size_);
}

template <typename T>
bool ExtractGlimpseGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                              const std::vector<AddressPtr> &workspace,
                                              const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  if (is_null_input_) {
    return true;
  }
  T *x = GetDeviceAddress<T>(inputs, kIndex0);
  int *size = GetDeviceAddress<int>(inputs, kIndex1);
  T *offsets = GetDeviceAddress<T>(inputs, kIndex2);
  T *output = GetDeviceAddress<T>(outputs, kIndex0);
  stream_ptr_ = stream_ptr;
  CalExtractGlimpse(output_elements_, batch_cnt_, channels_, image_height_, image_width_, noise_, centered_,
                    normalized_, uniform_noise_, x, size, offsets, output,
                    reinterpret_cast<cudaStream_t>(stream_ptr_));
  return true;
}

void ExtractGlimpseGpuKernelMod::SyncData() {
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr_)),
                                     "For 'ExtractGlimpse', cudaStreamSynchronized failed");
  size_t output_num = outputs_.size();
  for (size_t i = 0; i < output_num; ++i) {
    std::vector<int64_t> shape = outputs_[i]->GetShapeVector();
    if (i == 0) {
      shape[1] = post_output_size_;
    } else if (i == 1) {
      shape[0] = post_output_size_;
    }
    outputs_[i]->SetShapeVector(std::vector<int64_t>(shape.begin(), shape.end()));
  }
}

std::vector<std::pair<KernelAttr, ExtractGlimpseGpuKernelMod::ExtractGlimpseFunc>> ExtractGlimpseGpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32),
   &ExtractGlimpseGpuKernelMod::LaunchKernel<float>}
};
std::vector<KernelAttr> ExtractGlimpseGpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, ExtractGlimpseFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, ExtractGlimpse, ExtractGlimpseGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

