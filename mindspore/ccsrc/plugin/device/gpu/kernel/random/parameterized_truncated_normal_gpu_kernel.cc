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

#include "parameterized_truncated_normal_gpu_kernel.h"
#include "mindspore/core/ops/parameterized_truncated_normal.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/parameterized_truncated_normal_impl.cuh"
#include <utility>
#include <memory>
#include <random>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include "abstract/utils.h"
#include "kernel/common_utils.h"
#include "include/curand_kernel.h"


namespace mindspore {
namespace kernel {
namespace {
using KernelRunFunc = ParameterizedTruncatedNormalGpuKernelMod::KernelRunFunc;
#define ADD_KERNEL(shape_dtype, output_dtype, T)                                       \
  {                                                                                    \
    KernelAttr()                                                                       \
      .AddInputAttr(shape_dtype)                                                       \
      .AddInputAttr(output_dtype)                                                      \
      .AddInputAttr(output_dtype)                                                      \
      .AddInputAttr(output_dtype)                                                      \
      .AddInputAttr(output_dtype)                                                      \
      .AddOutputAttr(output_dtype),                                                    \
      &ParameterizedTruncatedNormalGpuKernelMod::LaunchKernel<T>                       \
  }
}  // namespace

bool ParameterizedTruncatedNormalGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                    const std::vector<KernelTensorPtr> &inputs,
                                                    const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  //the size of per element of args
  unit_output_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(0).first);

  // setup seed
  int64_t seed_ = GetValue<int64_t>(base_operator->GetAttr("seed"));
  int64_t seed2_ = GetValue<int64_t>(base_operator->GetAttr("seed2"));
  if (seed_ > 0) {
    final_seed_ = seed_;
  } else if (seed2_ > 0) {
    final_seed_ = seed2_;
  } else {
    std::random_device rd;
    final_seed_ = static_cast<int64_t>(rd());
  }

  return true;
}

int ParameterizedTruncatedNormalGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                     const std::vector<KernelTensorPtr> &inputs,
                                                     const std::vector<KernelTensorPtr> &outputs,
                                                     const std::map<uint32_t, tensor::TensorPtr> &) {
  // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
  for (const auto &input : inputs) {
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }

  ResetResource();

  std::vector<int64_t> mean_shape = std::vector<int64_t>(inputs.at(kIndex1)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex1)->GetDeviceShapeAdaptively().end()); 
  std::vector<int64_t> stdevs_shape = std::vector<int64_t>(inputs.at(kIndex2)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex2)->GetDeviceShapeAdaptively().end());
  std::vector<int64_t> min_shape = std::vector<int64_t>(inputs.at(kIndex3)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex3)->GetDeviceShapeAdaptively().end());
  std::vector<int64_t> max_shape = std::vector<int64_t>(inputs.at(kIndex4)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex4)->GetDeviceShapeAdaptively().end());                                                          
  std::vector<int64_t> output_shape = std::vector<int64_t>(outputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                                           outputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  int64_t mean_elements = std::accumulate(mean_shape.begin(), mean_shape.end(), 1, std::multiplies<int64_t>());
  int64_t stdevs_elements = std::accumulate(stdevs_shape.begin(), stdevs_shape.end(), 1, std::multiplies<int64_t>());
  int64_t min_elements = std::accumulate(min_shape.begin(), min_shape.end(), 1, std::multiplies<int64_t>());
  int64_t max_elements = std::accumulate(max_shape.begin(), max_shape.end(), 1, std::multiplies<int64_t>());
  output_elements_ = std::accumulate(output_shape.begin(), output_shape.end(), 1, std::multiplies<int64_t>());

  batch_size_ = output_shape[0];
  samples_per_batch_ = output_elements_ / batch_size_;

  if (output_elements_ == 0) {
    is_null_input_ = true;
  }
  input_size_list_.emplace_back(mean_elements * unit_output_size_);
  input_size_list_.emplace_back(stdevs_elements * unit_output_size_);
  input_size_list_.emplace_back(min_elements * unit_output_size_);
  input_size_list_.emplace_back(max_elements * unit_output_size_);
  output_size_list_.emplace_back(output_elements_ * unit_output_size_);
  workspace_size_list_.push_back(output_elements_ * sizeof(curandStatePhilox4_32_10_t));

  return KRET_OK;
}

template <typename T>
bool ParameterizedTruncatedNormalGpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                            const std::vector<AddressPtr> &workspace,
                                                            const std::vector<kernel::AddressPtr> &outputs) {                                                         
  T *mean = GetDeviceAddress<T>(inputs, kIndex1);
  T *stdevs = GetDeviceAddress<T>(inputs, kIndex2);
  T *min = GetDeviceAddress<T>(inputs, kIndex3);
  T *max = GetDeviceAddress<T>(inputs, kIndex4);
  T *output = GetDeviceAddress<T>(outputs, kIndex0);

  // launch kernel function
  ParameterizedTruncatedNormal(final_seed_, batch_size_, samples_per_batch_, mean, stdevs, min, max,
                               output, device_id_, reinterpret_cast<cudaStream_t>(cuda_stream_));

  return true;
}

const std::vector<std::pair<KernelAttr, KernelRunFunc>> &ParameterizedTruncatedNormalGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, KernelRunFunc>> func_list = {
    ADD_KERNEL(kNumberTypeInt32, kNumberTypeFloat16, half),
    ADD_KERNEL(kNumberTypeInt32, kNumberTypeFloat32, float),    
    ADD_KERNEL(kNumberTypeInt32, kNumberTypeFloat64, double),
    ADD_KERNEL(kNumberTypeInt64, kNumberTypeFloat16, half),
    ADD_KERNEL(kNumberTypeInt64, kNumberTypeFloat32, float),    
    ADD_KERNEL(kNumberTypeInt64, kNumberTypeFloat64, double),  
  };

  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, ParameterizedTruncatedNormal, ParameterizedTruncatedNormalGpuKernelMod);

}  // namespace kernel
}  // namespace mindspore