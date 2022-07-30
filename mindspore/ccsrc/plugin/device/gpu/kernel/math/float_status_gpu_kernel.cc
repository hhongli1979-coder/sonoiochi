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

#include "plugin/device/gpu/kernel/math/float_status_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/slice_impl.cuh"
#include "kernel/common_utils.h"
#include <memory>
#include <utility>

namespace mindspore {
namespace kernel {
namespace 
{
constexpr auto kFloatStatus = "FloatStatus";
constexpr auto kIsInf = "IsInf";
constexpr auto kIsNan = "IsNan";
constexpr auto kIsFinite = "IsFinite";
} // namespace 

std::map<std::string, std::vector<std::pair<KernelAttr, FloatStatusGpuKernelMod::FloatStatusFunc>>>
  FloatStatusGpuKernelMod::kernel_attr_map_ = {
    {kFloatStatus,
     {{KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
       &FloatStatusGpuKernelMod::LaunchKernel<float>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat32),
       &FloatStatusGpuKernelMod::LaunchKernel<half>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat32),
       &FloatStatusGpuKernelMod::LaunchKernel<double>}}},
    {kIsInf,
     {{KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<float>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<half>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<double>}}},
    {kIsNan,
     {{KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<float>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<half>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<double>}}},
    {kIsFinite,
     {{KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<float>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<half>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),
       &FloatStatusGpuKernelMod::LaunchKernel<double>}}}};

bool FloatStatusGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                       const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto iter = kernel_attr_map_.find(kernel_name_);
  if (iter == kernel_attr_map_.end()) {
    MS_LOG(ERROR) << "For 'FloatStatus op', the kernel name must be in " << kernel::Map2Str(kernel_attr_map_) << ", but got "
                  << kernel_name_;
    return false;
  }
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto iter1 = kOpTypeMap.find(kernel_name_);
  if (iter1 == kOpTypeMap.end()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << ", only support these types: FloatStatus, IsInf, IsNan, IsFinite "
    << "currently, but got " << kernel_name_;
  }
  kernel_optype_ = iter1->second;
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = kernel_attr_map_.at(kernel_name_)[index].second;
  return true;
}

int FloatStatusGpuKernelMod::Resize(
  const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
  const std::vector<KernelTensorPtr> &outputs,
  const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto input_shape = inputs.at(kIndex0)->GetShapeVector();
  input_size_ = SizeOf(input_shape);
  size_t input_element_num =
    std::accumulate(input_shape.begin(), input_shape.end(), size_t(1), std::multiplies<size_t>());
  is_null_input_ = (input_element_num == 0);
  if (is_null_input_) {
    return KRET_OK;
  }
  return KRET_OK;
}

template <typename T>
bool FloatStatusGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &outputs) {
  // std::map<std::string, std::function<void(const size_t, const T *, T *, cudaStream_t)>> func_map;
  // std::map<std::string, std::function<void(const size_t, const T *, T *, cudaStream_t)>> func_map_normal = {
  //   {kFloatStatus, CalFloatStatus<T>},
  //   {kIsInf, CalIsInf<T>},
  //   {kIsNan, CalIsNan<T>},
  //   {kIsFinite, CalIsFinite<T>},
  // };
  // copy(func_map_normal.begin(), func_map_normal.end(), inserter(func_map, func_map.begin()));
  // auto iter = func_map.find(kernel_name_);
  // if (iter == func_map.end()) {
  //   MS_LOG(ERROR) << "For 'FloatStatus', only support these types: " << kernel::Map2Str(func_map) << " currently, but got "
  //                 << kernel_name_;
  //   return false;
  // }
  // auto input_ptr = reinterpret_cast<T *>(inputs.at(kIndex0)->addr);
  // auto output_ptr = reinterpret_cast<bool *>(outputs.at(kIndex0)->addr);
  // if (kernel_name_ == kFloatStatus){
  //   output_ptr = reinterpret_cast<T *>(outputs.at(kIndex0)->addr);
  // }
  // iter->second(input_size_list_[0] / sizeof(T), input_ptr, output_ptr, reinterpret_cast<cudaStream_t>(cuda_stream_));
  // return true;
    if (is_null_input_) {
      return true;
    }
    T *input = GetDeviceAddress<T>(inputs, 0);

    switch (kernel_optype_) {
      case OP_STATUS: {
        float *output = GetDeviceAddress<float>(outputs, 0);
        FillDeviceArray(outputs[0]->size / sizeof(float), output, 0.0f, reinterpret_cast<cudaStream_t>(cuda_stream_));
        CalFloatStatus(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(cuda_stream_));
        break;
      }
      case OP_INF: {
        bool *output = GetDeviceAddress<bool>(outputs, 0);
        CalIsInf(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(cuda_stream_));
        break;
      }
      case OP_NAN: {
        bool *output = GetDeviceAddress<bool>(outputs, 0);
        CalIsNan(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(cuda_stream_));
        break;
      }
      case OP_FINITE: {
        bool *output = GetDeviceAddress<bool>(outputs, 0);
        CalIsFinite(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(cuda_stream_));
        break;
      }
      default: {
        MS_LOG(EXCEPTION) << "FloatStatus type " << kernel_name_ << " is not supported.";
      }
    }
    return true;
}

std::vector<KernelAttr> FloatStatusGpuKernelMod::GetOpSupport() {
  auto iter = kernel_attr_map_.find(kernel_name_);
  if (iter == kernel_attr_map_.end()) {
    MS_LOG(ERROR) << "For 'FloatStatus op', the kernel name must be in " << kernel::Map2Str(kernel_attr_map_) << ", but got "
                  << kernel_name_;
    return std::vector<KernelAttr>{};
  }
  std::vector<KernelAttr> support_list;
  (void)std::transform(iter->second.begin(), iter->second.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, FloatStatusFunc> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, CalFloatStatus, []() { return std::make_shared<FloatStatusGpuKernelMod>(kFloatStatus); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, CalIsInf, []() { return std::make_shared<FloatStatusGpuKernelMod>(kIsInf); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, CalIsNan, []() { return std::make_shared<FloatStatusGpuKernelMod>(kIsNan); });
MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeGpuKernelMod, CalIsFinite, []() { return std::make_shared<FloatStatusGpuKernelMod>(kIsFinite); });

}  // namespace kernel
}  // namespace mindspore
