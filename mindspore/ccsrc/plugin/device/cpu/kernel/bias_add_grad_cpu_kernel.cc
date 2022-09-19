/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/bias_add_grad_cpu_kernel.h"

#include <algorithm>
#include <utility>

#include "plugin/device/cpu/kernel/nnacl/fp32/reduce_fp32.h"
#include "plugin/device/cpu/kernel/nnacl/errorcode.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kBiasAddGradMinDim = 2;
constexpr size_t kBiasAddGradMaxDim = 5;
constexpr size_t kBiasAddGradInputsNum = 1;
constexpr size_t kBiasAddGradOutputsNum = 1;
constexpr size_t KErrorSize = 1;
constexpr size_t kThreeDimShape = 3;
constexpr size_t KLastDim = 2;
}  // namespace

void BiasAddGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  input_shape_ = Convert2SizeTClipNeg(AnfAlgo::GetInputDeviceShape(kernel_node, 0));
  data_format_ = common::AnfAlgo::GetNodeAttr<string>(kernel_node, FORMAT);

  if (input_shape_.size() < 2) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', input tensor's dimension must be at least 2, but got "
                      << input_shape_.size();
  }

  if ((input_shape_.size() < kBiasAddGradMinDim || input_shape_.size() > kBiasAddGradMaxDim) &&
      data_format_ == "NHWC") {
    MS_LOG(EXCEPTION)
      << "For '" << kernel_name_
      << "', the dimension of 'input_x' tensor must be 2D-5D when data_format is NHWC, but input tensor's dimension is "
      << input_shape_.size();
  }

  if ((input_shape_.size() < kBiasAddGradMinDim || input_shape_.size() > kBiasAddGradMaxDim) &&
      data_format_ == "NCHW") {
    MS_LOG(EXCEPTION)
      << "For '" << kernel_name_
      << "', the dimension of 'input_x' tensor must be 2D-5D when data_format is NCHW, but input tensor's dimension is "
      << input_shape_.size();
  }

  if (input_shape_.size() == kThreeDimShape && input_shape_[KLastDim] == KErrorSize && data_format_ == "NCHW") {
    MS_LOG(EXCEPTION)
      << "For '" << kernel_name_
      << "', input tensor's dimension is 3, when data_format is NCHW, the last dimension size should greater than 1 "
         " but got "
      << KErrorSize;
  }

  if (input_shape_.size() != kBiasAddGradMaxDim && (data_format_ == "NCDHW")) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of 'input_x' tensor must be 5D when data_format is NCDHW, but "
                         "input tensor's dimension is "
                      << input_shape_.size();
  }

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION)
      << "For BiasAddGrad, BiasAddGrad type should be uint8_t, uint16_t, uint32_t, uint64_t, int8_t, int16_t, "
         "int32_t, int64_t, float16, float, double, complex64, complex128, but got data type: "
      << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}

template <typename T>
bool BiasAddGradCpuKernelMod::ComputeNHWC(const T *src_addr, T *output_addr, size_t num_value, size_t step) {
  for (size_t i = 0; i < step; i++) {
    output_addr[i] = (T)0;
  }
  auto task = [this, &output_addr, &src_addr, num_value, step](size_t start, size_t end) {
    for (size_t i = 0; i < num_value; i++) {
      if (step == 0) {
        MS_LOG(EXCEPTION) << "For step, The value can not be 0 " << step;
      }
      output_addr[i % step] += src_addr[i];
    }
  };
  ParallelLaunchAutoSearch(task, input_shape_[0], this, &parallel_search_info_);
  return true;
}

template <typename T>
bool BiasAddGradCpuKernelMod::ComputeNCHW(const T *src_addr, T *output_addr, size_t hw_size) {
  auto task = [this, &output_addr, &src_addr, hw_size](size_t start, size_t end) {
    size_t c_size = input_shape_[1];
    for (size_t c = 0; c < c_size; ++c) {
      output_addr[c] = (T)0;
      for (size_t n = 0; n < input_shape_[0]; ++n) {
        size_t offset = n * c_size * hw_size + c * hw_size;
        for (size_t hw = 0; hw < hw_size; ++hw) {
          *(output_addr + c) += *(src_addr + offset + hw);
        }
      }
    }
  };
  ParallelLaunchAutoSearch(task, input_shape_[0], this, &parallel_search_info_);
  return true;
}

template <typename T>
bool BiasAddGradCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kBiasAddGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kBiasAddGradOutputsNum, kernel_name_);
  const auto *input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  int64_t input_shape_size = input_shape_.size();
  size_t step = input_shape_[input_shape_size - 1];
  size_t num_value = 1;
  for (size_t i = 0; i < input_shape_.size(); ++i) {
    num_value *= input_shape_[i];
  }

  size_t hw_size = 1;
  for (size_t i = 2; i < input_shape_.size(); ++i) {
    hw_size *= input_shape_[i];
  }
  if constexpr (std::is_same_v<T, float>) {
    if (input_shape_.size() > 2) {
      if (data_format_ == "NHWC") {
        ComputeNHWC<T>(input_addr, output_addr, num_value, step);
      } else {
        size_t c_size = input_shape_[1];
        for (size_t c = 0; c < c_size; ++c) {
          output_addr[c] = (T)0;
          for (size_t n = 0; n < input_shape_[0]; ++n) {
            size_t offset = n * c_size * hw_size + c * hw_size;
            for (size_t hw = 0; hw < hw_size; ++hw) {
              output_addr[c] += input_addr[offset + hw];
            }
          }
        }
      }
    } else if (input_shape_.size() == 2) {
      auto task = [this, input_addr, output_addr](size_t start, size_t end) {
        int ret =
          ReduceSumDim2Axis0(end - start, input_shape_[1], input_shape_[0], input_addr + start, output_addr + start);
        if (ret != NNACL_OK) {
          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', ReduceSumDim2Axis0 failed. Error no: " << ret;
        }
      };
      ParallelLaunchAutoSearch(task, input_shape_[1], this, &parallel_search_info_);
    }
  } else {
    if (data_format_ == "NHWC") {
      ComputeNHWC<T>(input_addr, output_addr, num_value, step);
    } else {
      ComputeNCHW<T>(input_addr, output_addr, hw_size);
    }
  }
  return true;
}

std::vector<std::pair<KernelAttr, BiasAddGradCpuKernelMod::BiasAddGradFunc>> BiasAddGradCpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
   &BiasAddGradCpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
   &BiasAddGradCpuKernelMod::LaunchKernel<uint16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
   &BiasAddGradCpuKernelMod::LaunchKernel<uint32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
   &BiasAddGradCpuKernelMod::LaunchKernel<uint64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
   &BiasAddGradCpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
   &BiasAddGradCpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   &BiasAddGradCpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &BiasAddGradCpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &BiasAddGradCpuKernelMod::LaunchKernel<float16>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &BiasAddGradCpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &BiasAddGradCpuKernelMod::LaunchKernel<double>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
   &BiasAddGradCpuKernelMod::LaunchKernel<complex64>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
   &BiasAddGradCpuKernelMod::LaunchKernel<complex128>}};

std::vector<KernelAttr> BiasAddGradCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, BiasAddGradFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, BiasAddGrad, BiasAddGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
