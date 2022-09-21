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

#include "plugin/device/cpu/kernel/bias_add_cpu_kernel.h"

#include <algorithm>
#include <utility>

#include "plugin/device/cpu/kernel/nnacl/fp32/add_fp32.h"
#include "plugin/device/cpu/kernel/nnacl/errorcode.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kBiasAddMinDim = 2;
constexpr size_t kBiasAddMaxDim = 5;
constexpr size_t kBiasAddInputsNum = 2;
constexpr size_t kBiasAddOutputsNum = 1;
}  // namespace

void BiasAddCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  input_shape_ = Convert2SizeTClipNeg(AnfAlgo::GetInputDeviceShape(kernel_node, 0));
  bias_shape_ = Convert2SizeTClipNeg(AnfAlgo::GetInputDeviceShape(kernel_node, 1));
  data_shape_ = input_shape_.size();
  if (bias_shape_.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of 'bias' tensor must be 1D, but got dimension: " << bias_shape_.size();
  }
  if (common::AnfAlgo::HasNodeAttr("data_format", kernel_node)) {
    data_format_ = common::AnfAlgo::GetNodeAttr<string>(kernel_node, "data_format");
  }

  if ((input_shape_.size() < kBiasAddMinDim || input_shape_.size() > kBiasAddMaxDim) && data_format_ == "NHWC") {
    MS_LOG(EXCEPTION)
      << "For '" << kernel_name_
      << "', the dimension of 'input_x' tensor must be 2D-5D when data_format is NHWC, but input tensor's dimension is "
      << input_shape_.size();
  }

  if ((input_shape_.size() < kBiasAddMinDim || input_shape_.size() > kBiasAddMaxDim) && data_format_ == "NCHW") {
    MS_LOG(EXCEPTION)
      << "For '" << kernel_name_
      << "', the dimension of 'input_x' tensor must be 2D-5D when data_format is NCHW, but input tensor's dimension is "
      << input_shape_.size();
  }

  if (input_shape_.size() != kBiasAddMaxDim && (data_format_ == "NCDHW")) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of 'input_x' tensor must be 5D when data_format is NCDHW, but "
                         "input tensor's dimension is "
                      << input_shape_.size();
  }

  if (data_format_ == "NHWC") {
    if (input_shape_[input_shape_.size() - 1] != bias_shape_[0]) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', the first dimension length of 'bias' should be equal to "
                           "the last dimension length of 'input_x', but got the first dimension length of 'bias': "
                        << bias_shape_[0]
                        << ", and the last dimension length of 'input_x': " << input_shape_[input_shape_.size() - 1];
    }
  } else if (data_format_ == "NCHW" || data_format_ == "NCDHW") {
    if (input_shape_[1] != bias_shape_[0]) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', the first dimension length of 'bias' should be equal to "
                           "the second dimension length of 'input_x', but got the first dimension length of 'bias': "
                        << bias_shape_[0] << ", and the second dimension length of 'input_x': " << input_shape_[1];
    }
  }
  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "For BiasAdd, BiasAdd type should be uint8_t, uint16_t, uint32_t, uint64_t, int8_t, int16_t, "
                         "int32_t, int64_t, float16, float, double, complex64, complex128, but got data type: "
                      << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}
template <typename T>
bool BiasAddCpuKernelMod::ComputeNHWC(const T *src_addr, const T *bias_addr, T *output_addr, size_t num_value,
                                      size_t num_bias) {
  if (num_bias == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', 'bias' tensor shape not be 0, but got : " << num_bias;
  }
  auto task = [this, &output_addr, &src_addr, &bias_addr, num_value, num_bias](size_t start, size_t end) {
    for (size_t i = 0; i < num_value / num_bias; i++) {
      for (size_t j = 0; j < num_bias; j++) {
        size_t it = i * num_bias + j;
        *(output_addr + it) = (*(src_addr + it)) + (*(bias_addr + j));
      }
    }
  };
  ParallelLaunchAutoSearch(task, input_shape_[0], this, &parallel_search_info_);
  return true;
}
template <typename T>
bool BiasAddCpuKernelMod::ComputeNCHW(const T *src_addr, const T *bias_addr, T *output_addr, size_t num_value,
                                      size_t num_bias) {
  if (num_bias == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', 'bias' tensor shape not be 0, but got : " << num_bias;
  }
  auto len = num_value / input_shape_[0] / num_bias;
  auto task = [this, &output_addr, &src_addr, &bias_addr, num_value, num_bias, len](size_t start, size_t end) {
    for (size_t i = 0; i < input_shape_[0]; i++) {
      for (size_t j = 0; j < num_bias; j++) {
        for (size_t k = 0; k < len; k++) {
          size_t it = i * num_bias * len + j * len + k;
          *(output_addr + it) = (*(src_addr + it)) + (*(bias_addr + j));
        }
      }
    }
  };
  ParallelLaunchAutoSearch(task, input_shape_[0], this, &parallel_search_info_);
  return true;
}
template <typename T>
bool BiasAddCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kBiasAddInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kBiasAddOutputsNum, kernel_name_);
  const auto *src_addr = reinterpret_cast<T *>(inputs[0]->addr);
  const auto *bias_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  size_t num_value = 1;
  size_t num_bias = bias_shape_[0];
  for (size_t i = 0; i < input_shape_.size(); ++i) {
    num_value *= input_shape_[i];
  }
  if constexpr (std::is_same_v<T, float>) {
    if (input_shape_.size() > 2) {
      size_t hw_size = 1;
      for (size_t i = 2; i < input_shape_.size(); ++i) {
        hw_size *= input_shape_[i];
      }
      if (data_format_ == "NHWC") {
        ComputeNHWC<T>(src_addr, bias_addr, output_addr, num_value, num_bias);
      } else {
        size_t c_size = input_shape_[1];
        for (size_t n = 0; n < input_shape_[0]; ++n) {
          for (size_t c = 0; c < c_size; ++c) {
            size_t offset = n * c_size * hw_size + c * hw_size;
            size_t hw = 0;
#ifdef ENABLE_AVX
            constexpr size_t C8NUM = 8;
            size_t hw8 = hw_size / C8NUM * C8NUM;
            const float *in_ptr = src_addr + offset;
            float *out_ptr = output_addr + offset;
            for (; hw < hw8; hw += C8NUM) {
              __m256 src_r1 = _mm256_loadu_ps(in_ptr);
              __m256 bias_r2 = _mm256_set1_ps(bias_addr[c]);
              __m256 dst_r3 = _mm256_add_ps(src_r1, bias_r2);
              _mm256_storeu_ps(out_ptr, dst_r3);

              in_ptr += C8NUM;
              out_ptr += C8NUM;
            }
#endif
            for (; hw < hw_size; ++hw) {
              output_addr[offset + hw] = src_addr[offset + hw] + bias_addr[c];
            }
          }
        }
      }
    } else {
      auto task = [&](size_t start, size_t end) {
        for (size_t n = start; n < end; ++n) {
          size_t n_offset = input_shape_[1] * n;
          if (ElementAdd(src_addr + n_offset, bias_addr, output_addr + n_offset, input_shape_[1]) != NNACL_OK) {
            MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', ElementAdd failed.";
          }
        }
      };
      ParallelLaunchAutoSearch(task, input_shape_[0], this, &parallel_search_info_);
    }
  } else {
    if (data_format_ == "NHWC") {
      ComputeNHWC<T>(src_addr, bias_addr, output_addr, num_value, num_bias);
    } else {
      ComputeNCHW<T>(src_addr, bias_addr, output_addr, num_value, num_bias);
    }
  }
  return true;
}

std::vector<std::pair<KernelAttr, BiasAddCpuKernelMod::BiasAddFunc>> BiasAddCpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
   &BiasAddCpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
   &BiasAddCpuKernelMod::LaunchKernel<uint16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
   &BiasAddCpuKernelMod::LaunchKernel<uint32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
   &BiasAddCpuKernelMod::LaunchKernel<uint64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
   &BiasAddCpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
   &BiasAddCpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   &BiasAddCpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &BiasAddCpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &BiasAddCpuKernelMod::LaunchKernel<float16>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &BiasAddCpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &BiasAddCpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddInputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &BiasAddCpuKernelMod::LaunchKernel<complex64>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &BiasAddCpuKernelMod::LaunchKernel<complex128>}};

std::vector<KernelAttr> BiasAddCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, BiasAddFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, BiasAdd, BiasAddCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
