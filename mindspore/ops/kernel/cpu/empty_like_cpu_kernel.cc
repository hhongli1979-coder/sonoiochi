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

#include "kernel/cpu/empty_like_cpu_kernel.h"
#include <algorithm>
#include "common/ms_factory.h"

namespace mindspore {
namespace kernel {
namespace empty_like_cpu {
namespace {
constexpr size_t kEmptyLikeInputsNum = 3;
constexpr size_t kEmptyLikeOutputsNum = 1;
}  // namespace

bool EmptyLikeCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmptyLikeInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmptyLikeOutputsNum, kernel_name_);

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto pair = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!pair.first) {
    MS_LOG(ERROR) << "'" << kernel_name_ << "' does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[pair.second].second;
  return true;
}

template<typename T>
bool EmptyLikeCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &,
                                         const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmptyLikeInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmptyLikeOutputsNum, kernel_name_);
  auto device_name_opt = inputs[kIndex2]->GetOptionalValueWithCheck<int64_t>();
  if (device_name_opt.has_value()) {
    auto device_name_enum = device_name_opt.value();
    if (device_name_enum != DEVICE_ASCEND && device_name_enum != DEVICE_NPU) {
      MS_LOG(EXCEPTION) << "EmptyLike kbk mode support ['Ascend', 'npu'] for device";
    }
  }
  return true;
}

// In Kernel, the type of mstype is kNumberTypeInt64;
#define EMPTY_LIKE_CPU_REG(MS_I, MS_O, T)                      \
  KernelAttr()                                                 \
    .AddInputAttr(MS_I)                                        \
    .AddOptionalInputAttr(kNumberTypeInt64)                    \
    .AddOptionalInputAttr(kNumberTypeInt64)                    \
    .AddOutputAttr(MS_O),                                      \
    &EmptyLikeCpuKernelMod::LaunchKernel<T>

std::vector<std::pair<KernelAttr, EmptyLikeCpuKernelMod::EmptyLikeFunc>> EmptyLikeCpuKernelMod::func_list_ = {
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat16, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat32, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeFloat64, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt8, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt16, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeUInt8, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBool, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex64, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeComplex128, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeFloat16, float16)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeFloat32, float)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeFloat64, double)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt8, int8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt16, int16_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, int32_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, int64_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeUInt8, uint8_t)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeBool, bool)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeComplex64, complex64)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeComplex128, complex128)},
  {EMPTY_LIKE_CPU_REG(kNumberTypeBFloat16, kNumberTypeBFloat16, bfloat16)}};

std::vector<KernelAttr> EmptyLikeCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, EmptyLikeFunc> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EmptyLike, EmptyLikeCpuKernelMod);
}  // namespace empty_like_cpu
}  // namespace kernel
}  // namespace mindspore
