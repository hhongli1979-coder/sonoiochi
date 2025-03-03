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

#include "kernel/cpu/new_empty_cpu_kernel.h"
#include <algorithm>
#include "common/ms_factory.h"

namespace mindspore {
namespace kernel {
namespace new_empty_cpu {
namespace {
constexpr size_t kNewEmptyInputsNum = 4;
constexpr size_t kNewEmptyOutputsNum = 1;
}  // namespace

bool NewEmptyCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kNewEmptyInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kNewEmptyOutputsNum, kernel_name_);

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto pair = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!pair.first) {
    MS_LOG(ERROR) << "'" << kernel_name_ << "' does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[pair.second].second;
  return true;
}

template<typename T>
bool NewEmptyCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &,
                                         const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kNewEmptyInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kNewEmptyOutputsNum, kernel_name_);
  auto device_name_opt = inputs[kIndex3]->GetOptionalValueWithCheck<int64_t>();
  if (device_name_opt.has_value()) {
    auto device_name_enum = device_name_opt.value();
    if (device_name_enum != DEVICE_ASCEND && device_name_enum != DEVICE_NPU) {
      MS_LOG(EXCEPTION) << "NewEmpty kbk mode support ['Ascend', 'npu'] for device";
    }
  }
  return true;
}

// In Kernel, the type of mstype is kNumberTypeInt64;
#define NEW_EMPTY_CPU_REG(MS_I1, MS_I2, MS_O, T)               \
  KernelAttr()                                                 \
    .AddInputAttr(MS_I1)                                       \
    .AddInputAttr(kObjectTypeTuple, MS_I2)                     \
    .AddOptionalInputAttr(kNumberTypeInt64)                    \
    .AddOptionalInputAttr(kNumberTypeInt64)                    \
    .AddOutputAttr(MS_O),                                      \
    &NewEmptyCpuKernelMod::LaunchKernel<T>

std::vector<std::pair<KernelAttr, NewEmptyCpuKernelMod::NewEmptyFunc>> NewEmptyCpuKernelMod::func_list_ = {
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32,kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32,kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},

  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBool, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64,kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64,kNumberTypeFloat16, float16)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeFloat32, float)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeFloat64, double)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeBool, bool)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {NEW_EMPTY_CPU_REG(kNumberTypeBFloat16, kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)}};

std::vector<KernelAttr> NewEmptyCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, NewEmptyFunc> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, NewEmpty, NewEmptyCpuKernelMod);
}  // namespace new_empty_cpu
}  // namespace kernel
}  // namespace mindspore
