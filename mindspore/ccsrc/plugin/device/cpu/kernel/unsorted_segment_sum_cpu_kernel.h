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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_UNSORTED_SEGMENT_SUM_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_UNSORTED_SEGMENT_SUM_CPU_KERNEL_H_

#include <vector>
#include <complex>
#include <memory>
#include <unordered_map>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"
#include "nnacl/base/unsorted_segment_sum_base.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
class UnsortedSegmentSumCPUKernel : public NativeCpuKernelMod {
 public:
  UnsortedSegmentSumCPUKernel() = default;
  ~UnsortedSegmentSumCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs);
  bool BoolLaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs);

 private:
  TypeId dtype_{kTypeUnknown};
  TypeId segment_ids_dtype_{kTypeUnknown};
  size_t unit_num_{1};
  size_t input_dim1_{1};
  size_t output_dim0_{1};
  size_t output_dim1_{1};
};

using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeBool).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeBool),
  UnsortedSegmentSumCPUKernel, bool, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
  UnsortedSegmentSumCPUKernel, int8_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
  UnsortedSegmentSumCPUKernel, int16_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
  UnsortedSegmentSumCPUKernel, int32_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
  UnsortedSegmentSumCPUKernel, int64_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
  UnsortedSegmentSumCPUKernel, uint8_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
  UnsortedSegmentSumCPUKernel, uint16_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt32),
  UnsortedSegmentSumCPUKernel, uint32_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt64),
  UnsortedSegmentSumCPUKernel, uint64_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
  UnsortedSegmentSumCPUKernel, float16, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
  UnsortedSegmentSumCPUKernel, float, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
  UnsortedSegmentSumCPUKernel, double, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex64),
  UnsortedSegmentSumCPUKernel, complex64, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex128),
  UnsortedSegmentSumCPUKernel, complex128, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeBool).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeBool),
  UnsortedSegmentSumCPUKernel, bool, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt8),
  UnsortedSegmentSumCPUKernel, int8_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt16),
  UnsortedSegmentSumCPUKernel, int16_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
  UnsortedSegmentSumCPUKernel, int32_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  UnsortedSegmentSumCPUKernel, int64_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt8),
  UnsortedSegmentSumCPUKernel, uint8_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt16),
  UnsortedSegmentSumCPUKernel, uint16_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt32),
  UnsortedSegmentSumCPUKernel, uint32_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt64),
  UnsortedSegmentSumCPUKernel, uint64_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat16),
  UnsortedSegmentSumCPUKernel, float16, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
  UnsortedSegmentSumCPUKernel, float, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat64),
  UnsortedSegmentSumCPUKernel, double, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex64),
  UnsortedSegmentSumCPUKernel, complex64, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex128),
  UnsortedSegmentSumCPUKernel, complex128, int64_t);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_UNSORTED_SEGMENT_SUM_CPU_KERNEL_H_
