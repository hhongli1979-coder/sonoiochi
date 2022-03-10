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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_UNSORTED_SEGMENT_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_UNSORTED_SEGMENT_CPU_KERNEL_H_

#include <vector>
#include <memory>
#include <complex>
#include <unordered_map>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
class UnsortedSegmentCpuKernelMod : public NativeCpuKernelMod {
 public:
  UnsortedSegmentCpuKernelMod() = default;
  ~UnsortedSegmentCpuKernelMod() override = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  void InitComputeFunc();
  bool Sum(const T *input_addr, const S *indices_addr, const std::vector<kernel::AddressPtr> &outputs);
  bool Prod(const T *input_addr, const S *indices_addr, const std::vector<kernel::AddressPtr> &outputs);
  using TypeComputeFunc = std::function<bool(UnsortedSegmentCpuKernelMod *, const T *input_addr, const S *indices_addr,
                                             const std::vector<kernel::AddressPtr> &outputs)>;
  TypeComputeFunc compute_func_{nullptr};
  TypeId dtype_{kTypeUnknown};
  TypeId segment_ids_dtype_{kTypeUnknown};
  size_t unit_num_{1};
  size_t input_dim1_{1};
  size_t output_dim0_{1};
  size_t output_dim1_{1};
  size_t output_dim2_{1};
};

using complex64 = std::complex<float>;
using complex128 = std::complex<double>;

MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
  UnsortedSegmentCpuKernelMod, int8_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
  UnsortedSegmentCpuKernelMod, int16_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
  UnsortedSegmentCpuKernelMod, int32_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
  UnsortedSegmentCpuKernelMod, int64_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
  UnsortedSegmentCpuKernelMod, uint8_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
  UnsortedSegmentCpuKernelMod, uint16_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt32),
  UnsortedSegmentCpuKernelMod, uint32_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt64),
  UnsortedSegmentCpuKernelMod, uint64_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
  UnsortedSegmentCpuKernelMod, float16, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
  UnsortedSegmentCpuKernelMod, float, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
  UnsortedSegmentCpuKernelMod, double, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex64),
  UnsortedSegmentCpuKernelMod, complex64, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex128),
  UnsortedSegmentCpuKernelMod, complex128, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt8),
  UnsortedSegmentCpuKernelMod, int8_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt16),
  UnsortedSegmentCpuKernelMod, int16_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
  UnsortedSegmentCpuKernelMod, int32_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  UnsortedSegmentCpuKernelMod, int64_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt8),
  UnsortedSegmentCpuKernelMod, uint8_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt16),
  UnsortedSegmentCpuKernelMod, uint16_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt32),
  UnsortedSegmentCpuKernelMod, uint32_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt64),
  UnsortedSegmentCpuKernelMod, uint64_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat16),
  UnsortedSegmentCpuKernelMod, float16, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
  UnsortedSegmentCpuKernelMod, float, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat64),
  UnsortedSegmentCpuKernelMod, double, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex64),
  UnsortedSegmentCpuKernelMod, complex64, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentSum,
  KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex128),
  UnsortedSegmentCpuKernelMod, complex128, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
  UnsortedSegmentCpuKernelMod, int8_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
  UnsortedSegmentCpuKernelMod, int16_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
  UnsortedSegmentCpuKernelMod, int32_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
  UnsortedSegmentCpuKernelMod, int64_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
  UnsortedSegmentCpuKernelMod, uint8_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
  UnsortedSegmentCpuKernelMod, uint16_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt32),
  UnsortedSegmentCpuKernelMod, uint32_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt64),
  UnsortedSegmentCpuKernelMod, uint64_t, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
  UnsortedSegmentCpuKernelMod, float16, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
  UnsortedSegmentCpuKernelMod, float, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
  UnsortedSegmentCpuKernelMod, double, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex64),
  UnsortedSegmentCpuKernelMod, complex64, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex128),
  UnsortedSegmentCpuKernelMod, complex128, int32_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt8),
  UnsortedSegmentCpuKernelMod, int8_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt16),
  UnsortedSegmentCpuKernelMod, int16_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
  UnsortedSegmentCpuKernelMod, int32_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  UnsortedSegmentCpuKernelMod, int64_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt8),
  UnsortedSegmentCpuKernelMod, uint8_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt16),
  UnsortedSegmentCpuKernelMod, uint16_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt32),
  UnsortedSegmentCpuKernelMod, uint32_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt64),
  UnsortedSegmentCpuKernelMod, uint64_t, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat16),
  UnsortedSegmentCpuKernelMod, float16, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
  UnsortedSegmentCpuKernelMod, float, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat64),
  UnsortedSegmentCpuKernelMod, double, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex64),
  UnsortedSegmentCpuKernelMod, complex64, int64_t);
MS_REG_CPU_KERNEL_T_S(
  UnsortedSegmentProd,
  KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex128),
  UnsortedSegmentCpuKernelMod, complex128, int64_t);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_UNSORTED_SEGMENT_CPU_KERNEL_H_
