/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ONES_LIKE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ONES_LIKE_CPU_KERNEL_H_

#include <complex>
#include <vector>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
using float_complex = std::complex<float>;
using double_complex = std::complex<double>;

template <typename T>
class OnesLikeCPUKernel : public CPUKernel {
 public:
  OnesLikeCPUKernel() = default;
  ~OnesLikeCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> input_shape_;
  std::vector<size_t> output_shape_;
  uint64_t tensor_size_ = 1;
};

MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
                    OnesLikeCPUKernel, float16);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
                    OnesLikeCPUKernel, float);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
                    OnesLikeCPUKernel, double);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
                    OnesLikeCPUKernel, int8_t);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
                    OnesLikeCPUKernel, int16_t);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
                    OnesLikeCPUKernel, int32_t);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
                    OnesLikeCPUKernel, int64_t);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
                    OnesLikeCPUKernel, uint8_t);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
                    OnesLikeCPUKernel, uint16_t);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeBool),
                    OnesLikeCPUKernel, bool);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
                    OnesLikeCPUKernel, float_complex);
MS_REG_CPU_KERNEL_T(OnesLike, KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
                    OnesLikeCPUKernel, double_complex);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ONES_LIKE_CPU_KERNEL_H_
