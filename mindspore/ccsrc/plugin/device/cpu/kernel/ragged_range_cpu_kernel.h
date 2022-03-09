/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_RAGGED_RANGE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_RAGGED_RANGE_CPU_KERNEL_H_
#include <functional>
#include <vector>
#include <memory>
#include <cmath>
#include <type_traits>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T, typename TSPLITS>
class RaggedRangeCPUKernel : public NativeCpuKernelMod {
 public:
  RaggedRangeCPUKernel() = default;
  ~RaggedRangeCPUKernel() override = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &workspace,
              const std::vector<kernel::AddressPtr> &outputs) override;
  TypeId inputs_type;
  bool broadcast_starts;
  bool broadcast_limits;
  bool broadcast_deltas;
  std::vector<int> in_sizes;
 private:
  bool RaggedRangeLaunch(const int nrows, const std::vector<kernel::AddressPtr> &inputs, bool broadcast_starts,
                         bool broadcast_limits, bool broadcast_deltas, const std::vector<kernel::AddressPtr> &outputs);
  TSPLITS RangeSize(T start, T limit, T delta);
};

MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddOutputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeFloat16),
                      RaggedRangeCPUKernel, float16, int32_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat16),
                      RaggedRangeCPUKernel, float16, int64_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddOutputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeFloat32),
                      RaggedRangeCPUKernel, float, int32_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat32),
                      RaggedRangeCPUKernel, float, int64_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddOutputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeFloat64),
                      RaggedRangeCPUKernel, double, int32_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat64),
                      RaggedRangeCPUKernel, double, int64_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt32),
                      RaggedRangeCPUKernel, int32_t, int32_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt32),
                      RaggedRangeCPUKernel, int32_t, int64_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt64),
                      RaggedRangeCPUKernel, int64_t, int32_t)
MS_REG_CPU_KERNEL_T_S(RaggedRange,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64),
                      RaggedRangeCPUKernel, int64_t, int64_t)
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_RAGGED_RANGE_CPU_KERNEL_H_
