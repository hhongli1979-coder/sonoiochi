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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_SEGMENT_SUM_WITH_NUM_SGEMENTS_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_SEGMENT_SUM_WITH_NUM_SGEMENTS_CPU_KERNEL_H_

#include <functional>
#include <numeric>
#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class SparseSegmentSumWithNumSegmentsCPUKernel : public CPUKernel {
 public:
  SparseSegmentSumWithNumSegmentsCPUKernel() = default;
  ~SparseSegmentSumWithNumSegmentsCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

  template <typename T1, typename T2>
  void LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);

 private:
  void CheckParam(const CNodePtr &kernel_node);
  std::vector<size_t> x_shape;
  std::vector<size_t> segment_ids_shape;
  std::vector<size_t> y_shape;
  TypeId x_dtype{kTypeUnknown};
  TypeId indices_dtype{kTypeUnknown};
};

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt8)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt8),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt16)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt16),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt32),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt64),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt8)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeUInt8),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt16)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeUInt16),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat16)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeFloat16),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeFloat32),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat64)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeFloat64),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt8)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeInt8),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt16)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeInt16),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeInt32),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeInt64),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt8)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeUInt8),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt16)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeUInt16),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat16)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeFloat16),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeFloat32),
                  SparseSegmentSumWithNumSegmentsCPUKernel);

MS_REG_CPU_KERNEL(SparseSegmentSumWithNumSegments,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeFloat64),
                  SparseSegmentSumWithNumSegmentsCPUKernel);
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_SEGMENT_SUM_WITH_NUM_SGEMENTS_CPU_KERNEL_H_
