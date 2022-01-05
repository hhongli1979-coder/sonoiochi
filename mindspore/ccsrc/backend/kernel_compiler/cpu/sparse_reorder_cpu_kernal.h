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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_REORDER_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_REORDER_CPU_KERNEL_H_

#include <memory>
#include <unordered_map>
#include <vector>
#include <complex>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {

using float_complex = std::complex<float>;
using double_complex = std::complex<double>;

template <typename I,typename T>
struct SparseGradient {
  T *value_{nullptr};
  I *indices_{nullptr};
  int64_t dims_size_{0};
  bool operator()(const int64_t x, const int64_t y) const {
    bool value = false;
    for (auto di = 0; di < dims_size_; ++di) {
      if (indices_[x * dims_size_ + di] < indices_[y * dims_size_ + di]) {
        value = true;
        break;
      }
      if (indices_[x * dims_size_ + di] > indices_[y * dims_size_ + di]) break;
    }
    return value;
  }
};
template <typename I, typename T>
class SparseReorderCPUKernel : public CPUKernel {
 public:
  SparseReorderCPUKernel() = default;
  ~SparseReorderCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  

//   static bool cmp(const int64_t x, const int64_t y);

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> indices_shape_;
  SparseGradient<I,T> sparse_tensor_;
};

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeBool)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeBool),
                      SparseReorderCPUKernel, int64_t, bool);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt8)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt8),
                      SparseReorderCPUKernel, int64_t, int8_t);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt16)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt16),
                      SparseReorderCPUKernel, int64_t, int16_t);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt32),
                      SparseReorderCPUKernel, int64_t, int32_t);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64),
                      SparseReorderCPUKernel, int64_t, int64_t);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeUInt8)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt8),
                      SparseReorderCPUKernel, int64_t, uint8_t);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeUInt16)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt16),
                      SparseReorderCPUKernel, int64_t, uint16_t);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat16),
                      SparseReorderCPUKernel, int64_t, float16);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat32),
                      SparseReorderCPUKernel, int64_t, float);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat64),
                      SparseReorderCPUKernel, int64_t, double);

MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeComplex64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeComplex64),
                      SparseReorderCPUKernel, int64_t, float_complex);
                      
MS_REG_CPU_KERNEL_T_S(SparseReorder,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeComplex128)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeComplex128),
                      SparseReorderCPUKernel, int64_t, double_complex);

}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_REORDER_CPU_KERNEL_H_
