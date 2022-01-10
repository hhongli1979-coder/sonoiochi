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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MATRIX_SET_DIAG_V3_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MATRIX_SET_DIAG_V3_CPU_KERNEL_H_

#include <vector>
#include <iostream>
#include <string>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T>
class MatrixSetDiagV3CPUKernel : public CPUKernel {
 public:
  MatrixSetDiagV3CPUKernel() = default;
  ~MatrixSetDiagV3CPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  bool DoLaunch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
  void singleCal(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);

  std::vector<size_t> diagonal_shape;
  std::vector<size_t> k_shape;
  std::vector<size_t> x_shape;
  TypeId input_dtype;
  std::string align;
  size_t input_columns = 1;
  size_t input_rows = 1;
  size_t diagonal_columns = 1;
  size_t diagonal_rows = 1;
  size_t k_len = 0;
  int64_t k_lower = 0;
  int64_t k_upper = 0;
  const int64_t zero = 0;
  int64_t max_diag_len = 0;
};

MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeInt8)
                      .AddInputAttr(kNumberTypeInt8)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeInt8),
                    MatrixSetDiagV3CPUKernel, int8_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeInt16)
                      .AddInputAttr(kNumberTypeInt16)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeInt16),
                    MatrixSetDiagV3CPUKernel, int16_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeInt32)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeInt32),
                    MatrixSetDiagV3CPUKernel, int32_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeInt64)
                      .AddInputAttr(kNumberTypeInt64)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeInt64),
                    MatrixSetDiagV3CPUKernel, int64_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeUInt8)
                      .AddInputAttr(kNumberTypeUInt8)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeUInt8),
                    MatrixSetDiagV3CPUKernel, uint8_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeUInt16)
                      .AddInputAttr(kNumberTypeUInt16)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeUInt16),
                    MatrixSetDiagV3CPUKernel, uint16_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeUInt32)
                      .AddInputAttr(kNumberTypeUInt32)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeUInt32),
                    MatrixSetDiagV3CPUKernel, uint32_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeUInt64)
                      .AddInputAttr(kNumberTypeUInt64)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeUInt64),
                    MatrixSetDiagV3CPUKernel, uint64_t);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeFloat16)
                      .AddInputAttr(kNumberTypeFloat16)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeFloat16),
                    MatrixSetDiagV3CPUKernel, float16);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeFloat32)
                      .AddInputAttr(kNumberTypeFloat32)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeFloat32),
                    MatrixSetDiagV3CPUKernel, float);
MS_REG_CPU_KERNEL_T(MatrixSetDiagV3,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeFloat64)
                      .AddInputAttr(kNumberTypeFloat64)
                      .AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeFloat64),
                    MatrixSetDiagV3CPUKernel, double);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MATRIX_SET_DIAG_V3_CPU_KERNEL_H_
