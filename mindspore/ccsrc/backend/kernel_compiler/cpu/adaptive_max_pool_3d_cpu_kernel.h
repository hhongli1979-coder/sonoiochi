/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVE_MAX_POOL_3D_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVE_MAX_POOL_3D_CPU_KERNEL_H_
#include <vector>
#include <memory>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class AdaptiveMaxPool3dCpuKernelMod : public NativeCpuKernelMod {
 public:
  AdaptiveMaxPool3dCpuKernelMod() = default;
  ~AdaptiveMaxPool3dCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  int64_t ComputeStride(const std::vector<size_t> &shape, size_t index);
  template <typename T>
  void AdaptiveMaxPool3dCompute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
  template <typename T>
  void ComputeKernel(T *input_data, T *output_data, int32_t *indices_data, int64_t start_T, int64_t end_T);
  std::vector<size_t> input_shape;
  std::vector<size_t> output_size_shape;
  std::vector<size_t> output_shape;
  const size_t dimB = 0;
  const size_t dimD = 1;
  const size_t dimT = 2;
  const size_t dimH = 3;
  const size_t dimW = 4;
  const size_t kInputNum = 2;
  const size_t kOutputNum = 2;
  int64_t size_B;
  int64_t size_D;
  int64_t input_size_T;
  int64_t input_size_H;
  int64_t input_size_W;
  int64_t input_stride_B;
  int64_t input_stride_D;
  int64_t input_stride_T;
  int64_t input_stride_H;
  int64_t input_stride_W;
  int64_t output_size_T;
  int64_t output_size_H;
  int64_t output_size_W;
  size_t input_num_dims;
  TypeId dtype;
  CNodeWeakPtr node_wpt_;
};
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt8)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt8)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt16)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt16)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeInt64)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeInt64)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt8)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeUInt8)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt16)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeUInt16)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeUInt32)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeUInt64)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeUInt64)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat16)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeFloat16)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
MS_REG_CPU_KERNEL(AdaptiveMaxPool3d,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeFloat64)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddOutputAttr(kNumberTypeFloat64)
                    .AddOutputAttr(kNumberTypeInt32),
                  AdaptiveMaxPool3dCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
#endif
