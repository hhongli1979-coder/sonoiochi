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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MAX_POOL3D_GRAD_WITH_ARGMAX_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MAX_POOL3D_GRAD_WITH_ARGMAX_CPU_KERNEL_H_
#include <functional>
#include <numeric>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename DATA_T, typename INDICES_T>
class MaxPool3DGradWithArgmaxCPUKernelMod : public NativeCpuKernelMod {
 public:
  MaxPool3DGradWithArgmaxCPUKernelMod() = default;
  ~MaxPool3DGradWithArgmaxCPUKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
              const std::vector<kernel::AddressPtr> &outputs) override;

  void OutPutInitKernel(DATA_T *output, size_t length);

  void MaxPool3DGradWithArgmaxSingleCompute(DATA_T *input_grad, INDICES_T *input_argmax, DATA_T *output_y, size_t iD,
                                            size_t iH, size_t iW, size_t oD, size_t oH, size_t oW, size_t kD,
                                            size_t kH, size_t kW, size_t sD, size_t sH, size_t sW, size_t pD,
                                            size_t pH, size_t pW, size_t dD, size_t dH, size_t dW);

 private:
  std::vector<size_t> x_shape;
  std::vector<size_t> y_shape;
  std::vector<size_t> grads_shape;
  std::vector<size_t> argmax_shape;
  std::vector<int64_t> ksizeList;
  std::vector<int64_t> stridesList;
  std::vector<int64_t> padsList;
  std::vector<int64_t> dilationList;
  size_t ksizeInt;
  size_t stridesInt;
  size_t padsInt;
  size_t dilationInt;
  TypeId x_dtype{kTypeUnknown};
  TypeId argmax_dtype{kTypeUnknown};
};

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeFloat16),
                      MaxPool3DGradWithArgmaxCPUKernelMod, float16, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeFloat32),
                      MaxPool3DGradWithArgmaxCPUKernelMod, float, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeFloat64),
                      MaxPool3DGradWithArgmaxCPUKernelMod, double, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt8)
                        .AddInputAttr(kNumberTypeInt8)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt8),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int8_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt16)
                        .AddInputAttr(kNumberTypeInt16)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt16),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int16_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt32),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int32_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeInt64),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int64_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt8)
                        .AddInputAttr(kNumberTypeUInt8)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeUInt8),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint8_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt16)
                        .AddInputAttr(kNumberTypeUInt16)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeUInt16),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint16_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt32)
                        .AddInputAttr(kNumberTypeUInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeUInt32),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint32_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt64)
                        .AddInputAttr(kNumberTypeUInt64)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddOutputAttr(kNumberTypeUInt64),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint64_t, int32_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat16),
                      MaxPool3DGradWithArgmaxCPUKernelMod, float16, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat32),
                      MaxPool3DGradWithArgmaxCPUKernelMod, float, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat64),
                      MaxPool3DGradWithArgmaxCPUKernelMod, double, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt8)
                        .AddInputAttr(kNumberTypeInt8)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt8),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int8_t, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt16)
                        .AddInputAttr(kNumberTypeInt16)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt16),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int16_t, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt32),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int32_t, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64),
                      MaxPool3DGradWithArgmaxCPUKernelMod, int64_t, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt8)
                        .AddInputAttr(kNumberTypeUInt8)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt8),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint8_t, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt16)
                        .AddInputAttr(kNumberTypeUInt16)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt16),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint16_t, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt32)
                        .AddInputAttr(kNumberTypeUInt32)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt32),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint32_t, int64_t);

MS_REG_CPU_KERNEL_T_S(MaxPool3DGradWithArgmax,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeUInt64)
                        .AddInputAttr(kNumberTypeUInt64)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt64),
                      MaxPool3DGradWithArgmaxCPUKernelMod, uint64_t, int64_t);
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MAX_POOL3D_WITH_ARGMAX_CPU_KERNEL_H_
