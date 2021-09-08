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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_H_
#include <vector>
#include <memory>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T1, typename T2>
class AdaptiveMaxPool3dGradCpuKernelMod : public NativeCpuKernelMod {
 public:
  AdaptiveMaxPool3dGradCpuKernelMod() = default;
  ~AdaptiveMaxPool3dGradCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> input_grad_shape;
  std::vector<size_t> input_x_shape;
  std::vector<size_t> input_argmax_shape;
  std::vector<size_t> output_shape;
  TypeId input_grad_dtype;
  TypeId input_x_dtype;
  TypeId input_argmax_dtype;
  TypeId output_dtype;
  const size_t kInputNum = 3;
  const size_t kOutputNum = 1;
};

#define GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(N_DTYPE1, DTYPE1, N_DTYPE2, DTYPE2)                     \
  MS_REG_CPU_KERNEL_T_S(                                                                                               \
    AdaptiveMaxPool3dGrad,                                                                                             \
    KernelAttr().AddInputAttr(N_DTYPE1).AddInputAttr(N_DTYPE2).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE1), \
    AdaptiveMaxPool3dGradCpuKernelMod, DTYPE1, DTYPE2);

GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float, kNumberTypeFloat64, double)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeInt8, int8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeInt16, int16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeInt32, int32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeInt64, int64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeUInt8, uint8_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeUInt16, uint16_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeUInt32, uint32_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeUInt64, uint64_t)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeFloat16, float16)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeFloat32, float)
GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double, kNumberTypeFloat64, double)
}  // namespace kernel
}  // namespace mindspore
#endif
