/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.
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
#ifndef AICPU_KERNELS_NORMALIZED_SCATTERNDMIN_H_
#define AICPU_KERNELS_NORMALIZED_SCATTERNDMIN_H_

#include <memory>
#include <string>
#include <vector>
#include "cpu_ops_kernel.h"
#include "cpu_kernel_utils.h"
#include "kernel_log.h"
#include "securec.h"

namespace aicpu {
class ScatterNdMinCpuKernel : public CpuKernel {
 public:
  ScatterNdMinCpuKernel() = default;
  ~ScatterNdMinCpuKernel() override = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T, typename TI>
  uint32_t DoCompute(CpuKernelContext &ctx);
  template <typename TI>
  uint32_t CheckShapeAndData(const CpuKernelContext &ctx);
  template <typename T>
  uint32_t InitOutput(const CpuKernelContext &ctx);
};
}  // namespace aicpu
#endif
