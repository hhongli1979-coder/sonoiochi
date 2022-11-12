/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2021. All rights reserved.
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

#ifndef AICPU_KERNELS_NORMALIZED_ADDCDIV_H
#define AICPU_KERNELS_NORMALIZED_ADDCDIV_H

#include "bcast.h"
#include "cpu_ops_kernel.h"

namespace aicpu {
struct CalcInfo {
  CalcInfo()
      : isNeedBcast(0),
        bcast(nullptr),
        elements_nums(0),
        type(BcastShapeType::SAME_SHAPE) {}
  bool isNeedBcast;
  Bcast *bcast;
  int64_t elements_nums;
  BcastShapeType type;
};
class AddcdivCpuKernel : public CpuKernel {
 public:
  AddcdivCpuKernel() = default;
  ~AddcdivCpuKernel() override = default;

 protected:
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  uint32_t AddcdivParamCheck(CpuKernelContext &ctx);

  template <typename T>
  void SpecialCompute(BcastShapeType type, int64_t start, int64_t end,
                      CpuKernelContext &ctx, CalcInfo &div_info);

  template <typename T>
  void AddBcastCompute(Bcast &add_bcast, int64_t start, int64_t end,
                       CpuKernelContext &ctx, CalcInfo &div_info);

  template <typename T>
  uint32_t NoBcastCompute(CpuKernelContext &ctx, CalcInfo &div_info);

  template <typename T>
  uint32_t BcastCompute(CpuKernelContext &ctx, Bcast &bcast,
                        CalcInfo &div_info);

  template <typename T>
  uint32_t AddcdivCompute(CpuKernelContext &ctx);
};
}  // namespace aicpu
#endif