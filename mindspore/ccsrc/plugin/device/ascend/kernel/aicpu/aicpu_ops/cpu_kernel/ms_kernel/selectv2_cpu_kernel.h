/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
#ifndef AICPU_KERNELS_NORMALIZED_SELECTV2_CPU_KERNEL_H
#define AICPU_KERNELS_NORMALIZED_SELECTV2_CPU_KERNEL_H

#include "cpu_ops_kernel.h"
#include "cpu_types.h"
#include "utils/kernel_util.h"

namespace aicpu {
struct SelectV2BCalcInfo {
  SelectV2BCalcInfo()
      : input_0(nullptr), input_1(nullptr), input_2(nullptr), output(nullptr) {}
  Tensor *input_0;
  Tensor *input_1;
  Tensor *input_2;
  Tensor *output;
  std::vector<int64_t> reshape_0;
  std::vector<int64_t> reshape_1;
  std::vector<int64_t> reshape_2;
  std::vector<int64_t> shape_out;
  std::vector<int64_t> bcast_0;
  std::vector<int64_t> bcast_1;
  std::vector<int64_t> bcast_2;
};
class Selectv2CpuKernel : public CpuKernel {
public:
  Selectv2CpuKernel() = default;
  ~Selectv2CpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;
  std::vector<int64_t> x_reshape_;
  std::vector<int64_t> y_reshape_;
  std::vector<int64_t> z_reshape_;
  std::vector<int64_t> shape_out_;
  std::vector<int64_t> x_bcast_;
  std::vector<int64_t> y_bcast_;
  std::vector<int64_t> z_bcast_;

private:
  KernelStatus Selectv2GenerateBcastInfo(const SelectV2BCalcInfo &calcInfo);
  void SelectV2GetBcastVec(SelectV2BCalcInfo &calInfo) const;
  KernelStatus Selectv2ParamCheck(const CpuKernelContext &ctx) const;
  KernelStatus SelectV2BcastCheck(const int64_t x, const int64_t y,
                                  const int64_t z) const;

  template <typename T>
  KernelStatus Selectv2BuildBcast(const CpuKernelContext &ctx);

  bool AlignedCheck(const SelectV2BCalcInfo &calcInfo) const;

  template <int32_t RANK, typename T>
  KernelStatus SelectV2CalculateWithAlignedCheck(SelectV2BCalcInfo &calcInfo);

  template <int32_t RANK, typename T, int32_t OPTION>
  KernelStatus SelectV2Calculate(SelectV2BCalcInfo &calcInfo);
  KernelStatus SelectV2BcastInfo(size_t max_size);
  enum Dim {
    SCALAR,
    ONE_DIM,
    TWO_DIM,
    THREE_DIM,
    FOUR_DIM,
    FIVE_DIM,
    SIX_DIM,
    SEVEN_DIM,
    EIGHT_DIM
  };
};
}  // namespace aicpu
#endif  // AICPU_KERNELS_NORMALIZED_SELECTV2_CPU_KERNEL_H