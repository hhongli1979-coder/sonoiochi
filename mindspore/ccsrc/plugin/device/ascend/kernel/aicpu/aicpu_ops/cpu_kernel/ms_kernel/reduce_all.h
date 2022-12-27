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
#ifndef AICPU_KERNELS_NORMALIZED_REDUCE_ALL_H
#define AICPU_KERNELS_NORMALIZED_REDUCE_ALL_H
#include "cpu_ops_kernel.h"
#include "cpu_types.h"
#include <map>


namespace aicpu {
class ReduceAllCpuKernel : public CpuKernel {
public:
  ReduceAllCpuKernel() = default;
  ~ReduceAllCpuKernel() override = default;

  uint32_t Compute(CpuKernelContext &ctx) override;

private:
  template <typename T, typename T2>
  uint32_t ReduceAllCompute(const CpuKernelContext &ctx);

  uint32_t GenDataNoAxis(const CpuKernelContext &ctx) const;

  template <typename T>
  uint32_t AxisCal(T axis, const std::vector<int64_t> &dataDims,
                   int64_t &headDim, int64_t &endDim) const;

  template <typename T, typename T2>
  uint32_t ReduceAllOneAxes(const T *inputData, std::vector<int64_t> &inputDims,
                            T *outputData, const int64_t &outputNum,
                            std::vector<T2> &axes);

  template <typename T>
  std::vector<int64_t> GetOutputShape(const std::vector<int64_t> &inputShape,
                                  const T &axis);

  template <typename T>
  uint32_t AxesRankCheckAndReverse(const CpuKernelContext &ctx,
                                   const T *axisData,
                                   const int64_t &axesNum,
                                   std::map<T, int64_t> &axisMap,
                                   int32_t &rank);

  uint32_t ReduceAllCheck(const CpuKernelContext &ctx) const;

  bool keepDims_ = false;
  size_t axesIdx_ = 0;
};
}  // namespace aicpu
#endif  // AICPU_KERNELS_NORMALIZED_REDUCE_ALL_H