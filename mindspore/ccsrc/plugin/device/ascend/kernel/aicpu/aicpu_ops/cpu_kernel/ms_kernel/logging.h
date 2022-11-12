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

#ifndef AICPU_KERNELS_NORMALIZED_LOGGING_H_
#define AICPU_KERNELS_NORMALIZED_LOGGING_H_

#include <string>
#include "cpu_ops_kernel.h"
namespace aicpu {
class AssertCpuKernel : public CpuKernel {
 public:
  AssertCpuKernel() = default;
  ~AssertCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  std::string SummarizeValue(const Tensor &t, int64_t max_entries);
  template <typename T>
  std::string SummarizeArray(const int64_t limit, const int64_t num_elts,
                             const Tensor &t);
  template <typename T>
  void PrintOneDim(int dim_index, std::shared_ptr<TensorShape> shape,
                   int64_t limit, int shape_size, const T *data,
                   int64_t *data_index, std::string &result);
};
}

#endif  // AICPU_KERNELS_NORMALIZED_LOGGING_H_
