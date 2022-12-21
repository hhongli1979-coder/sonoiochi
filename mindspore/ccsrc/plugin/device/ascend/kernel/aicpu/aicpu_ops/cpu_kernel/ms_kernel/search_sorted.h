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
#ifndef AICPU_KERNELS_NORMALIZED_SEARCH_SORTED_H
#define AICPU_KERNELS_NORMALIZED_SEARCH_SORTED_H

#include <type_traits>
#include "cpu_ops_kernel.h"
#include "status.h"

namespace aicpu {

class SearchSortedKernel : public CpuKernel {
 public:
  ~SearchSortedKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  KernelStatus GetInputAndCheck(const CpuKernelContext &ctx);
  KernelStatus CheckShape();

  bool right_ = false;
  DataType sequence_dtype_ = DT_INT32;
  DataType values_dtype_ = DT_INT32;
  DataType output_dtype_ = DT_INT32;

  std::vector<int64_t> sequence_shape_;
  std::vector<int64_t> values_shape_;

  Tensor *sequence_t_ = nullptr;;
  Tensor *values_t_ = nullptr;;
  Tensor *output_t_ = nullptr;;
};
}  // namespace aicpu
#endif
