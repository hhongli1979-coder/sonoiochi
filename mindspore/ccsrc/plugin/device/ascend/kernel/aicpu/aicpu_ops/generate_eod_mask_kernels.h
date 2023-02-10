/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef AICPU_OPS_AICPU_GENERATEEODMASK_KERNELS_H_
#define AICPU_OPS_AICPU_GENERATEEODMASK_KERNELS_H_

#include <vector>
#include "common/kernel_base.h"

namespace aicpu {
class GenerateEodMaskKernel : public KernelBase {
 public:
  GenerateEodMaskKernel() : KernelBase("GenerateEodMaskKernel") {}
  ~GenerateEodMaskKernel() = default;

 protected:
  uint32_t ParseKernelParam() override;
  uint32_t DoCompute() override;

  template <typename T>
  uint32_t GenerateEodMaskTask();

  std::vector<int64_t> input_shape_;
  std::vector<int64_t> position_id_shape_;
  std::vector<int64_t> output_shape_;
  int64_t batch_size_;
  int64_t seq_length_;

  aicpuops::DataType input_type_{aicpuops::DataType::MS_UNKNOWN};
  aicpuops::DataType position_id_type_{aicpuops::DataType::MS_UNKNOWN};
};
}  // namespace aicpu
#endif  // AICPU_OPS_AICPU_GENERATEEODMASK_KERNELS_H_
