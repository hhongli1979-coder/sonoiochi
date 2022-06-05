/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_GATHER_KERNEL_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_GATHER_KERNEL_H_

#include <vector>
#include "src/runtime/kernel/cpu/cpu_kernel.h"
#include "nnacl/gather_parameter.h"

namespace mindspore::kernel {
class GatherCPUKernel : public CPUKernel {
 public:
  GatherCPUKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                  const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : CPUKernel(parameter, inputs, outputs, ctx) {}
  ~GatherCPUKernel() override = default;

  int Prepare() override;
  int ReSize() override;
  int Run() override;

 private:
  int UpdateThreadNumProcess(int32_t kernel_type, int64_t per_unit_load_num, int64_t per_unit_store_num,
                             int64_t unit_num) override;
  int ChooseThreadCuttingStrategy();
  std::vector<GatherBlockBoundary> block_boundary_infos_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_GATHER_KERNEL_H_
