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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CONV2D_COMMON_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CONV2D_COMMON_KERNEL_H_

#include <vector>
#include <memory>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/nnacl/conv_parameter.h"
#include "backend/kernel_compiler/cpu/nnacl/matmul_parameter.h"

namespace mindspore {
namespace kernel {
class Conv2DCommonKernel : public CPUKernel {
 public:
  Conv2DCommonKernel(ConvParameter *conv_param): conv_param_(conv_param) {}
  ~Conv2DCommonKernel() override;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  void InitTempData();
  void CopyWeightData(const float *weight);
  int RunImpl(const float *input, float *output, int task_id);
  void ParallelRun(const float *input, float *output);

  ConvParameter *conv_param_{nullptr};
  bool pre_trans_input_{false};
  bool multi_thread_by_hw_{false};
  int thread_count_{0};
  int thread_stride_{0};
  int oc_black_{0};
  int row_tile_{0};
  int col_tile_{0};
  float *packed_weight_{nullptr};
  float *packed_input_{nullptr};
  float *col_major_input_{nullptr};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CONV2D_COMMON_KERNEL_H_
