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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_FP32_ARITHMETIC_FP32_SERVER_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_FP32_ARITHMETIC_FP32_SERVER_H_
#if defined(SERVER_INFERENCE)
#include "src/runtime/kernel/cpu/fp32/arithmetic_fp32.h"
#include <vector>

namespace mindspore::kernel {
class ArithmeticCPUServerKernel : public ArithmeticCPUKernel {
 public:
  ArithmeticCPUServerKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                            const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : ArithmeticCPUKernel(parameter, inputs, outputs, ctx) {}
  ~ArithmeticCPUServerKernel() override = default;

 private:
  int DoArithmetic(int task_id) override;
  int DoExecute2DUnit(int64_t row_start, int64_t col_start, int64_t row_end, int64_t col_end, int task_id);
  int ChooseThreadCuttingStrategy() override;
  void ComputeOffset2D(int task_id);
  struct BlockBoundaryInfo2D {
    uint8_t *output{nullptr};
    int64_t outer_batch_begin{0};
    int64_t outer_batch_end{0};
    int64_t inner_batch_begin{0};
    int64_t inner_batch_end{0};
    int64_t size_begin{0};  // start-offset under the begin batch
    int64_t size_end{0};    // end-num under the ending batch
    int64_t offset_index{0};
    int64_t a_unit[C2NUM];
    int64_t b_unit[C2NUM];
    std::vector<int64_t> a_offset;
    std::vector<int64_t> b_offset;
  };
  bool call_2d_{false};  // indicate whether to do 2d-calculation.
  std::vector<BlockBoundaryInfo2D> block_boundary_infos_2d_;
};
}  // namespace mindspore::kernel
#endif
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_FP32_ARITHMETIC_FP32_SERVER_H_
