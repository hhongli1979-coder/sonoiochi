/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ARITHMETIC_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ARITHMETIC_H_

#include <vector>
#include "kernel/cpu/arm/lite_kernel.h"
#include "kernel/cpu/arm/opclib/arithmetic.h"
#include "ir/anf.h"

namespace mindspore::kernel {
class MulCPUKernel : public LiteKernelMod {
  typedef void (*ArithmeticRun)(float *input0, float *input1, float *output, size_t element_size);
  typedef void (*ArithmeticBroadcastRun)(float *input0, float *input1, float *tile_input0, float *tile_input1,
                                         float *output, size_t element_size, ArithmeticParameter *param);

 public:
  explicit MulCPUKernel(const lite::OpDef &opDef, ArithmeticParameter *parameter) : LiteKernelMod(parameter) {
    switch (parameter->op_parameter.type) {
      case OpT_Mul:
        arithmetic_run_ = ElementMul;
        arithmetic_broadcast_run_ = BroadcastMul;
        break;
      case OpT_Add:
        arithmetic_run_ = ElementAdd;
        arithmetic_broadcast_run_ = BroadcastAdd;
        break;
      case OpT_Sub:
        arithmetic_run_ = ElementSub;
        arithmetic_broadcast_run_ = BroadcastSub;
        break;
      default:
        break;
    }
  }
  ~MulCPUKernel() override{};
  void InitKernel(const CNodePtr &kernel_node, MsContext ctx);

  int Init(const std::vector<const tensor::Tensor *> &inputs,
           const std::vector<const tensor::Tensor *> &outputs) override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  ArithmeticParameter *parameter;
  ArithmeticRun arithmetic_run_;
  ArithmeticBroadcastRun arithmetic_broadcast_run_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ARITHMETIC_H_
