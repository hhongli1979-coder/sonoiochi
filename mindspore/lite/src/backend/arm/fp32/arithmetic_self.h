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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARITHMETIC_SELF_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARITHMETIC_SELF_H_

#include <vector>
#include "src/lite_kernel.h"
#include "src/backend/arm/opclib/arithmetic_self.h"
#include "schema/ms_generated.h"
#include "ir/anf.h"

using mindspore::lite::OpT_Abs;
using mindspore::lite::OpT_Cos;
using mindspore::lite::OpT_Exp;
using mindspore::lite::OpT_Log;
using mindspore::lite::OpT_Square;
using mindspore::lite::OpT_Sqrt;
using mindspore::lite::OpT_Rsqrt;
using mindspore::lite::OpT_Sin;
using mindspore::lite::OpT_LogicalNot;


namespace mindspore::kernel {
class ArithmeticSelfCPUKernel : public LiteKernelMod {
  typedef void (*ArithmeticSelfRun)(float *input, float *output, int element_size);
  //typedef void (*ArithmeticSelfBroadcastRun)(float *input, float *tile_input,
  //                                      float *output, int element_size, ArithmeticSelfParameter *param);

 public:
  explicit ArithmeticSelfCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                                   const std::vector<tensor::Tensor *> &outputs)
      : LiteKernelMod(parameter, inputs, outputs) {
    switch (parameter->type) {
      case OpT_Abs:
        arithmeticSelf_run_ = ElementAbs;
        break;
      case OpT_Cos:
        arithmeticSelf_run_ = ElementCos;
        break;
      case OpT_Exp:
        arithmeticSelf_run_ = ElementExp;
        break;
      case OpT_Log:
        arithmeticSelf_run_ = ElementLog;
        break;
      case OpT_Square:
        arithmeticSelf_run_ = ElementSquare;
        break;
      case OpT_Sqrt:
        arithmeticSelf_run_ = ElementSqrt;
        break;
      case OpT_Rsqrt:
        arithmeticSelf_run_ = ElementRsqrt;
        break;
      case OpT_Sin:
        arithmeticSelf_run_ = ElementSin;
        break;
      case OpT_LogicalNot:
        arithmeticSelf_run_ = ElementLogicalNot;
        break;
      default:
        break;
    }
    arithmeticSelfParameter_ = (ArithmeticSelfParameter *)parameter;
  }
  ~ArithmeticSelfCPUKernel() override{};
  void InitKernel(const CNodePtr &kernel_node, MsContext ctx);

  int Init() override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  ArithmeticSelfParameter *arithmeticSelfParameter_;
  ArithmeticSelfRun arithmeticSelf_run_;
};
}  // namespace mindspore::kernel


#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARITHMETIC_SELF_H_
