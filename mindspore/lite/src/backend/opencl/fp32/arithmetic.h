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

#ifndef MINDSPORE_LITE_SRC_BACKEND_OPENCL_FP32_ARITHMETIC_H_
#define MINDSPORE_LITE_SRC_BACKEND_OPENCL_FP32_ARITHMETIC_H_

#include <vector>
#include "src/lite_kernel.h"
#include "src/backend/arm/opclib/arithmetic.h"
#include "schema/anf_ir_generated.h"
#include "ir/anf.h"
#include "src/runtime/opencl/opencl_runtime.h"

using mindspore::schema::PrimitiveType_Add;
using mindspore::schema::PrimitiveType_Mul;
using mindspore::schema::PrimitiveType_Sub;

namespace mindspore::kernel {

class ArithmeticOpenCLKernel : public LiteKernel {
 public:
  explicit ArithmeticOpenCLKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                                  const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
#if 0
    switch (parameter->type) {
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
          std::cout << "********************************8ArithmeticOpenCLKernel8" << std::endl;
        break;
    }
#endif
    arithmeticParameter_ = (ArithmeticParameter *)parameter;
  };
  ~ArithmeticOpenCLKernel() override{};
  void InitKernel(const CNodePtr &kernel_node);

  int Init() override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  ArithmeticParameter *arithmeticParameter_;
  cl::Kernel kernel_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_OPENCL_FP32_ARITHMETIC_H_
