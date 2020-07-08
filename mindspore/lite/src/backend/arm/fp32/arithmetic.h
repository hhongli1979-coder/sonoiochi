/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARITHMETIC_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARITHMETIC_H_

#include <vector>
#include "src/lite_kernel.h"
#include "src/backend/arm/opclib/arithmetic.h"
#include "schema/anf_ir_generated.h"
#include "ir/anf.h"

using mindspore::schema::PrimitiveType_Add;
using mindspore::schema::PrimitiveType_Mul;
using mindspore::schema::PrimitiveType_Sub;

namespace mindspore::kernel {
class ArithmeticCPUKernel : public LiteKernel {
  typedef void (*ArithmeticRun)(float *input0, float *input1, float *output, int element_size);
  typedef void (*ArithmeticBroadcastRun)(float *input0, float *input1, float *tile_input0, float *tile_input1,
                                         float *output, int element_size, ArithmeticParameter *param);

 public:
  explicit ArithmeticCPUKernel(schema::Primitive *primitive, const std::vector<tensor::Tensor *> &inputs,
                               const std::vector<tensor::Tensor *> &outputs)
<<<<<<< HEAD
      : LiteKernel(parameter, inputs, outputs){
          //    switch (parameter->type) {
          //      case PrimitiveType_Mul:
          //        arithmetic_run_ = ElementMul;
          //        arithmetic_broadcast_run_ = BroadcastMul;
          //        break;
          //      case PrimitiveType_Add:
          //        arithmetic_run_ = ElementAdd;
          //        arithmetic_broadcast_run_ = BroadcastAdd;
          //        break;
          //      case PrimitiveType_Sub:
=======
      : LiteKernel(primitive, inputs, outputs){
          //    switch (parameter->type) {
          //      case OpT_Mul:
          //        arithmetic_run_ = ElementMul;
          //        arithmetic_broadcast_run_ = BroadcastMul;
          //        break;
          //      case OpT_Add:
          //        arithmetic_run_ = ElementAdd;
          //        arithmetic_broadcast_run_ = BroadcastAdd;
          //        break;
          //      case OpT_Sub:
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
          //        arithmetic_run_ = ElementSub;
          //        arithmetic_broadcast_run_ = BroadcastSub;
          //        break;
          //      default:
          //          std::cout << "********************************8ArithmeticCPUKernel8" << std::endl;
          //        break;
          //    }
          //    arithmeticParameter_ = (ArithmeticParameter *)parameter;
        };
  ~ArithmeticCPUKernel() override{};
  void InitKernel(const CNodePtr &kernel_node);

  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  int Init();

 private:
  ArithmeticParameter *arithmeticParameter_;
  ArithmeticRun arithmetic_run_;
  ArithmeticBroadcastRun arithmetic_broadcast_run_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARITHMETIC_H_
