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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_ARITHMETIC_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_ARITHMETIC_H_

#include <vector>
#include "src/lite_kernel.h"
#include "src/runtime/kernel/arm/nnacl/fp16/arithmetic_fp16.h"
#include "src/runtime/kernel/arm/nnacl/arithmetic_common.h"
#include "schema/model_generated.h"

using mindspore::schema::PrimitiveType_Add;
using mindspore::schema::PrimitiveType_Div;
using mindspore::schema::PrimitiveType_Equal;
using mindspore::schema::PrimitiveType_FloorDiv;
using mindspore::schema::PrimitiveType_FloorMod;
using mindspore::schema::PrimitiveType_Greater;
using mindspore::schema::PrimitiveType_GreaterEqual;
using mindspore::schema::PrimitiveType_Less;
using mindspore::schema::PrimitiveType_LessEqual;
using mindspore::schema::PrimitiveType_LogicalAnd;
using mindspore::schema::PrimitiveType_LogicalOr;
using mindspore::schema::PrimitiveType_Maximum;
using mindspore::schema::PrimitiveType_Minimum;
using mindspore::schema::PrimitiveType_Mul;
using mindspore::schema::PrimitiveType_NotEqual;
using mindspore::schema::PrimitiveType_SquaredDifference;
using mindspore::schema::PrimitiveType_Sub;

namespace mindspore::kernel {
class ArithmeticFp16CPUKernel : public LiteKernel {
  typedef int (*ArithmeticRun)(float *input0, float *input1, float *output, int element_size);
  typedef int (*ArithmeticBroadcastRun)(float *input0, float *input1, float *tile_input0, float *tile_input1,
                                        float *output, int element_size, ArithmeticParameter *param);

 public:
  ArithmeticFp16CPUKernel(OpParameter *parameter, const std::vector<lite::tensor::Tensor *> &inputs,
                          const std::vector<lite::tensor::Tensor *> &outputs, const lite::Context *ctx,
                          const lite::Primitive *primitive)
      : LiteKernel(parameter, inputs, outputs, ctx, primitive), thread_count_(ctx->thread_num_) {
    arithmeticParameter_ = reinterpret_cast<ArithmeticParameter *>(parameter);
    switch (parameter->type_) {
      case PrimitiveType_Mul:
        switch (arithmeticParameter_->activation_type_) {
          case schema::ActivationType_RELU:
            arithmetic_run_ = ElementMulReluFp16;
            break;
          case schema::ActivationType_RELU6:
            arithmetic_run_ = ElementMulRelu6Fp16;
            break;
          default:
            arithmetic_run_ = ElementMulFp16;
            break;
        }
        break;
      case PrimitiveType_Add:
        switch (arithmeticParameter_->activation_type_) {
          case schema::ActivationType_RELU:
            arithmetic_run_ = ElementAddReluFp16;
            break;
          case schema::ActivationType_RELU6:
            arithmetic_run_ = ElementAddRelu6Fp16;
            break;
          default:
            arithmetic_run_ = ElementAddFp16;
            break;
        }
        break;
      case PrimitiveType_Sub:
        switch (arithmeticParameter_->activation_type_) {
          case schema::ActivationType_RELU:
            arithmetic_run_ = ElementSubReluFp16;
            break;
          case schema::ActivationType_RELU6:
            arithmetic_run_ = ElementSubRelu6Fp16;
            break;
          default:
            arithmetic_run_ = ElementSubFp16;
            break;
        }
        break;
      case PrimitiveType_Div:
        switch (arithmeticParameter_->activation_type_) {
          case schema::ActivationType_RELU:
            arithmetic_run_ = ElementDivReluFp16;
            break;
          case schema::ActivationType_RELU6:
            arithmetic_run_ = ElementDivRelu6Fp16;
            break;
          default:
            arithmetic_run_ = ElementDivFp16;
            break;
        }
        break;
      case PrimitiveType_LogicalAnd:
        arithmetic_run_ = ElementLogicalAndFp16;
        arithmetic_broadcast_run_ = BroadcastLogicalAndFp16;
        break;
      case PrimitiveType_LogicalOr:
        arithmetic_run_ = ElementLogicalOrFp16;
        arithmetic_broadcast_run_ = BroadcastLogicalOrFp16;
        break;
      case PrimitiveType_Maximum:
        arithmetic_run_ = ElementMaximumFp16;
        arithmetic_broadcast_run_ = BroadcastMaximumFp16;
        break;
      case PrimitiveType_Minimum:
        arithmetic_run_ = ElementMinimumFp16;
        arithmetic_broadcast_run_ = BroadcastMinimumFp16;
        break;
      case PrimitiveType_FloorDiv:
        arithmetic_run_ = ElementFloorDivFp16;
        arithmetic_broadcast_run_ = BroadcastFloorDivFp16;
        break;
      case PrimitiveType_FloorMod:
        arithmetic_run_ = ElementFloorModFp16;
        arithmetic_broadcast_run_ = BroadcastFloorModFp16;
        break;
      case PrimitiveType_Equal:
        arithmetic_run_ = ElementEqualFp16;
        arithmetic_broadcast_run_ = BroadcastEqualFp16;
        break;
      case PrimitiveType_NotEqual:
        arithmetic_run_ = ElementNotEqualFp16;
        arithmetic_broadcast_run_ = BroadcastNotEqualFp16;
        break;
      case PrimitiveType_Less:
        arithmetic_run_ = ElementLessFp16;
        arithmetic_broadcast_run_ = BroadcastLessFp16;
        break;
      case PrimitiveType_LessEqual:
        arithmetic_run_ = ElementLessEqualFp16;
        arithmetic_broadcast_run_ = BroadcastLessEqualFp16;
        break;
      case PrimitiveType_Greater:
        arithmetic_run_ = ElementGreaterFp16;
        arithmetic_broadcast_run_ = BroadcastGreaterFp16;
        break;
      case PrimitiveType_GreaterEqual:
        arithmetic_run_ = ElementGreaterEqualFp16;
        arithmetic_broadcast_run_ = BroadcastGreaterEqualFp16;
        break;
      case PrimitiveType_SquaredDifference:
        arithmetic_run_ = ElementSquaredDifferenceFp16;
        arithmetic_broadcast_run_ = BroadcastSquaredDifferenceFp16;
        break;
      default:
        MS_LOG(ERROR) << "Error Operator type " << parameter->type_;
        arithmetic_run_ = nullptr;
        arithmetic_broadcast_run_ = nullptr;
        break;
    }
  }
  ~ArithmeticFp16CPUKernel() override;

  int Init() override;
  int ReSize() override;
  int Run() override;
  int DoArithmetic(int task_id);

 private:
  int thread_count_;
  float *tile_data0_ = nullptr;
  float *tile_data1_ = nullptr;
  ArithmeticParameter *arithmeticParameter_;
  ArithmeticRun arithmetic_run_;
  ArithmeticBroadcastRun arithmetic_broadcast_run_;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_ARITHMETIC_H_
