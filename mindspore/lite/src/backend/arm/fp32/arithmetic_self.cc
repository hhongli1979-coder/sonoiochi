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

#include "schema/ms_generated.h"
#include "src/op_registry.h"
#include "src/backend/arm/fp32/arithmetic_self.h"
#include "src/op_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;

namespace mindspore::kernel {
int ArithmeticSelfCPUKernel::Init() {
  auto ret = InferShape();
  return ret;
}

int ArithmeticSelfCPUKernel::InferShape() {

  outputs_[0]->set_shape(inputs_[0]->shape());
  return 0;
}

int ArithmeticSelfCPUKernel::ReSize() { return 0; }

int ArithmeticSelfCPUKernel::Run() {
  auto input_data = reinterpret_cast<float *>(inputs_[0]->Data());
  auto output_data = reinterpret_cast<float *>(outputs_[0]->Data());
  auto element_num = outputs_[0]->ElementsNum();
  switch (arithmeticSelfParameter_->op_parameter.type) {
    case OpT_Abs:
      ElementAbs(input_data, output_data, element_num);
      break;
    case OpT_Cos:
      ElementCos(input_data, output_data, element_num);
      break;
    case OpT_Exp:
      ElementExp(input_data, output_data, element_num);
      break;
    case OpT_Log:
      ElementLog(input_data, output_data, element_num);
      break;
    case OpT_Square:
      ElementSquare(input_data, output_data, element_num);
      break;
    case OpT_Sqrt:
      ElementSqrt(input_data, output_data, element_num);
      break;
    case OpT_Rsqrt:
      ElementRsqrt(input_data, output_data, element_num);
      break;
    case OpT_Sin:
      ElementSin(input_data, output_data, element_num);
      break;
    case OpT_LogicalNot:
      ElementLogicalNot(input_data, output_data, element_num);
      break;
    default:
      std::cout << "********************************8ArithmeticSelfCPUKernel8" << std::endl;
      break;
  }
  return 0;
}

kernel::LiteKernel *CpuArithmeticSelfFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
                                                      const OpParameter *opParameter, const lite::Context *ctx,
                                                      const kernel::KernelDesc &desc) {

  MS_ASSERT(opParameter != nullptr);

  auto *kernel = new ArithmeticSelfCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
      //MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
      //             << ", type: " << lite::EnumNameOpT(opDef.attr_type());
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, OpT_Abs, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_Cos, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_Exp, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_Log, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_Square, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_Sqrt, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_Rsqrt, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_Sin, CpuArithmeticSelfFp32KernelCreator)
REG_OP(kCPU, OpT_LogicalNot, CpuArithmeticSelfFp32KernelCreator)
}//mindspore::kernel