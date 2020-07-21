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
#include "src/backend/arm/fp32/where.h"
#include "schema/model_generated.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/where.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Where;

namespace mindspore::kernel {
namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
}  // namespace

int WhereCPUKernel::Init() { return RET_OK; }

int WhereCPUKernel::Run() {
  auto input = inputs_.at(0);
  auto input1 = inputs_.at(1);
  auto input2 = inputs_.at(2);
  auto input_data = reinterpret_cast<bool *>(input->Data());
  auto input_data1 = reinterpret_cast<float *>(input1->Data());
  auto input_data2 = reinterpret_cast<float *>(input2->Data());
  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());
  int num = input->ElementsNum();
  int num1 = input1->ElementsNum();
  int num2 = input2->ElementsNum();
  int nummax = num > num1 ? num : (num1 > num2 ? num1 : num2);
  if (((num != 1) && (num != nummax)) || ((num1 != 1) && (num1 != nummax)) || ((num2 != 1) && (num2 != nummax))) {
    MS_LOG(ERROR) << "The length of three inputs are not equal to 1 or length of output, which is unacceptable";
    return RET_ERROR;
  }
  if (nummax <= 0) {
    MS_LOG(ERROR) << "Error, inputs' length are zero !!!";
    return RET_ERROR;
  }
  Where(input_data, input_data1, input_data2, output_data, num, num1, num2, nummax);
  return RET_OK;
}

kernel::LiteKernel *CpuWhereFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "input opParameter is nullptr!";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) WhereCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new WhereCPUKernel fail!";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Where, CpuWhereFp32KernelCreator)
}  // namespace mindspore::kernel
