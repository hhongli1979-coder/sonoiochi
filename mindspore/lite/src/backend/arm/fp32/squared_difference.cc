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

#include "src/backend/arm/fp32/squared_difference.h"
#include "src/backend/arm/opclib/arithmetic_self.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_SquaredDifference;

namespace mindspore::kernel {

int SquaredDifferenceCPUKernel::ReSize() { return 0; }

SquaredDifferenceCPUKernel::~SquaredDifferenceCPUKernel() {
  delete sub_kernel_;
  free(sub_param_);
}

int SquaredDifferenceCPUKernel::Init() {
  //   init Sub kernel
  sub_param_ = (ArithmeticParameter *)malloc(sizeof(ArithmeticParameter));
  sub_param_->op_parameter.type = schema::PrimitiveType_Sub;
  kernel::KernelKey desc_sub = {kernel::OP_ARCH::kCPU, schema::PrimitiveType_Sub};
  auto creator_sub = lite::KernelRegistry::GetInstance()->GetOpCreator(desc_sub);
  if (creator_sub == nullptr) {
    MS_LOG(ERROR) << "Create sub kernel in SquaredDifference fails.";
    return -1;
  }
  sub_kernel_ = creator_sub(inputs_, outputs_, (OpParameter *)sub_param_, nullptr, desc_sub);
  if (sub_kernel_ == nullptr) {
    MS_LOG(ERROR) << "Create sub kernel in SquaredDifference fails.";
    return -1;
  }
  return 0;
}

int SquaredDifferenceCPUKernel::Run() {
  int ret;
  // do sub
  ret = sub_kernel_->Run();
  if (ret != 0) {
    MS_LOG(ERROR) << "Sub fails in SquaredDifference";
    return -1;
  }

  // do elementwise-square
  ret = ElementSquare(reinterpret_cast<float *>(outputs_.front()->Data()),
                      reinterpret_cast<float *>(outputs_.front()->Data()), outputs_.front()->Size());
  if (ret != 0) {
    MS_LOG(ERROR) << "ElementSquare fails in SquaredDifference";
    return -1;
  }
  return 0;
}

kernel::LiteKernel *CpuSquaredDifferenceFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                          const std::vector<tensor::Tensor *> &outputs,
                                                          OpParameter *opParameter, const lite::Context *ctx,
                                                          const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == schema::PrimitiveType_SquaredDifference);
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "desc type is not SquaredDifference";
    return nullptr;
  }
  auto *kernel = new (std::nothrow)SquaredDifferenceCPUKernel(opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "New kernel fails.";
    return nullptr;
  }

  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_SquaredDifference, CpuSquaredDifferenceFp32KernelCreator)
}  // namespace mindspore::kernel
