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

#include "src/backend/arm/fp32/floor.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Floor;

namespace mindspore::kernel {

namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
}  // namespace

int FloorCPUKernel::ReSize() { return RET_OK; }

int FloorCPUKernel::Run() {
  auto in = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto out = reinterpret_cast<float *>(outputs_.at(0)->Data());
  size_t data_size = inputs_.at(0)->ElementsNum();
  auto ret = Floor(in, out, data_size);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Run failed, illegal input!";
    return RET_ERROR;
  }
  return RET_OK;
}

int FloorCPUKernel::Init() { return RET_OK; }

kernel::LiteKernel *CpuFloorFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  if (opParameter == nullptr) {
    MS_LOG(ERROR) << "Creator failed,  opParameter is NULL!";
    return nullptr;
  }
  MS_ASSERT(desc.type == schema::PrimitiveType_Floor);
  auto *kernel = new (std::nothrow) FloorCPUKernel(opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Floor, CpuFloorFp32KernelCreator)
}  // namespace mindspore::kernel
