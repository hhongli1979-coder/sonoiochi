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

#include "device/cpu/arm/op_factory.h"
#include "utils/log_adapter.h"

using mindspore::kernel::cpu::arm::KernelDesc;
using mindspore::kernel::cpu::arm::LiteKernelMod;
using mindspore::kernel::cpu::arm::OP_ARCH;

namespace mindspore::device::cpu::arm {
OpFactory::OpFactory() = default;

OpFactory::~OpFactory() = default;

OpFactory *OpFactory::GetInstance() {
  static OpFactory instance;
  return &instance;
}

LiteKernelMod *OpFactory::GetOp(const std::vector<const tensor::Tensor *> &inputs,
                                const std::vector<const tensor::Tensor *> &outputs, const lite::OpDef &opDef,
                                const Context *ctx) {
  KernelDesc desc;
  switch (ctx->deviceCtx.type) {
    case DeviceType::DT_CPU:
      desc.arch = OP_ARCH::kCPU;
      break;
    case DeviceType::DT_GPU:
      desc.arch = OP_ARCH::kGPU;
      break;
    case DeviceType::DT_NPU:
      desc.arch = OP_ARCH::kNPU;
      break;
    default:
      MS_LOG(ERROR) << "Unsupported DeviceType: " << ctx->deviceCtx.type;
      return nullptr;
  }
  desc.type = opDef.attr_type();
  auto creator = OpRegistry::GetInstance()->GetOpCreator(desc);
  if (creator != nullptr) {
    auto op = creator(inputs, outputs, opDef, ctx, desc);
    if (op != nullptr) {
      return op;
    } else {
      MS_LOG(ERROR) << "Creator kernel failed for " << lite::EnumNameOpT(desc.type);
      return nullptr;
    }
  } else {
    MS_LOG(ERROR) << "Can not find OpCreator for " << lite::EnumNameOpT(desc.type);
    return nullptr;
  }
}
}  // namespace mindspore::device::cpu::arm
