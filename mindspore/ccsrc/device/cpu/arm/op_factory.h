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

#ifndef MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_FACTORY_H_
#define MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_FACTORY_H_

#include <vector>
#include "kernel/cpu/arm/lite_kernel.h"
#include "device/cpu/arm/op_registry.h"
#include "device/cpu/arm/context.h"
#include "ir/lite/tensor.h"
#include "tools/lite/schema/ms_generated.h"

namespace mindspore::device::cpu::arm {
class OpFactory {
 public:
  OpFactory();
  virtual ~OpFactory();

  static OpFactory *GetInstance();
  kernel::cpu::arm::LiteKernelMod *GetOp(const std::vector<tensor::Tensor *> &inputs,
                                      const std::vector<tensor::Tensor *> &outputs, const lite::OpDef &opDef,
                                      const Context *ctx, const kernel::cpu::arm::KernelDesc &desc);
};
}  // namespace mindspore::device::cpu::arm

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_FACTORY_H_
