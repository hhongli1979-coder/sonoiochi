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

#ifndef MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_REGISTRY_H_
#define MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_REGISTRY_H_

#include <map>
#include <string>
#include <unordered_map>
//#include "common/module_registry.h"
#include "kernel/cpu/arm/lite_kernel.h"
#include "tools/lite/schema/ms_generated.h"

namespace mindspore::device::cpu::arm {
class OpRegistry {
 public:
  OpRegistry();
  virtual ~OpRegistry();

  static OpRegistry *GetInstance();
  virtual kernel::cpu::arm::KernelCreator GetOpCreator(const kernel::cpu::arm::KernelDesc &desc);

  const std::map<kernel::cpu::arm::KernelDesc, kernel::cpu::arm::KernelCreator> &GetOpCreators();

  void RegOp(kernel::cpu::arm::KernelDesc desc, kernel::cpu::arm::KernelCreator creator);
  void RegOp(kernel::cpu::arm::OP_ARCH arch, lite::OpT type, kernel::cpu::arm::KernelCreator creator);
  bool Merge(const std::unordered_map<kernel::cpu::arm::KernelDesc, kernel::cpu::arm::KernelCreator> &newCreators);

 protected:
  std::map<kernel::cpu::arm::KernelDesc, kernel::cpu::arm::KernelCreator> creators;
};

// template <>
// class Module<OpRegistry> : public ModuleBase {
// public:
//  virtual OpRegistry *GetInstance() = 0;
//};
//
// const char MODULE_REG_NAME_OP_REGISTRY[] = "op_registry";

class OpRegistrar {
 public:
  OpRegistrar(const kernel::cpu::arm::KernelDesc &desc, kernel::cpu::arm::KernelCreator creator) {
    OpRegistry::GetInstance()->RegOp(desc, creator);
  }

  OpRegistrar(const kernel::cpu::arm::OP_ARCH arch, const lite::OpT type, kernel::cpu::arm::KernelCreator creator) {
    OpRegistry::GetInstance()->RegOp(arch, type, creator);
  }
};

#define REG_OP(arch, type, opCreater) static OpRegistrar g_##arch##type##OpReg(arch, type, opCreater);
}  // namespace mindspore::device::cpu::arm

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_REGISTRY_H_
