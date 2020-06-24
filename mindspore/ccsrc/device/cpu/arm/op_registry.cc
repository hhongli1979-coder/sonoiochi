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

#include "device/cpu/arm/op_registry.h"
#include "tools/lite/schema/ms_generated.h"

using mindspore::kernel::cpu::arm::KernelCreator;
using mindspore::kernel::cpu::arm::KernelDesc;
using mindspore::kernel::cpu::arm::OP_ARCH;

namespace mindspore::device::cpu::arm {
OpRegistry::OpRegistry() {}

OpRegistry::~OpRegistry() {}

OpRegistry *OpRegistry::GetInstance() {
  static OpRegistry instance;
  return &instance;
}

KernelCreator OpRegistry::GetOpCreator(const KernelDesc &desc) {
  auto it = creators.find(desc);
  if (it != creators.end()) {
    return it->second;
  }
  return nullptr;
}

void OpRegistry::RegOp(const KernelDesc desc, KernelCreator creator) { creators[desc] = creator; }

void OpRegistry::RegOp(const OP_ARCH arch, const lite::OpT type, KernelCreator creator) {
  KernelDesc desc = {arch, type};
  creators[desc] = creator;
}

bool OpRegistry::Merge(const std::unordered_map<KernelDesc, KernelCreator> &newCreators) { return false; }

const std::map<KernelDesc, KernelCreator> &OpRegistry::GetOpCreators() { return creators; }
}  // namespace mindspore::device::cpu::arm
