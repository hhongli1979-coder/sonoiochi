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

#ifndef MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_REGISTRY_H_
#define MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_REGISTRY_H_

#include <map>
#include <string>
#include <unordered_map>
#include "src/lite_kernel.h"
#include "schema/anf_ir_generated.h"

namespace mindspore::lite {
class KernelRegistry {
 public:
  KernelRegistry();
  virtual ~KernelRegistry();

  static KernelRegistry *GetInstance();
  virtual kernel::KernelCreator GetOpCreator(const kernel::KernelKey &desc);

  const std::map<kernel::KernelKey, kernel::KernelCreator> &GetOpCreators();

  void RegOp(kernel::KernelKey desc, kernel::KernelCreator creator);
  void RegOp(kernel::OP_ARCH arch, schema::PrimitiveType type, kernel::KernelCreator creator);
  bool Merge(const std::unordered_map<kernel::KernelKey, kernel::KernelCreator> &newCreators);

 protected:
  std::map<kernel::KernelKey, kernel::KernelCreator> creators;
};

class KernelRegistrar {
 public:
  KernelRegistrar(const kernel::KernelKey &desc, kernel::KernelCreator creator) {
    KernelRegistry::GetInstance()->RegOp(desc, creator);
  }

  KernelRegistrar(const kernel::OP_ARCH arch, const schema::PrimitiveType type, kernel::KernelCreator creator) {
    KernelRegistry::GetInstance()->RegOp(arch, type, creator);
  }
};

#define REG_OP(arch, type, opCreater) static KernelRegistrar g_##arch##type##OpReg(arch, type, opCreater);
}  // namespace mindspore::lite

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_ARM_OP_REGISTRY_H_
