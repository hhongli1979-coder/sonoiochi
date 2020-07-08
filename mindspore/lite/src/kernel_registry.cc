/**
<<<<<<< HEAD
 * Copyright 2020 Huawei Technologies Co., Ltd
=======
 * Copyright 2019 Huawei Technologies Co., Ltd
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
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

#include "src/kernel_registry.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution.h"

using mindspore::kernel::KernelCreator;
using mindspore::kernel::KernelKey;
using mindspore::kernel::OP_ARCH;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::lite {
//build in kernel
//todo
//REG_OP(kCPU, Primitive_Conv2D, CpuConvFp32KernelCreator)

KernelRegistry::KernelRegistry() {}

KernelRegistry::~KernelRegistry() {}

KernelRegistry *KernelRegistry::GetInstance() {
  static KernelRegistry instance;
  return &instance;
}

KernelCreator KernelRegistry::GetOpCreator(const KernelKey &desc) {
  auto it = creators.find(desc);
  if (it != creators.end()) {
    return it->second;
  }
  return nullptr;
}

void KernelRegistry::RegOp(const KernelKey desc, KernelCreator creator) { creators[desc] = creator; }

void KernelRegistry::RegOp(const OP_ARCH arch, const schema::PrimitiveType type, KernelCreator creator) {
  KernelKey desc = {arch, type};
  creators[desc] = creator;
}

bool KernelRegistry::Merge(const std::unordered_map<KernelKey, KernelCreator> &newCreators) { return false; }

const std::map<KernelKey, KernelCreator> &KernelRegistry::GetOpCreators() { return creators; }
}  // namespace mindspore::lite
