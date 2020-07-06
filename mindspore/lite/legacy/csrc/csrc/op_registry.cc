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

#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
#ifdef MS_COMPILE_IOS
  void registerOps();
#endif
OpRegistry::OpRegistry() {}

OpRegistry::~OpRegistry() {}

OpRegistry *OpRegistry::GetInstance() {
  static OpRegistry instance;
  return &instance;
}

OpCreator OpRegistry::GetOpCreator(const OpDesc &desc) {
 return creators[desc.Index()];
}

void OpRegistry::RegOp(const OpDesc desc, OpCreator creator) { creators[desc.Index()] = creator; }

void OpRegistry::RegOp(const OP_ARCH arch, const OpT type, OpCreator creator) {
  OpDesc desc = {arch, type};
  creators[desc.Index()] = creator;
}

#ifdef MS_COMPILE_IOS
void OpRegistry::RegAllOps() {
  static std::once_flag flag;
  std::call_once(flag, [&]() { registerOps(); });
}
#endif
}  // namespace predict_c
}  // namespace mindspore
