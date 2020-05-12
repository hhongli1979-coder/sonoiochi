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

#include "kernel/armcpu/armcpu_kernel_factory.h"
#include <memory>
#include <string>

namespace mindspore {
namespace kernel {
ARMCPUKernelFactory &ARMCPUKernelFactory::Get() {
  static ARMCPUKernelFactory instance;
  return instance;
}

void ARMCPUKernelFactory::Register(const std::string &kernel_name, ARMCPUKernelCreator &&kernel_creator) {
  if (kernel_creators_.find(kernel_name) == kernel_creators_.end()) {
    (void)kernel_creators_.emplace(kernel_name, kernel_creator);
  }
}

std::shared_ptr<ARMCPUKernel> ARMCPUKernelFactory::Create(const std::string &kernel_name) {
  auto iter = kernel_creators_.find(kernel_name);
  if (iter != kernel_creators_.end()) {
    MS_EXCEPTION_IF_NULL(iter->second);
    return (iter->second)();
  }
  return nullptr;
}
}  // namespace kernel
}  // namespace mindspore