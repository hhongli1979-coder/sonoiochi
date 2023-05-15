/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "src/litert/kernel/cpu/bolt/bolt_kernel_manager.h"

namespace mindspore::kernel::bolt {
LiteKernel *BoltKernelRegistry(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                               const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx,
                               kernel::KernelKey *key) {
  auto creator = BoltKernelRegistry::GetInstance()->Creator({key->type, key->data_type});
  LiteKernel *kernel = nullptr;
  if (creator != nullptr) {
    kernel = creator(parameter, inputs, outputs, ctx);
  }
  if (kernel == nullptr) {
    MS_LOG(DEBUG) << "Create bolt kernel failed: " << parameter->name_;
    return nullptr;
  }
  key->format = BoltKernelRegistry::GetInstance()->GetKernelFormat({key->type, key->data_type});
  return kernel;
}
}  // namespace mindspore::kernel::bolt
