/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "debug/hooker/acl_data_adapter.h"
#include <string>
#include <vector>
#include <memory>
#include "utils/log_adapter.h"

namespace mindspore {
namespace hooker {
void AclDataAdapter::AdaptOnStepBegin(uint32_t device_id, int step_count_num, std::vector<std::string> all_kernel_names,
                                      bool is_kbyk) {
  if (!isLoaded) {
    return;
  }
  auto &loader = HookDynamicLoader::GetInstance();

  auto func_ptr = loader.GetHooker(kHookBegin);
  if (func_ptr != nullptr) {
    auto hooker = reinterpret_cast<HookBeginPtr>(func_ptr);
    hooker(device_id, step_count_num, all_kernel_names,
           is_kbyk);  // 判断是否需要dump，is_init，生成dump路径，init&enable dump
  }
}

void AclDataAdapter::AdaptOnStepEnd() {
  if (!isLoaded) {
    return;
  }
  auto &loader = HookDynamicLoader::GetInstance();
  auto func_ptr = loader.GetHooker(kHookEnd);
  if (func_ptr != nullptr) {
    auto hooker = reinterpret_cast<HookEndPtr>(func_ptr);
    hooker();
  }
}

AclDataAdapter::AclDataAdapter() {
  auto &loader = HookDynamicLoader::GetInstance();
  isLoaded = loader.LoadLibrary();
}

AclAdapterRegistration::AclAdapterRegistration() {
  MS_LOG(INFO) << "Start Register AclDataAdapter for ascend backend\n";
  AdapterManager::Instance().RegisterAdapter(device::DeviceType::kAscend, std::make_shared<AclDataAdapter>());
}
}  // namespace hooker
}  // namespace mindspore
