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

#include "debug/data_dump/adapter.h"
#include "transform/acl_ir/hook_dynamic_loader.h"

using HookBeginPtr = void (*)(uint32_t device_id, int step_count_num, std::vector<std::string> all_kernel_names, bool is_kbyk);
using HookEndPtr = void (*)();

namespace mindspore{
namespace datadump{
class AclDataAdapter : public Adapter {
public:
    void AdaptOnStepBegin(uint32_t device_id, int step_count_num, std::vector<std::string> all_kernel_names, bool is_kbyk) {
        auto &loader = HookDynamicLoader::GetInstance();
        auto hooker = reinterpret_cast<HookBeginPtr>(loader.GetHooker(kHookBegin));
        if (!hooker) {
            std::cerr << "Step Begin Hooker Function is not loaded!" << std::endl;
            return;
        }
        hooker(device_id, step_count_num, all_kernel_names, is_kbyk); // 判断是否需要dump，is_init，生成dump路径，init&enable dump
    }

    void AdaptOnStepEnd() {
        auto &loader = HookDynamicLoader::GetInstance();
        auto hooker = reinterpret_cast<HookEndPtr>(loader.GetHooker(kHookEnd));
        if (!hooker) {
            std::cerr << "Step End Hooker Function is not loaded!" << std::endl;
            return;
        }
        hooker();
    }

    AclDataAdapter() {
        auto &loader = HookDynamicLoader::GetInstance();
        loader.LoadLibrary();
    }
};


class AclAdapterRegistration {
public:
    AclAdapterRegistration() {
        std::cout << " Start Register AclDataAdapter for ascend backend" << std::endl;
        AdapterManager::Instance().RegisterAdapter(device::DeviceType::kAscend, std::make_shared<AclDataAdapter>()); 
    }
    ~AclAdapterRegistration() = default;
}g_acl_adapter_registration;
}
}