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

#include "debug/debugger/debugger_utils.h"

namespace mindspore {
namespace datadump {

class BACKEND_EXPORT Adapter {
public:
    virtual void AdaptOnStepBegin(uint32_t device_id, int step_count_num, std::vector<std::string> all_kernel_names, bool is_kbyk);

    virtual void AdaptOnStepEnd();
};


class BACKEND_EXPORT AdapterManager {
public:
    static AdapterManager& Instance();

    AdapterManager(const AdapterManager&) = delete;

    AdapterManager& operator=(const AdapterManager&) = delete;
    
    void RegisterAdapter(device::DeviceType backend, const std::shared_ptr<Adapter> &adapter_ptr);

    std::shared_ptr<Adapter> GetAdapterForBackend(device::DeviceType backend);

private:
    AdapterManager() = default;

    std::map<device::DeviceType, std::shared_ptr<Adapter>> registered_adapters_;
};

}
}