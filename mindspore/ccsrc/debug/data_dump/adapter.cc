#include "debug/data_dump/adapter.h"

namespace mindspore {
namespace datadump {

AdapterManager &AdapterManager::Instance() {
    static AdapterManager adapter_manager;
    return adapter_manager;
}

void AdapterManager::RegisterAdapter(device::DeviceType backend, const std::shared_ptr<Adapter> &adapter_ptr) {
    registered_adapters_.emplace(std::pair<device::DeviceType, std::shared_ptr<Adapter>>(backend, adapter_ptr));
}

std::shared_ptr<Adapter> AdapterManager::GetAdapterForBackend(device::DeviceType backend) {
    auto iter = registered_adapters_.find(backend);
    if (iter == registered_adapters_.end()) {
        return nullptr;
    }
    return iter->second;
}

}
}