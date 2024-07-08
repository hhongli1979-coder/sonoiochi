#include "debug/debugger/hook_debugger.h"
#include "debug/data_dump/adapter.h"

namespace mindspore {
    void HookDebugger::HookPreLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                  const std::vector<DeviceTensor *> &output_device_tensors,
                  const DeviceContext *device_context) {
    auto adapter = datadump::AdapterManager::Instance().GetAdapterForBackend(device::DeviceType::kAscend);
    if (adapter != nullptr) {
        adapter->HookPreLaunch(cnode, input_device_tensors, output_device_tensors, device_context);
    } else {
        MS_LOG(WARNING) << "Ascend Adapter is not found!";
    }
    }

    void HookDebugger::HookPostLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                  const std::vector<DeviceTensor *> &output_device_tensors,
                  const DeviceContext *device_context) {
    
    auto adapter = datadump::AdapterManager::Instance().GetAdapterForBackend(device::DeviceType::kAscend);
    if (adapter != nullptr) {
        adapter->HookPostLaunch(cnode, input_device_tensors, output_device_tensors, device_context);
    } else {
        MS_LOG(WARNING) << "Ascend Adapter is not found!";
    }
    }
}