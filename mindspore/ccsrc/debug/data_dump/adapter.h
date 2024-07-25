#ifdef MINDSPORE_MINDSPORE_CCSRC_DEBUG_ADAPTER_H
#define MINDSPORE_MINDSPORE_CCSRC_DEBUG_ADAPTER_H
#include "debug/debugger/debugger_utils.h"

namespace mindspore {
namespace datadump {

class BACKEND_EXPORT Adapter {
public:
    virtual void HookOnStepBegin(uint32_t device_id, const std::vector<KernelGraphPtr> &graphs, bool is_kbyk);
    virtual void HookOnStepEnd();
    virtual void HookPreLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                               const std::vector<DeviceTensor *> &output_device_tensors,
                               const DeviceContext *device_context);
    
    virtual void HookPostLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                               const std::vector<DeviceTensor *> &output_device_tensors,
                               const DeviceContext *device_context);
};


class BACKEND_EXPORT AdapterManager {
public:
    static AdapterManager& Instance();
    
    void RegisterAdapter(device::DeviceType backend, const std::shared_ptr<Adapter> &adapter_ptr);

    std::shared_ptr<Adapter> GetAdapterForBackend(device::DeviceType backend);

private:
    AdapterManager() = default;
    std::map<device::DeviceType, std::shared_ptr<Adapter>> registered_adapters_;
};

}
}
#endif