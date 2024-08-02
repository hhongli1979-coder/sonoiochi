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
    
    void RegisterAdapter(device::DeviceType backend, const std::shared_ptr<Adapter> &adapter_ptr);

    std::shared_ptr<Adapter> GetAdapterForBackend(device::DeviceType backend);

private:
    AdapterManager() = default;
    std::map<device::DeviceType, std::shared_ptr<Adapter>> registered_adapters_;
};

}
}