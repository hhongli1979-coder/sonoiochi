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
        hooker(device_id, step_count_num, all_kernel_names, is_kbyk); // 判断是否需要dump，is_init，生成dump路径，init&enable dump
    }

    void AdaptOnStepEnd() {
        auto &loader = HookDynamicLoader::GetInstance();
        auto hooker = reinterpret_cast<HookEndPtr>(loader.GetHooker(kHookEnd));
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
        MS_LOG(INFO) << " Start Register AclDataAdapter for ascend backend\n";
        AdapterManager::Instance().RegisterAdapter(device::DeviceType::kAscend, std::make_shared<AclDataAdapter>()); 
    }
    ~AclAdapterRegistration() = default;
}g_acl_adapter_registration;
}
}