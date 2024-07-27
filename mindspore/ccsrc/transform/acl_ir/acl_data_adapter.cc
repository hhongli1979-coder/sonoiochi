#include "debug/data_dump/adapter.h"
#include "transform/acl_ir/hook_dynamic_loader.h"

namespace mindspore{
namespace datadump{
class AclDataAdapter : public Adapter {
public:
    void HookOnStepBegin(uint32_t device_id, int step_count_num, std::vector<std::string> all_kernel_names, bool is_kbyk) {
        MS_DbgOnStepBegin(device_id, step_count_num, all_kernel_names, is_kbyk); // 判断是否需要dump，is_init，生成dump路径，init&enable dump
    }

    void HookOnStepEnd() {
        MS_DbgOnStepEnd();
    }
};
}
}