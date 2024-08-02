#include "debug/debugger/debugger_utils.h"
#include "include/backend/debug/data_dump/dump_utils.h"


namespace mindspore {
namespace debugger {
class HookDebugger {
public:
    static HookDebugger& GetInstance();
    void HookOnStepBegin(uint32_t device_id, const std::vector<KernelGraphPtr> &graphs, bool is_kbyk);
    void HookOnStepEnd();
};
}
}