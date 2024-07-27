#include "debug/debugger/debugger_utils.h"
#include "debug/data_dump/dump_utils.h"


namespace mindspore{
class HookDebugger {
public:
    void HookOnStepBegin(uint32_t device_id, const std::vector<KernelGraphPtr> &graphs, bool is_kbyk);
    void HookOnStepEnd();
};
}