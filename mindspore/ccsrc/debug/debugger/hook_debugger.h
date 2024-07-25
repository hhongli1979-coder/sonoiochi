#include "debug/debugger/debugger_utils.h"
#include "debug/data_dump/dump_utils.h"


namespace mindspore{
class HookDebugger {
public:
    void HookPreLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                  const std::vector<DeviceTensor *> &output_device_tensors,
                  const DeviceContext *device_context);

    void HookPostLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                  const std::vector<DeviceTensor *> &output_device_tensors,
                  const DeviceContext *device_context);
    
    void HookOnStepBegin(uint32_t device_id, const std::vector<KernelGraphPtr> &graphs, bool is_kbyk);
    void HookOnStepEnd();
};
}