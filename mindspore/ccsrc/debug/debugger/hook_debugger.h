#include "debug/debugger/debugger_utils.h"


namespace mindspore{
class HookDebugger {
public:
    HookPreLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                  const std::vector<DeviceTensor *> &output_device_tensors,
                  const DeviceContext *device_context);

    HookPostLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                  const std::vector<DeviceTensor *> &output_device_tensors,
                  const DeviceContext *device_context);
}
}