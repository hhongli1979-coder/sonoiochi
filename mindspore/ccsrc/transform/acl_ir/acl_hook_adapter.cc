#include "debug/data_dump/adapter.h"


namespace mindspore {
namespace datadump {
class AclAdapter : public Adapter {
public:
    void HookPreLaunch(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
                               const std::vector<DeviceTensor *> &output_device_tensors,
                               const DeviceContext *device_context) {
    uint32_t stream_id = 0;
    stream_id = AnfAlgo::GetStreamId(cnode);
    void* stream = device_context->device_res_manager_->GetStream(stream_id);
    std::string full_scope_name = cnode->fullname_with_scope();
    std::vector<aclTensor *> inputAclTensors = {};
    std::vector<void *> inputDevicePtr = {};
    for (auto &tensor : input_device_tensors) {
        auto kernel_tensor = reinterpret_cast<const kernel::KernelTensor*>(tensor->kernel_tensor().get());
        inputAclTensors.push_back(reinterpret_cast<aclTensor *>(transform::ConvertType(kernel_tensor)));
        inputDevicePtr.push_back(tensor->kernel_tensor()->device_ptr());
    }
    auto debugger = Debugger::GetInstance();
    auto rank_id = debugger->GetRankID();
    auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(cnode->func_graph());
    MS_EXCEPTION_IF_NULL(kernel_graph);
    auto root_graph_id = kernel_graph->root_graph_id();
    auto &dump_json_parser = DumpJsonParser::GetInstance();
    auto step = dump_json_parser.cur_dump_iter();
    stExtDbgArgs extDbgArgs = {
        step,
        rank_id,
        root_graph_id,
        std::map<string, string> {},
        inputDevicePtr,
        std::vector<void *> ()
    };
    if (MS_LaunchPreDbg) {
        MS_LaunchPreDbg(full_scope_name, stream, inputAclTensors, extDbgArgs);
    }
    }
};


class Registration {
public:
    Registration() {
        auto &ms_dym_loader = DynamicLoader::GetInstance();
        ms_dym_loader.LoadLibrary();
        AdapterManager::Instance().RegisterAdapter(device::DeivceType::kAscend, std::make_shared<AclAdapter>());
    }

    ~Registration() = default;
} g_registration;
}
}