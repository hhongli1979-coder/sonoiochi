#include "debug/debugger/hook_debugger.h"
#include "debug/data_dump/adapter.h"

namespace mindspore {
namespace debugger {
    HookDebugger& HookDebugger::GetInstance() {
        static HookDebugger hook_debugger;
        return hook_debugger;
    }

    void HookDebugger::HookOnStepBegin(uint32_t device_id, const std::vector<KernelGraphPtr> &graphs, bool is_kbyk) {
        std::vector<std::string> all_kernel_names;
        for (const auto &graph : graphs) {
            auto all_kernels = graph->execution_order();
            std::for_each(all_kernels.begin(), all_kernels.end(),
                        [&](const auto &k) { all_kernel_names.push_back(k->fullname_with_scope()); });
        }

        auto step_count_num = 0;
        step_count_num = step_count;
        if (step_count == 1 && is_dataset_sink == 1) {
            step_count_num = 0;
        }
        if (!graphs.empty()) {
            auto graph = graphs[0];
            is_dataset_sink = graph->IsDatasetGraph();
        }
        auto registered_adapter = datadump::AdapterManager::Instance().GetAdapterForBackend(device::DeviceType::kAscend);
        if (registered_adapter != nullptr) {
            registered_adapter->AdaptOnStepBegin(device_id, step_count_num, all_kernel_names, is_kbyk);
        }
    }

    void HookDebugger::HookOnStepEnd() {
        auto adapter = datadump::AdapterManager::Instance().GetAdapterForBackend(device::DeviceType::kAscend);
        if (adapter != nullptr) {
            adapter->AdaptOnStepEnd();
        } else {
            MS_LOG(WARNING) << "Ascend Adapter is not found!";
        }
    }
}
}