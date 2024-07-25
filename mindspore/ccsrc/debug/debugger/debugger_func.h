#include "debug/"


void PreDbg(const CNodePtr &cnode, const std::vector<DeviceTensor *> &input_device_tensors,
            const std::vector<DeviceTensor *> &output_device_tensors,
            const DeviceContext *device_context) {
                uint32_t stream_id = 0;
                stream_id = AnfAlgo::GetStreamId(node);
                void* stream = device_context->device_res_manager_->GetStream(stream_id);

                std::string fullScopeName = cnode->fullname_with_scope();
                std::vector<aclTensor *> inputAclTensors = {};
                std::vector<void *> inputDevicePtr = {};
                for (auto &tensor : input_device_tensors) {
                    inputAclTensor.push_back(mindspore::transform::ConverType(tensor->kernel_tensor()));
                    inputDevicePtr.push_back(tensor->kernel_tensor()->device_ptr());
                }
                auto rank_id = GetRankId();
                auto kernel_graph = std::dynamic_pointer_cast<KernelGraph>(cnode->func_graph());
                MS_EXCEPTION_IF_NULL(kernel_graph);
                auto root_graph_id = kernel_graph->root_graph_id();
                auto &dump_json_parser = DumpJsonParser::GetInstance();
                auto step = dump_json_parser.cur_dump_iter();
                stExtDbgArgs extDbgArgs = {
                    step,
                    rank_id,
                    root_graph_id,
                    std::map<string, string>{},
                    inputDevicePtr,
                    std::vector<void *>()
                };
                MS_LaunchPreDbg(fullScopeName, stream, inputAclTensors, extDbgArgs);
}