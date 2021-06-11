/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "runtime/framework/actor/debug_actor.h"
#include "runtime/framework/actor/debug_aware_actor.h"
#include "mindrt/include/async/async.h"
#include "utils/log_adapter.h"
#include "debug/debugger/debugger.h"
#include "runtime/device/gpu/gpu_device_address.h"

using mindspore::kernel::AddressPtr;
using AddressPtrList = std::vector<mindspore::kernel::AddressPtr>;

namespace mindspore {
namespace runtime {

static const size_t PARAMETER_OUTPUT_INDEX = 0;

std::vector<int> CheckRealOutput(const std::string &node_name, const size_t &output_size) {
  // define a vector containing real output number
  std::vector<int> real_outputs;
  // P.BatchNorm is used for training and inference
  // can add the filter list for more operators here....
  if (node_name == "BatchNorm") {
    MS_LOG(INFO) << "loading node named " << node_name;
    real_outputs.insert(real_outputs.end(), {0, 3, 4});
  } else {
    // by default, TensorLoader will load all outputs
    for (size_t j = 0; j < output_size; ++j) {
      real_outputs.push_back(j);
    }
  }
  return real_outputs;
}
void LoadInputs(const CNodePtr &cnode, const KernelLaunchInfo *launch_info_, uint32_t exec_order) {
  // get inputs
  auto kernel_inputs = launch_info_->inputs_;
  auto input_size = AnfAlgo::GetInputTensorNum(cnode);
  for (size_t j = 0; j < input_size; ++j) {
    auto input_kernel = cnode->input(j + 1);
    std::string input_kernel_name = input_kernel->fullname_with_scope();
    auto addr = kernel_inputs[j];
    auto type = AnfAlgo::GetOutputInferDataType(input_kernel, PARAMETER_OUTPUT_INDEX);
    // For example, this happens with the Depend op
    if (type == kMetaTypeNone) {
      continue;
    }
    auto format = kOpFormat_DEFAULT;
    auto gpu_addr = std::make_unique<device::gpu::GPUDeviceAddress>(addr->addr, addr->size, format, type);
    string input_tensor_name = input_kernel_name + ':' + "0";
    ShapeVector int_shapes = trans::GetRuntimePaddingShape(input_kernel, PARAMETER_OUTPUT_INDEX);
    auto ret = gpu_addr->LoadMemToHost(input_tensor_name, exec_order, format, int_shapes, type, 0, true);
    if (!ret) {
      MS_LOG(ERROR) << "LoadMemToHost:"
                    << ", tensor_name:" << input_tensor_name << ", host_format:" << format << ".!";
    }
  }
}
void LoadOutputs(const CNodePtr &cnode, const KernelLaunchInfo *launch_info_, uint32_t exec_order) {
  // get outputs
  auto kernel_outputs = launch_info_->outputs_;
  auto output_size = AnfAlgo::GetOutputTensorNum(cnode);
  auto node_name = AnfAlgo::GetCNodeName(cnode);
  std::string kernel_name = cnode->fullname_with_scope();

  std::vector<int> real_outputs = CheckRealOutput(node_name, output_size);

  for (int j : real_outputs) {
    auto addr = kernel_outputs[j];
    auto type = AnfAlgo::GetOutputInferDataType(cnode, j);
    // For example, this happens with the Depend op
    if (type == kMetaTypeNone) {
      continue;
    }
    auto format = kOpFormat_DEFAULT;
    auto gpu_addr = std::make_unique<device::gpu::GPUDeviceAddress>(addr->addr, addr->size, format, type);
    string tensor_name = kernel_name + ':' + std::to_string(j);
    ShapeVector int_shapes = trans::GetRuntimePaddingShape(cnode, j);
    auto ret = gpu_addr->LoadMemToHost(tensor_name, exec_order, format, int_shapes, type, j, false);
    if (!ret) {
      MS_LOG(ERROR) << "LoadMemToHost:"
                    << ", tensor_name:" << tensor_name << ", host_format:" << format << ".!";
    }
  }
}

void DebugActor::Debug(const AnfNodePtr &node, const KernelLaunchInfo *launch_info_,
                       const DeviceContext *device_context, OpContext<DeviceTensor> *op_context, const AID *from_aid) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(device_context);
  MS_EXCEPTION_IF_NULL(op_context);
  MS_EXCEPTION_IF_NULL(from_aid);
  // todo debug.
  MS_LOG(INFO) << "DebugActor debug is called ";
  if (node->isa<CNode>()) {
    const auto &cnode = node->cast<CNodePtr>();
    auto debugger_ = Debugger::GetInstance();
    if (debugger_) {
      MS_LOG(INFO) << "exec_order is " << exec_order;
      std::string kernel_name = cnode->fullname_with_scope();
      debugger_->SetCurNode(kernel_name);
      bool read_data = false;
      auto &dump_json_parser = DumpJsonParser::GetInstance();
      bool dump_enabled = debugger_->DumpDataEnabledIteration();
      MS_LOG(INFO) << "dump_enabled is " << dump_enabled;
      if (dump_enabled) {
        auto dump_mode = dump_json_parser.dump_mode();
        // dump the node if dump_mode is 0, which means all kernels, or if this kernel is in the kernels list
        if ((dump_mode == 0) || ((dump_mode == 1) && dump_json_parser.NeedDump(kernel_name))) {
          read_data = true;
        }
      } else if (debugger_->debugger_enabled()) {
        read_data = debugger_->ReadNodeDataRequired(cnode);
      }
      if (read_data) {
        MS_LOG(INFO) << "read_data is: " << read_data;
        MS_LOG(INFO) << "exec_order is " << exec_order;
        // invalidate current data collected by the debugger
        debugger_->ClearCurrentData();
        if (debugger_->debugger_enabled() || dump_json_parser.InputNeedDump()) {
          LoadInputs(cnode, launch_info_, exec_order);
        }
        auto kernel_outputs = launch_info_->outputs_;
        if (debugger_->debugger_enabled() || dump_json_parser.OutputNeedDump()) {
          LoadOutputs(cnode, launch_info_, exec_order);
        }
        // check if the node is last kernel
        bool last_kernel = !AnfAlgo::IsInplaceNode(cnode, "skip");
        debugger_->PostExecuteNode(cnode, last_kernel);
      }
    }
    exec_order += 1;
  }
  // Call back to the from actor to process after debug finished.
  Async(*from_aid, &DebugAwareActor::OnDebugFinish, op_context);
}

void DebugActor::DebugOnStepEnd(OpContext<DeviceTensor> *op_context, const AID *from_aid) {
  MS_EXCEPTION_IF_NULL(op_context);
  MS_EXCEPTION_IF_NULL(from_aid);
  // todo debug.
  MS_LOG(INFO) << "DebugActor DebugOnStepEnd is called ";
  auto debugger_ = Debugger::GetInstance();
  if (debugger_) {
    debugger_->Debugger::UpdateStepNumGPU();
    debugger_->Debugger::LoadParametersAndConst();
    // Reset exec_order for the next step
    exec_order = 0;
  }

  // Call back to the from actor to process after debug finished.
  Async(*from_aid, &DebugAwareActor::OnDebugFinish, op_context);
}

}  // namespace runtime
}  // namespace mindspore
