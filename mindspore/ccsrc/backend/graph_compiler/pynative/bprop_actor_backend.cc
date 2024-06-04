/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "backend/graph_compiler/pynative/bprop_actor_backend.h"

#include <vector>
#include <string>
#include "runtime/device/device_address_utils.h"
#include "runtime/pynative/op_executor.h"

namespace mindspore {
namespace compile {
namespace {
void CreateKernelTensor(const std::vector<std::vector<tensor::TensorPtr>> &input_tensors,
                        std::vector<DeviceContext *> device_contexts) {
  if (input_tensors.size() < device_contexts.size()) {
    MS_LOG(EXCEPTION) << "Invalid input_tensors size " << input_tensors.size() << " device_contexts size "
                      << device_contexts.size();
  }
  for (size_t i = 0; i < device_contexts.size(); ++i) {
    const auto &tensors = input_tensors[i];
    const auto &device_context = device_contexts[i];
    MS_EXCEPTION_IF_NULL(device_context);
    for (const auto &tensor : tensors) {
      if (tensor != nullptr && tensor->device_address() != nullptr) {
        auto device_address = std::static_pointer_cast<device::DeviceAddress>(tensor->device_address());
        MS_EXCEPTION_IF_NULL(device_address);
        if (device_address->kernel_tensor() == nullptr) {
          runtime::DeviceAddressUtils::CreateKernelTensor(device_address, tensor);
        }
      }
    }
  }
}
}  // namespace

const ActorInfo &BpropActorBackend::CompileGraphs(const FuncGraphPtr &func_graph) {
  const auto &actor_info = MindRTBackend::CompileGraphs(func_graph);

  const auto &graph_iter = actor_to_graph_compiler_info_.find(actor_info);
  if (graph_iter == actor_to_graph_compiler_info_.end()) {
    MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Runtime error info:#dmsg#Can't find the graph compiler info.";
  }
  MS_EXCEPTION_IF_NULL(graph_iter->second);
  const auto &graph_compiler_info = *(graph_iter->second);
  auto graphs = graph_compiler_info.graphs_;

  for (size_t i = 0; i < graphs.size(); ++i) {
    pynative::GraphAdapter::RemoveUnusedValueNodes(graphs[i]);
    pynative::GraphAdapter::SensTensorToDevice(graphs[i], graph_compiler_info.device_contexts_[i]);
    pynative::GraphAdapter::ClearForwardOutputValueNodeDeviceAddress(graphs[i],
                                                                     graph_compiler_info.device_contexts_[i]);
    pynative::GraphAdapter::GenerateRefCountForBpropValueNode(graphs[i]);
    graph_adapter_.GenerateBackoffValueNodeOwners(graphs[i]);
  }

  return actor_info;
}

void BpropActorBackend::RunGraph(const ActorInfo &actor_info, const VectorRef &args, VectorRef *outputs) {
  const auto &graph_iter = actor_to_graph_compiler_info_.find(actor_info);
  if (graph_iter == actor_to_graph_compiler_info_.end()) {
    MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Runtime error info:#dmsg#Can't find the graph compiler info.";
  }
  MS_EXCEPTION_IF_NULL(graph_iter->second);
  const auto &graph_compiler_info = *(graph_iter->second);
  auto graphs = graph_compiler_info.graphs_;
  auto device_contexts = graph_compiler_info.device_contexts_;
  if (device_contexts.size() != graphs.size()) {
    MS_LOG(EXCEPTION) << "Graphs size " << graphs.size() << " is not equal to device_contexts size "
                      << device_contexts.size();
  }

  // Wait task finish before updating bprop graph.
  runtime::OpExecutor::GetInstance().WaitAll();
  WaitMultiStream(graph_compiler_info);

  bool no_multi_graph = control_nodes_.size() <= 1 && graphs.size() == 1;
  for (size_t i = 0; i < graphs.size(); ++i) {
    graph_adapter_.UpdateForwardOutputInBpropGraph(graphs[i], device_contexts[i], no_multi_graph);
    pynative::GraphAdapter::UpdateDynamicValueNodeAbstract(graphs[i]);
  }

  auto input_tensors = GetRunGraphInputs(graph_compiler_info, args);
  if (graphs.size() > input_tensors.size()) {
    MS_LOG(EXCEPTION) << "The actor_set " << actor_info << " graphs size " << graphs.size()
                      << " should less than or equal to inputs size " << input_tensors.size();
  }
  pynative::GraphAdapter::HandleHeterogeneousTensors(input_tensors, device_contexts);
  CreateKernelTensor(input_tensors, device_contexts);

  // SAME with GRAPH_MODE
  MindRTBackend::RunGraph(actor_info, args, outputs);
}
}  // namespace compile
}  // namespace mindspore
