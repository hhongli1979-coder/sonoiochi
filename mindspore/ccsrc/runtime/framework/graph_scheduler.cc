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

#include "runtime/framework/graph_scheduler.h"
#include "runtime/framework/actor/memory_manager_actor.h"
#include "runtime/hardware/device_context_manager.h"
#include "mindrt/src/actor/actormgr.h"
#include "mindrt/include/async/async.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/optimizer/common/helper.h"
#include "utils/config_manager.h"
#include "utils/log_adapter.h"
#include "utils/convert_utils.h"
#include "utils/ms_context.h"
#include "common/trans.h"

namespace mindspore {
namespace runtime {
namespace {
bool IsNeedInsertCopyActor(const DeviceContext *from_devcie_context, const DeviceContext *to_devcie_context) {
  MS_EXCEPTION_IF_NULL(from_devcie_context);
  MS_EXCEPTION_IF_NULL(to_devcie_context);

  if (from_devcie_context->GetDeviceAddressType() == to_devcie_context->GetDeviceAddressType()) {
    return false;
  } else {
    return true;
  }
}

AnfNodePtr GetFrontNodeByBackendNode(const AnfNodePtr &backend_node) {
  if (backend_node->func_graph() == nullptr) {
    return nullptr;
  }
  auto kernel_graph = dynamic_cast<KernelGraph *>(backend_node->func_graph().get());
  if (kernel_graph == nullptr) {
    return nullptr;
  }
  return kernel_graph->GetFrontAnfByBackendAnf(backend_node);
}

FuncGraphPtr GetFuncgraphByBackendNode(const AnfNodePtr &backend_node) {
  auto front_node = GetFrontNodeByBackendNode(backend_node);
  if (front_node == nullptr) {
    return nullptr;
  }
  return front_node->func_graph();
}

bool IsGatherActor(const AnfNodePtr &front_node,
                   const std::unordered_map<std::string, OpActor<DeviceTensor> *> &actor_name_to_actor_) {
  if (front_node->isa<Parameter>() && (!AnfAlgo::IsParameterWeight(front_node->cast<ParameterPtr>())) &&
      front_node->func_graph() != nullptr) {
    const auto &func_graph = front_node->func_graph();
    if (func_graph != nullptr && actor_name_to_actor_.find(func_graph->ToString()) != actor_name_to_actor_.end()) {
      return true;
    }
  }
  return false;
}

void UpdateRefCount(DeviceTensor *device_tensor, bool is_max_ref_count = false) {
  MS_EXCEPTION_IF_NULL(device_tensor);
  if (is_max_ref_count) {
    device_tensor->set_original_ref_count(SIZE_MAX);
  } else {
    device_tensor->IncreaseOriginalRefCount();
  }
  device_tensor->ResetRefCount();
}

// Update the reference count of device tensor by the output index of node.
void UpdateRefCount(const AnfNodePtr &node, size_t output_idx, bool is_max_ref_count = false) {
  MS_EXCEPTION_IF_NULL(node);
  auto device_tensor = AnfAlgo::GetMutableOutputAddr(node, output_idx, false);
  UpdateRefCount(device_tensor.get(), is_max_ref_count);
}

AnfNodePtr FetchFrontNodeByBackendNode(const AnfNodePtr &backend_node, const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(backend_node);
  MS_EXCEPTION_IF_NULL(graph);
  auto front_node = graph->GetFrontAnfByBackendAnf(backend_node);
  // PyNative forward graph does not has front node, using backend node instead.
  if (front_node == nullptr) {
    front_node = backend_node;
  }
  return front_node;
}

//  The branch processing of PrepareDataForValueNode that value type is tensor.
void PrepareDataForValueNodeTensor(const ValueNodePtr &node, const ValuePtr &node_value,
                                   const DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(node_value);
  MS_EXCEPTION_IF_NULL(device_context);

  std::vector<TensorPtr> tensors;
  TensorValueToTensor(node_value, &tensors);

  for (size_t i = 0; i < tensors.size(); i++) {
    const auto &tensor = tensors[i];
    if (tensor == nullptr) {
      MS_LOG(WARNING) << "Tensor is null";
      return;
    }

    const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(node, i, false);
    MS_EXCEPTION_IF_NULL(device_tensor);
    // If the ptr of device tensor is not nullptr, it indicates that the device data has been prepared.
    if (device_tensor->GetPtr() != nullptr) {
      return;
    }
    MS_LOG(INFO) << "Prepare device data for value node: " << node->fullname_with_scope() << ", output index: " << i;
    tensor->set_device_address(device_tensor);

    // Allocate device memory.
    if (!device_context->AllocateMemory(device_tensor.get(), device_tensor->GetSize())) {
      MS_LOG(EXCEPTION) << "Device memory isn't enough and alloc failed, node name: " << node->fullname_with_scope()
                        << ", alloc size: " << device_tensor->GetSize();
    }

    // Copy data from host tensor to device.
    if (!device_tensor->SyncHostToDevice(trans::GetRuntimePaddingShape(node, 0), LongToSize(tensor->data().nbytes()),
                                         tensor->data_type(), tensor->data_c())) {
      MS_LOG(EXCEPTION) << "SyncHostToDevice failed, node name: " << node->fullname_with_scope();
    }
  }
}

// Prepare the device data for persistent device tensor of value node.
void PrepareDataForValueNode(const ValueNodePtr &node, const DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(device_context);
  auto &node_value = node->value();
  MS_EXCEPTION_IF_NULL(node_value);

  if (node_value->isa<tensor::Tensor>() || node_value->isa<ValueTuple>()) {
    //  The branch processing that value type is tensor.
    PrepareDataForValueNodeTensor(node, node_value, device_context);
  } else if (node_value->isa<StringImm>()) {
    const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(node, 0, false);
    MS_EXCEPTION_IF_NULL(device_tensor);
    // If the ptr of device tensor is not nullptr, it indicates that the device data has been prepared.
    if (device_tensor->GetPtr() != nullptr) {
      return;
    }
    MS_LOG(INFO) << "Prepare device data for value node: " << node->fullname_with_scope();

    // Allocate device memory.
    if (!device_context->AllocateMemory(device_tensor.get(), device_tensor->GetSize())) {
      MS_LOG(EXCEPTION) << "Device memory isn't enough and alloc failed, node name: " << node->fullname_with_scope()
                        << ", alloc size: " << device_tensor->GetSize();
    }

    // Copy data from value to device.
    auto value = GetValue<std::string>(node_value);
    size_t tensor_size = value.size();
    ShapeVector shape = {1, SizeToLong(tensor_size)};
    if (!device_tensor->SyncHostToDevice(shape, tensor_size, kNumberTypeUInt8, value.data())) {
      MS_LOG(EXCEPTION) << "SyncHostToDevice failed, node name: " << node->fullname_with_scope();
    }
  }
}

// Prepare the device data for persistent device tensor of weight node from host tensor.
void PrepareDataForWeightNode(const AnfNodePtr &node, const TensorPtr &tensor, const DeviceContext *device_context,
                              const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(tensor);
  MS_EXCEPTION_IF_NULL(device_context);
  MS_EXCEPTION_IF_NULL(graph);
  auto device_tensor = AnfAlgo::GetMutableOutputAddr(node, 0, false);
  auto host_tensor_address = std::dynamic_pointer_cast<DeviceTensor>(tensor->device_address());
  const auto &front_node = FetchFrontNodeByBackendNode(node, graph);
  // Use the device address of host tensor to set device tensor.
  if (host_tensor_address != device_tensor) {
    if (host_tensor_address == nullptr) {
      MS_EXCEPTION_IF_NULL(device_tensor);
      host_tensor_address = device_context->CreateDeviceAddress(nullptr, device_tensor->GetSize(),
                                                                device_tensor->format(), device_tensor->type_id());
      tensor->set_device_address(host_tensor_address);
      UpdateRefCount(host_tensor_address.get(), true);
    }
    MS_EXCEPTION_IF_NULL(host_tensor_address);
    AnfAlgo::SetOutputAddr(host_tensor_address, 0, node.get());
    DeviceTensorStore::GetInstance().Insert(front_node.get(), host_tensor_address);
  }

  // If the ptr of device tensor is not nullptr, it indicates that the device data has been prepared.
  if (host_tensor_address->GetPtr() != nullptr) {
    return;
  }
  MS_LOG(INFO) << "Prepare device data for weight node: " << node->fullname_with_scope();

  // Allocate device memory and copy data from host tensor to device.
  if (!device_context->AllocateMemory(host_tensor_address.get(), host_tensor_address->GetSize())) {
    MS_LOG(EXCEPTION) << "Device memory isn't enough and alloc failed, node name: " << node->fullname_with_scope();
  }
  if (!host_tensor_address->SyncHostToDevice(trans::GetRuntimePaddingShape(node, 0),
                                             LongToSize(tensor->data().nbytes()), tensor->data_type(),
                                             tensor->data_c())) {
    MS_LOG(EXCEPTION) << "SyncHostToDevice failed, node name: " << node->fullname_with_scope();
  }

  // Allocate another device memory and copy data from host tensor to another device(if exist).
  const auto &device_tensors = DeviceTensorStore::GetInstance().Fetch(front_node.get());
  if (device_tensors.size() > 1) {
    auto another_device_tensor = (device_tensors[0] == host_tensor_address) ? device_tensors[1] : device_tensors[0];
    MS_EXCEPTION_IF_NULL(another_device_tensor);
    auto another_device_type = another_device_tensor->DeviceType();
    const auto &another_device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
      {device::kDeviceTypeToName.at(another_device_type), device_context->device_context_key().device_id_});
    MS_EXCEPTION_IF_NULL(another_device_context);
    if (!another_device_context->AllocateMemory(another_device_tensor.get(), another_device_tensor->GetSize())) {
      MS_LOG(EXCEPTION) << "Device memory isn't enough and alloc failed, node name: " << node->fullname_with_scope();
    }
    if (!another_device_tensor->SyncHostToDevice(trans::GetRuntimePaddingShape(node, 0),
                                                 LongToSize(tensor->data().nbytes()), tensor->data_type(),
                                                 tensor->data_c())) {
      MS_LOG(EXCEPTION) << "SyncHostToDevice failed, node name: " << node->fullname_with_scope();
    }
  }
}

void AllocateContinuousMemoryForInput(const AnfNodePtr &kernel, const DeviceContext *device_context,
                                      bool is_all_nop_node) {
  MS_EXCEPTION_IF_NULL(kernel);
  MS_EXCEPTION_IF_NULL(device_context);
  bool is_need_alloc_memory = false;
  size_t total_size = 0;
  std::vector<size_t> size_list;
  std::vector<DeviceTensorPtr> addr_list;

  const auto &kernel_mod = AnfAlgo::GetKernelMod(kernel);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  const auto &intput_sizes = kernel_mod->GetInputSizeList();
  for (size_t i = 0; i < intput_sizes.size(); ++i) {
    DeviceTensorPtr device_tensor;
    if (is_all_nop_node) {
      // Graph may be all nop nodes and not remove nop node, so this can not skip nop node.
      device_tensor = AnfAlgo::GetPrevNodeMutableOutputAddr(kernel, i, false);
    } else {
      device_tensor = AnfAlgo::GetPrevNodeMutableOutputAddr(kernel, i, true);
    }
    MS_EXCEPTION_IF_NULL(device_tensor);
    //  In the scene of communication op and computing op parallel multi stream, the input address of communication op
    //  can't be reused, so set the max reference count.
    UpdateRefCount(device_tensor.get(), true);

    if (device_tensor->GetPtr() == nullptr) {
      is_need_alloc_memory = true;
    }
    total_size += intput_sizes[i];
    size_list.emplace_back(intput_sizes[i]);
    addr_list.emplace_back(device_tensor);
  }

  if (is_need_alloc_memory) {
    auto ret = device_context->AllocateContinuousMemory(addr_list, total_size, size_list);
    if (!ret) {
      MS_LOG(EXCEPTION) << "Malloc device memory failed.";
    }
  }
}

void AllocateContinuousMemoryForOutput(const AnfNodePtr &kernel, const DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(kernel);
  MS_EXCEPTION_IF_NULL(device_context);
  bool is_need_alloc_memory = false;
  size_t total_size = 0;
  std::vector<size_t> size_list;
  std::vector<DeviceTensorPtr> addr_list;

  const auto &kernel_mod = AnfAlgo::GetKernelMod(kernel);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  const auto &output_sizes = kernel_mod->GetOutputSizeList();
  for (size_t i = 0; i < output_sizes.size(); ++i) {
    const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(kernel, i, false);
    MS_EXCEPTION_IF_NULL(device_tensor);
    // One time application for continuous memory, so set the max reference count.
    UpdateRefCount(device_tensor.get(), true);

    if (device_tensor->GetPtr() == nullptr) {
      is_need_alloc_memory = true;
    }
    total_size += output_sizes[i];
    size_list.emplace_back(output_sizes[i]);
    addr_list.emplace_back(device_tensor);
  }

  if (is_need_alloc_memory) {
    auto ret = device_context->AllocateContinuousMemory(addr_list, total_size, size_list);
    if (!ret) {
      MS_LOG(EXCEPTION) << "Malloc device memory failed.";
    }
  }
}

void EraseValueNodeTensor(const std::vector<int64_t> *tensors_mask, const std::vector<TensorPtr> *input_tensors,
                          std::vector<TensorPtr> *input_tensors_without_value_node) {
  MS_EXCEPTION_IF_NULL(input_tensors);
  if (input_tensors->size() != tensors_mask->size()) {
    MS_LOG(EXCEPTION) << "Input tensors size " << input_tensors->size() << " should be equal to tensors mask size "
                      << tensors_mask->size();
  }
  for (size_t index = 0; index < tensors_mask->size(); ++index) {
    if (tensors_mask->at(index) != kValueNodeTensorMask) {
      input_tensors_without_value_node->emplace_back(input_tensors->at(index));
    }
  }
}

TensorPtr FetchInputTensor(const GraphCompilerInfo &graph_compiler_info, size_t graph_index, size_t input_index) {
  if (graph_index < graph_compiler_info.input_tensors_.size()) {
    const std::vector<TensorPtr> *input_tensors = graph_compiler_info.input_tensors_[graph_index];
    if (input_index < input_tensors->size()) {
      return input_tensors->at(input_index);
    }
  }
  return nullptr;
}
}  // namespace

std::vector<AnfNodePtr> FetchControlNodeParameter(const std::vector<AnfNodePtr> &control_nodes) {
  std::vector<AnfNodePtr> parameters;

  for (const auto &control_node : control_nodes) {
    MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter node:"
                  << AnfAlgo::GetNodeDebugString(control_node);
    CNodePtr cnode = control_node->cast<CNodePtr>();
    MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
    auto inputs = cnode->inputs();
    MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
    if (AnfAlgo::CheckPrimitiveType(control_node, prim::kPrimReturn)) {
      MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
      break;
    } else if (AnfAlgo::CheckPrimitiveType(control_node, prim::kPrimPartial)) {
      MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
      for (size_t i = kPartialInputStartPos; i < inputs.size(); ++i) {
        MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
        if (inputs[i]->isa<Parameter>() && (!IsPersistentDeviceTensor(inputs[i]))) {
          MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
          parameters.emplace_back(inputs[i]);
        }
        MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
      }
    } else if (cnode->input(0)->isa<CNode>() || IsValueNode<FuncGraph>(cnode->input(0))) {
      MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
      for (size_t i = kCallInputStartPos; i < inputs.size(); ++i) {
        MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
        if (inputs[i]->isa<Parameter>() && (!IsPersistentDeviceTensor(inputs[i]))) {
          MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
          parameters.emplace_back(inputs[i]);
        }
        MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
      }
      MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
    }
    MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
  }

  MS_LOG(ERROR) << "hello boy ******************************************* FetchControlNodeParameter";
  return parameters;
}

bool IsCallNode(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  auto inputs = cnode->inputs();
  return inputs[0]->isa<CNode>() || (inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(inputs[0]));
}

FuncGraphPtr GetFuncGraphFromPartial(const AnfNodePtr &node) {
  auto partial_inputs = node->cast<CNodePtr>()->inputs();
  return GetValueNode<FuncGraphPtr>(partial_inputs[1]);
}

std::vector<FuncGraphPtr> GetFuncGraphbyCallNode(const CNodePtr &node) {
  std::vector<FuncGraphPtr> func_graphs;
  auto call_inputs = node->inputs();
  // call
  if (call_inputs[0]->isa<CNode>()) {
    auto cnode = call_inputs[0]->cast<CNodePtr>();
    auto cnode_inputs = cnode->inputs();
    // switch
    if (AnfAlgo::CheckPrimitiveType(cnode, prim::kPrimSwitch)) {
      for (size_t i = 2; i < cnode_inputs.size(); ++i) {
        // partial
        if (IsPrimitiveCNode(cnode_inputs[i], prim::kPrimPartial)) {
          func_graphs.emplace_back(GetFuncGraphFromPartial(cnode_inputs[i]));
        }
      }
    } else if (AnfAlgo::CheckPrimitiveType(cnode, prim::kPrimSwitchLayer) &&
               AnfAlgo::CheckPrimitiveType(cnode_inputs[2], prim::kPrimMakeTuple)) {
      auto tuple_inputs = cnode_inputs[2]->cast<CNodePtr>()->inputs();
      for (size_t i = 1; i < tuple_inputs.size(); ++i) {
        if (AnfAlgo::CheckPrimitiveType(tuple_inputs[i], prim::kPrimPartial)) {
          func_graphs.emplace_back(GetFuncGraphFromPartial(cnode_inputs[i]));
        } else if (IsValueNode<FuncGraph>(tuple_inputs[i])) {
          func_graphs.emplace_back(GetValueNode<FuncGraphPtr>(tuple_inputs[i]));
        }
      }
    } else {
      MS_LOG(EXCEPTION) << "Unable to identify call node" << node->DebugString();
    }
  } else if (call_inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(call_inputs[0])) {
    func_graphs.emplace_back(GetValueNode<FuncGraphPtr>(call_inputs[0]));
  } else {
    MS_LOG(EXCEPTION) << "Unable to identify call node" << node->DebugString();
  }
  return func_graphs;
}

std::vector<AnfNodePtr> GetFuncGraphOutput(const FuncGraphPtr &func_graph, std::vector<AnfNodePtr> &call_nodes) {
  std::vector<AnfNodePtr> outputs;
  auto output = func_graph->output();
  auto real_output = AnfAlgo::VisitKernelWithReturnType(output, 0);
  if (find(call_nodes.begin(), call_nodes.end(), real_output.first) != call_nodes.end()) {
    return outputs;
  }
  if (!IsCallNode(real_output.first)) {
    outputs.push_back(real_output.first);
    return outputs;
  }

  call_nodes.push_back(real_output.first);
  auto call_cnode = real_output.first->cast<CNodePtr>();
  std::vector<FuncGraphPtr> func_graphs = GetFuncGraphbyCallNode(call_cnode);
  for (const auto &func_graph : func_graphs) {
    /*
    if (func_graph->output()->isa<Parameter>()) {
      auto inputs = call_cnode->inputs();
      outputs.push_back(inputs[0]);    
    }*/
    auto single_outputs = GetFuncGraphOutput(func_graph, call_nodes);
    outputs.insert(outputs.end(), single_outputs.begin(), single_outputs.end());
  }
  return outputs;
}

std::vector<AnfNodePtr> GetAllBranchOutputs(const FuncGraphPtr &func_graph) {
  std::vector<AnfNodePtr> call_nodes;
  return GetFuncGraphOutput(func_graph, call_nodes);
}


void GetFrontToFrontParameterMap(const GraphCompilerInfo &graph_compiler_info,
                                 std::unordered_map<AnfNodePtr, std::vector<AnfNodePtr>> *front_to_front_parameter,
                                 std::unordered_map<AnfNodePtr, std::vector<AnfNodePtr>> *format_to_real_parameter) {
  auto call_input_parse = [front_to_front_parameter, format_to_real_parameter](
                            const std::vector<AnfNodePtr> &parameters,
                                                     const std::vector<AnfNodePtr> &call_inputs,
                                                     const size_t call_input_start_pos) {
    for (size_t i = 0; i < call_inputs.size(); ++i) {
      if (call_inputs[i]->isa<Parameter>()) {
        (*front_to_front_parameter)[call_inputs[i]].push_back(parameters[i + call_input_start_pos]);
        (*format_to_real_parameter)[parameters[i + call_input_start_pos]].push_back(call_inputs[i]);
      }
    }
  };

  auto partial_input_parse = [call_input_parse, front_to_front_parameter, format_to_real_parameter](
                               const AnfNodePtr &partial_node,
                                                                          const std::vector<AnfNodePtr> &call_inputs) {
    MS_LOG(ERROR) << "hello boy ************************************* parse a partial node:"
                  << AnfAlgo::GetNodeDebugString(partial_node);
    auto cnode = partial_node->cast<CNodePtr>();
    auto inputs = cnode->inputs();
    auto func_graph = GetValueNode<FuncGraphPtr>(inputs[kPartialFuncGraphPos]);
    auto parameters = func_graph->parameters();
    for (size_t i = kPartialInputStartPos; i < inputs.size(); ++i) {
      if (inputs[i]->isa<Parameter>()) {
        (*front_to_front_parameter)[inputs[i]].push_back(parameters[i - kPartialInputStartPos]);
        (*format_to_real_parameter)[parameters[i - kPartialInputStartPos]].push_back(inputs[i]);
      }
    }
    call_input_parse(parameters, call_inputs, inputs.size() - kPartialInputStartPos);
  };

  auto switch_input_parse = [&](const AnfNodePtr &switch_node, const std::vector<AnfNodePtr> &call_inputs) {
    MS_LOG(ERROR) << "hello boy ************************************* parse a partial node:"
                  << AnfAlgo::GetNodeDebugString(switch_node);
    CNodePtr cnode = switch_node->cast<CNodePtr>();
    auto switch_inputs = cnode->inputs();
    if (AnfAlgo::CheckPrimitiveType(switch_node, prim::kPrimSwitch)) {
      if (AnfAlgo::CheckPrimitiveType(switch_inputs[kSwitchTrueBranchPos], prim::kPrimPartial)) {
        partial_input_parse(switch_inputs[kSwitchTrueBranchPos], call_inputs);
        partial_input_parse(switch_inputs[kSwitchFalseBranchPos], call_inputs);
      }
    } else {
      auto tuple_node = switch_inputs[kSwitchLayerBranchPos]->cast<CNodePtr>();
      auto tuple_inputs = tuple_node->inputs();
      for (const auto &input : tuple_inputs) {
        if (AnfAlgo::CheckPrimitiveType(input, prim::kPrimPartial)) {
          partial_input_parse(input, call_inputs);
        } else {
          auto func_graph = GetValueNode<FuncGraphPtr>(input);
          call_input_parse(func_graph->parameters(), call_inputs, 0);
        }
      }
    }
  };

  for (const auto &node : graph_compiler_info.control_nodes_) {
    CNodePtr cnode = node->cast<CNodePtr>();
    auto inputs = cnode->inputs();
    if (inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(inputs[0])) {
      auto func_graph = GetValueNode<FuncGraphPtr>(inputs[0]);
      auto parameters = func_graph->parameters();
      for (size_t i = kCallInputStartPos; i < inputs.size(); ++i) {
        if (inputs[i]->isa<Parameter>()) {
          (*front_to_front_parameter)[inputs[i]].push_back(parameters[i - kCallInputStartPos]);
          (*format_to_real_parameter)[parameters[i - kCallInputStartPos]].push_back(inputs[i]);
        }
      }
    } else if (inputs[0]->isa<CNode>()) {
      if ((!AnfAlgo::CheckPrimitiveType(inputs[0], prim::kPrimSwitch)) &&
          (!AnfAlgo::CheckPrimitiveType(inputs[0], prim::kPrimSwitchLayer))) {
        MS_LOG(EXCEPTION) << "First input node of call node is not switch, node:"
                          << AnfAlgo::GetNodeDebugString(inputs[0]);
      }
      std::vector<AnfNodePtr> call_inputs;
      call_inputs.assign(inputs.begin() + kCallInputStartPos, inputs.end());
      switch_input_parse(inputs[0], call_inputs);
    }
  }
}


GraphScheduler::~GraphScheduler() {
  // Global maps clear.
  device_tensor_to_actor_.clear();
  actor_to_host_queue_.clear();
  actors_.clear();

  // Local maps clear.
  actor_name_to_actor_.clear();
  graph_output_to_actor_.clear();
}
static std::map<std::string, std::string> names;
void GraphScheduler::GetActorSetName(ActorSetPtr actor_set) {
  static int pos = 0;
  for_each(actor_set->data_source_actors_.begin(), actor_set->data_source_actors_.end(),
           [](DataSourceActorPtr actor) { names[actor->GetAID().Name()] = "node_" + std::to_string(pos++); });
  for_each(actor_set->kernel_actors_.begin(), actor_set->kernel_actors_.end(),
           [](KernelActorPtr actor) { names[actor->GetAID().Name()] = "node_" + std::to_string(pos++); });
  for_each(actor_set->switch_actors_.begin(), actor_set->switch_actors_.end(),
           [](SwitchActorPtr actor) { names[actor->GetAID().Name()] = "node_" + std::to_string(pos++); });
  for_each(actor_set->gather_actors_.begin(), actor_set->gather_actors_.end(),
           [](GatherActorPtr actor) { names[actor->GetAID().Name()] = "node_" + std::to_string(pos++); });
  if (actor_set->loop_count_actor_) {
    names[actor_set->loop_count_actor_->GetAID().Name()] = "node_" + std::to_string(pos++);
  }
  if (actor_set->output_actor_) {
    names[actor_set->output_actor_->GetAID().Name()] = "node_" + std::to_string(pos++);
  }
  for (auto name : names) {
    MS_LOG(ERROR) << "hello boy ****************** name:" << name.second << "  aid:" << name.first;
  }
}
void GraphScheduler::PrintActorSet(ActorSetPtr actor_set) {
  for_each(actor_set->data_source_actors_.begin(), actor_set->data_source_actors_.end(), [](DataSourceActorPtr actor) {
    MS_LOG(ERROR) << "hello boy ****************** source actor:" << names[actor->GetAID().Name()];
    for_each(actor->output_op_arrows_.begin(), actor->output_op_arrows_.end(), [=](OpArrowPtr arrow) {
      MS_LOG(ERROR) << "hello boy ****************** source actor op:" << names[actor->GetAID().Name()]
                    << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                    << " index:" << arrow->to_input_index_;
    });
    for_each(actor->output_result_arrows_.begin(), actor->output_result_arrows_.end(), [=](OpArrowPtr arrow) {
      MS_LOG(ERROR) << "hello boy ****************** source actor result:" << names[actor->GetAID().Name()]
                    << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                    << " index:" << arrow->to_input_index_;
    });
  });
  for_each(actor_set->kernel_actors_.begin(), actor_set->kernel_actors_.end(), [](KernelActorPtr actor) {
    MS_LOG(ERROR) << "hello boy ****************** kernel actor:" << names[actor->GetAID().Name()];
    MS_LOG(ERROR) << "hello boy ****************** kernel actor input num:" << actor->input_datas_num_;

    for_each(actor->output_op_arrows_.begin(), actor->output_op_arrows_.end(), [=](OpArrowPtr arrow) {
      MS_LOG(ERROR) << "hello boy ****************** kernel actor op:" << names[actor->GetAID().Name()]
                    << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                    << " index:" << arrow->to_input_index_;
    });
    for_each(actor->output_op_controls_.begin(), actor->output_op_controls_.end(),
             [=](AID aid) { MS_LOG(ERROR) << "hello boy ****************** kernel actor control send to:" << aid; });
    for_each(actor->output_result_arrows_.begin(), actor->output_result_arrows_.end(), [=](OpArrowPtr arrow) {
      MS_LOG(ERROR) << "hello boy ****************** kernel actor result:" << names[actor->GetAID().Name()]
                    << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                    << " index:" << arrow->to_input_index_;
    });
  });

  for_each(actor_set->gather_actors_.begin(), actor_set->gather_actors_.end(), [](GatherActorPtr actor) {
    MS_LOG(ERROR) << "hello boy ****************** gather actor:" << names[actor->GetAID().Name()];
    MS_LOG(ERROR) << "hello boy ****************** gather actor input num:" << actor->input_datas_num_;

    for_each(actor->output_op_arrows_.begin(), actor->output_op_arrows_.end(), [=](OpArrowPtr arrow) {
      MS_LOG(ERROR) << "hello boy ****************** gather actor op:" << names[actor->GetAID().Name()]
                    << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                    << " index:" << arrow->to_input_index_;
    });
    for_each(actor->output_op_controls_.begin(), actor->output_op_controls_.end(),
             [=](AID aid) { MS_LOG(ERROR) << "hello boy ****************** gather actor control send to:" << aid; });
    for_each(actor->output_result_arrows_.begin(), actor->output_result_arrows_.end(), [=](OpArrowPtr arrow) {
      MS_LOG(ERROR) << "hello boy ****************** gather actor result:" << names[actor->GetAID().Name()]
                    << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                    << " index:" << arrow->to_input_index_;
    });
    for_each(actor->front_to_backend_parameter_.begin(), actor->front_to_backend_parameter_.end(),
             [=](const auto &pair) {
               for_each(pair.second.begin(), pair.second.end(), [=](const auto &backend) {
                 MS_LOG(ERROR) << "hello boy ****************** gather actor front to backend, front:"
                               << AnfAlgo::GetNodeDebugString(pair.first)
                               << " backend:" << AnfAlgo::GetNodeDebugString(backend.first);
               });
             });
  });

  for_each(actor_set->switch_actors_.begin(), actor_set->switch_actors_.end(), [](SwitchActorPtr actor) {
    MS_LOG(ERROR) << "hello boy ****************** switch actor:" << names[actor->GetAID().Name()];
    for_each(actor->output_branch_arrows_.begin(), actor->output_branch_arrows_.end(), [=](auto branch) {
      MS_LOG(ERROR) << "hello boy ****************** switch actor:" << names[actor->GetAID().Name()] << " op branch";
      for_each(branch.begin(), branch.end(), [=](auto arrow) {
        MS_LOG(ERROR) << "hello boy ****************** switch actor:" << names[actor->GetAID().Name()]
                      << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                      << " index:" << arrow->to_input_index_;
      });
    });
    MS_LOG(ERROR) << "hello boy ****************** switch actor:" << names[actor->GetAID().Name()];
    for_each(actor->output_result_arrows_.begin(), actor->output_result_arrows_.end(), [=](auto branch) {
      MS_LOG(ERROR) << "hello boy ****************** switch actor:" << names[actor->GetAID().Name()]
                    << " result branch";
      for_each(branch.begin(), branch.end(), [=](auto arrow) {
        MS_LOG(ERROR) << "hello boy ****************** switch actor:" << names[actor->GetAID().Name()]
                      << " index:" << arrow->from_output_index_ << " send to:" << names[arrow->to_op_id_.Name()]
                      << " index:" << arrow->to_input_index_;
      });
    });
    for (const auto &inputs : actor->input_to_from_node_) {
      for (const auto &input : inputs.second) {
        MS_LOG(ERROR) << "hello boy ****************** switch actor input:" << AnfAlgo::GetNodeDebugString(inputs.first)
                      << " from node:" << AnfAlgo::GetNodeDebugString(input.first) << " index:" << input.second;
      }
    }
  });
}
void GraphScheduler::Initialize() {
  // Local maps and vcetors clear.
  graph_output_to_actor_.clear();
  copy_actors_.clear();

  if (init_) {
    return;
  }
  init_ = true;

  auto actorMgr = ActorMgr::GetActorMgrRef();
  MS_EXCEPTION_IF_NULL(actorMgr);

  // Create the thread pool of actor runtime.
  auto max_thread_num = GetMaxThreadNum();
  MS_LOG(INFO) << "Max available thread number: " << max_thread_num;
  actorMgr->Initialize(max_thread_num);

  // Create memory manager actor.
  auto memory_manager_actor = std::make_shared<MemoryManagerActor>();
  MS_EXCEPTION_IF_NULL(memory_manager_actor);
  memory_manager_aid_ = memory_manager_actor->GetAID();
  // Schedule memory manager actor, bind single thread to response to memory alloc and free quickly.
  auto base_actor = static_cast<ActorReference>(memory_manager_actor);
  (void)actorMgr->Spawn(base_actor, false);
}

ActorSet *GraphScheduler::Transform(const GraphCompilerInfo &graph_compiler_info, GraphExecutionStrategy strategy) {
  MS_LOG(INFO) << "Graph(" << graph_compiler_info.name_ << ") transforms actor begin.";
  if (graph_compiler_info.graphs_.size() == 0) {
    MS_LOG(EXCEPTION) << "The number of graphs is zero.";
  }
  if (graph_compiler_info.graphs_.size() != graph_compiler_info.device_contexts_.size()) {
    MS_LOG(EXCEPTION) << "The number of graphs is not equal to the number of device contexts.";
  }
  Initialize();

  PersistDeviceTensor(graph_compiler_info);

  FrontToBackendNodeWithContext front_to_backend_parameter;
  GetFrontToBackendParameterMap(graph_compiler_info, &front_to_backend_parameter);
  for (const auto &node_pair : front_to_backend_parameter) {
    MS_LOG(ERROR) << "hello boy ************************************** front to backend, front:"
                  << AnfAlgo::GetNodeDebugString(node_pair.first)
                  << " end:" << AnfAlgo::GetNodeDebugString(node_pair.second.first);
  }

  const auto &actor_set = Build(graph_compiler_info, front_to_backend_parameter, strategy);

  FetchGatherActorBackendNode(graph_compiler_info, front_to_backend_parameter);

  CacheGraphOutputToActor(graph_compiler_info);
  GetActorSetName(actor_set);
  Link(actor_set.get(), graph_compiler_info, front_to_backend_parameter, strategy);
  // The copy actors are built in the link, so need push into the actor set after link.
  actor_set->copy_actors_ = copy_actors_;

  actors_.emplace(actor_set->name_, actor_set);

  DumpActor(actor_set.get(), graph_compiler_info);
  PrintActorSet(actor_set);

  MS_LOG(ERROR) << "hello boy *************************************************** Transform";
  if (!CheckActorValid(actor_set.get(), strategy)) {
    MS_LOG(EXCEPTION) << "The actor set of " << graph_compiler_info.name_ << " is invalid.";
  }

  MS_LOG(ERROR) << "hello boy *************************************************** Transform";
  MS_LOG(INFO) << "Graph(" << graph_compiler_info.name_ << ") transforms actor end.";
  return actor_set.get();
}

void GraphScheduler::Schedule(const ActorSet *actor_set) {
  MS_EXCEPTION_IF_NULL(actor_set);
  std::vector<ActorReference> actors;

  // Collect actors.
  for (auto &data_source_actor : actor_set->data_source_actors_) {
    MS_EXCEPTION_IF_NULL(data_source_actor);
    actors.emplace_back(static_cast<ActorReference>(data_source_actor));
  }
  for (auto &kernel_actor : actor_set->kernel_actors_) {
    MS_EXCEPTION_IF_NULL(kernel_actor);
    actors.emplace_back(static_cast<ActorReference>(kernel_actor));
  }
  for (auto &switch_actor : actor_set->switch_actors_) {
    MS_EXCEPTION_IF_NULL(switch_actor);
    actors.emplace_back(static_cast<ActorReference>(switch_actor));
  }
  for (auto &gather_actor : actor_set->gather_actors_) {
    MS_EXCEPTION_IF_NULL(gather_actor);
    actors.emplace_back(static_cast<ActorReference>(gather_actor));
  }
  for (auto &copy_actor : actor_set->copy_actors_) {
    MS_EXCEPTION_IF_NULL(copy_actor);
    actors.emplace_back(static_cast<ActorReference>(copy_actor));
  }
  if (actor_set->loop_count_actor_ != nullptr) {
    actors.emplace_back(static_cast<ActorReference>(actor_set->loop_count_actor_));
  }
  if (actor_set->output_actor_ != nullptr) {
    actors.emplace_back(static_cast<ActorReference>(actor_set->output_actor_));
  }

  // Schedule actors.
  auto actorMgr = ActorMgr::GetActorMgrRef();
  MS_EXCEPTION_IF_NULL(actorMgr);
  for (auto actor : actors) {
    (void)actorMgr->Spawn(actor);
  }
}

void GraphScheduler::PrepareDataForHostDataSourceActor(HostQueueDataSourceActor *actor, const AnfNodePtr &node,
                                                       const TensorPtr &tensor, std::vector<TensorPtr> *host_tensors) {
  MS_EXCEPTION_IF_NULL(actor);

  if (std::dynamic_pointer_cast<DeviceTensor>(tensor->device_address()) != nullptr) {
    return;
  }

  // Fill the host tensors for non weighted parameters.
  const auto &iter = actor->data_node_position_map_.find(node);
  if (iter != actor->data_node_position_map_.end()) {
    (*host_tensors)[iter->second] = tensor;
  }
}

void GraphScheduler::PrepareRun(const ActorSet *actor_set, const GraphCompilerInfo &graph_compiler_info,
                                const std::vector<std::vector<TensorPtr>> &input_tensors) {
  MS_EXCEPTION_IF_NULL(actor_set);
  std::vector<TensorPtr> host_tensors;
  std::string actor_name = actor_set->name_ + "_HostDSActor";
  const auto &host_data_source_actor = dynamic_cast<HostQueueDataSourceActor *>(FetchActor(actor_name));
  if (host_data_source_actor != nullptr) {
    host_tensors.resize(host_data_source_actor->data_nodes_.size());
  }
  MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
  for (size_t i = 0; i < graph_compiler_info.graphs_.size(); ++i) {
    const auto &graph = graph_compiler_info.graphs_[i];
    const auto &device_context = graph_compiler_info.device_contexts_[i];
    MS_EXCEPTION_IF_NULL(graph);

    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    // 1.Prepare the data of device tensor store(value nodes of graph).
    for (const auto &value_node : graph->graph_value_nodes()) {
      if (AnfAlgo::OutputAddrExist(value_node, 0)) {
        PrepareDataForValueNode(value_node, device_context);
      }
    }

    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    // 1.Prepare the data of device tensor store(weights of graph), and fill host tensors for non weighted parameters.
    const auto &input_nodes = graph->input_nodes();
    const auto &tensors = input_tensors[i];
    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    for (size_t j = 0; j < input_nodes.size(); ++j) {
      MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
      const auto &input_node = input_nodes[j];
      const auto &input_tensor = tensors[j];
      MS_EXCEPTION_IF_NULL(input_node);
      if (IsPersistentDeviceTensor(input_node)) {
        // Prepare the device data for weights.
        MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
        PrepareDataForWeightNode(input_node, input_tensor, device_context, graph);
      } else if (IsHostQueueDSActor(input_node, graph, graph_compiler_info.origin_parameters_order_)) {
        MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
        PrepareDataForHostDataSourceActor(host_data_source_actor, input_node, input_tensor, &host_tensors);
      }
      MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    }

    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    // 2.Prepare the continuous memory for communication kernel.
    for (const auto &kernel : graph->execution_order()) {
      if (AnfAlgo::IsCommunicationOp(kernel)) {
        AllocateContinuousMemoryForInput(kernel, device_context, graph->is_all_nop_node());
        AllocateContinuousMemoryForOutput(kernel, device_context);
      }
    }
  }

  MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
  std::vector<AnfNodePtr> control_node_parameters = FetchControlNodeParameter(graph_compiler_info.control_nodes_);
  const auto &tensors = input_tensors.back();
  const auto &parameters = graph_compiler_info.origin_parameters_order_;
  MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
  for (size_t j = 0; j < control_node_parameters.size(); ++j) {
    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    const auto &input_node = control_node_parameters[j];
    const auto &input_tensor = tensors[j];
    MS_EXCEPTION_IF_NULL(input_node);
    if (IsPersistentDeviceTensor(input_node)) {
      MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    } else if (find(parameters.begin(), parameters.end(), input_node) != parameters.end()) {
      MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
      PrepareDataForHostDataSourceActor(host_data_source_actor, input_node, input_tensor, &host_tensors);
    }
    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
  }

  MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
  // 3.Prepare the data of host tensor queue(non weighted parameters of graph).
  if (host_data_source_actor != nullptr) {
    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    const auto &host_tensor_queue = FetchHostQueue(actor_set->name_);
    MS_EXCEPTION_IF_NULL(host_tensor_queue);
    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
    host_tensor_queue->PushData(host_tensors);
    MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
  }
  MS_LOG(ERROR) << "hello boy *************************************************** PrepareRun";
}

bool GraphScheduler::Run(const ActorSet *actor_set, GraphExecutionStrategy strategy,
                         const std::vector<TensorPtr> *input_tensors) {
  MS_LOG(ERROR) << "hello boy *************************************************** Run";
  MS_EXCEPTION_IF_NULL(actor_set);
  // Construct OpContext.
  OpContext<DeviceTensor> op_context;
  uuids::uuid sequential_num;
  std::vector<Promise<int>> result(1);
  // Step mode does not need sequential number.
  op_context.sequential_num_ = (strategy == GraphExecutionStrategy::kPipeline) ? &sequential_num : nullptr;
  op_context.results_ = &result;
  MS_LOG(ERROR) << "hello boy *************************************************** Run";

  // Trigger no input kernel actor running.
  for (auto &no_input_kernel_actor : actor_set->no_input_kernel_actors_) {
    MS_EXCEPTION_IF_NULL(no_input_kernel_actor);
    Async(no_input_kernel_actor->GetAID(), &KernelActor::RunOpControl, nullptr, &op_context);
  }

  MS_LOG(ERROR) << "hello boy *************************************************** Run";
  // Trigger data source actor running.
  for (auto &data_source_actor : actor_set->data_source_actors_) {
    MS_EXCEPTION_IF_NULL(data_source_actor);
    Async(data_source_actor->GetAID(), &DataSourceActor::FetchData, &op_context);
  }

  MS_LOG(ERROR) << "hello boy *************************************************** Run";
  // Trigger kernel actor running in the step execution strategy.
  if (strategy == GraphExecutionStrategy::kStep) {
    MS_EXCEPTION_IF_NULL(input_tensors);
    for (auto &kernel_actor : actor_set->kernel_actors_) {
      MS_EXCEPTION_IF_NULL(kernel_actor);
      Async(kernel_actor->GetAID(), &KernelActor::RunOpControlWithInputTensor, nullptr, &op_context, input_tensors);
    }
  }

  MS_LOG(ERROR) << "hello boy *************************************************** Run";
  // Get the run result.
  auto result_future = result[0].GetFuture();
  result_future.Wait();
  if (!result_future.IsOK()) {
    return false;
  }

  MS_LOG(ERROR) << "hello boy *************************************************** Run";
  return true;
}

ActorSet *GraphScheduler::Fetch(const ActorInfo &actor_info) const {
  auto iter = actors_.find(actor_info);
  if (iter != actors_.end()) {
    return iter->second.get();
  } else {
    MS_LOG(ERROR) << "Can't find the actors map of " << actor_info;
    return nullptr;
  }
}

ActorSetPtr GraphScheduler::Build(const GraphCompilerInfo &graph_compiler_info,
                                  const FrontToBackendNodeWithContext &front_to_backend_parameter,
                                  GraphExecutionStrategy strategy) {
  auto actor_set = std::make_shared<ActorSet>(graph_compiler_info.name_);
  MS_EXCEPTION_IF_NULL(actor_set);

  auto host_queue = std::make_shared<HostTensorQueue>();
  actor_to_host_queue_.emplace(actor_set->name_, host_queue);
  actor_set->data_source_actors_ = BuildDataSourceActor(graph_compiler_info, front_to_backend_parameter, host_queue);
  actor_set->kernel_actors_ = BuildKernelActor(graph_compiler_info);
  actor_set->loop_count_actor_ = BuildLoopCountActor(graph_compiler_info, strategy);
  actor_set->output_actor_ = BuildOutputActor(graph_compiler_info, strategy);
  actor_set->switch_actors_ = BuildSwitchActor(graph_compiler_info);
  actor_set->gather_actors_ = BuildGatherActor(graph_compiler_info, front_to_backend_parameter);

  return actor_set;
}

void GraphScheduler::CacheGraphOutputToActor(const GraphCompilerInfo &graph_compiler_info) {
  for (const auto &graph : graph_compiler_info.graphs_) {
    MS_EXCEPTION_IF_NULL(graph);
    const auto &outputs = AnfAlgo::GetAllOutput(graph->output(), {prim::kPrimTupleGetItem});
    for (const auto &output : outputs) {
      const auto &output_with_index = AnfAlgo::VisitKernelWithReturnType(output, 0, false);
      auto output_kernel = output_with_index.first;
      MS_EXCEPTION_IF_NULL(output_kernel);
      const auto &front_node = graph->GetFrontAnfByBackendAnf(output_kernel);
      if (front_node == nullptr) {
        continue;
      }

      auto actor_output_index = output_with_index.second;
      auto origin_output_with_index = KernelWithIndex(front_node, actor_output_index);
      OpActor<DeviceTensor> *actor = nullptr;
      if (IsPersistentDeviceTensor(output_kernel)) {
        MS_LOG(INFO) << "The graph " << graph->graph_id() << " output node:" << output_kernel->fullname_with_scope()
                     << " is device tensor store.";
        continue;
      } else if (IsGatherActor(front_node, actor_name_to_actor_)) {
        actor = FetchActor(front_node->func_graph()->ToString());
        actor_output_index = dynamic_cast<GatherActor *>(actor)->FetchDataNodePosition(front_node);
        MS_LOG(ERROR) << "hello boy ********************************************** node:"
                      << AnfAlgo::GetNodeDebugString(front_node) << " is a gather actor, index:" << actor_output_index;
      } else if (IsKernelActor(output_kernel)) {
        actor = FetchActor(output_kernel->fullname_with_scope());
      } else if (IsDeviceQueueDSActor(output_kernel)) {
        std::string actor_name = graph_compiler_info.name_ + "_DeviceDSActor" + "_" + std::to_string(graph->graph_id());
        actor = FetchActor(actor_name);
      } else if (IsHostQueueDSActor(output_kernel, graph, graph_compiler_info.origin_parameters_order_)) {
        actor = FetchActor(graph_compiler_info.name_ + "_HostDSActor");
        const auto &host_ds_actor = dynamic_cast<HostQueueDataSourceActor *>(actor);
        MS_EXCEPTION_IF_NULL(host_ds_actor);
        // Get the position of output kernel in the data source actor.
        actor_output_index = host_ds_actor->FetchDataNodePosition(output_kernel);
      } else {
        MS_LOG(WARNING) << "Invalid graph output node:" << output_kernel->fullname_with_scope();
        continue;
      }

      MS_EXCEPTION_IF_NULL(actor);
      MS_LOG(INFO) << "Cache the graph " << graph->graph_id() << " output node:" << output_kernel->fullname_with_scope()
                   << " to actor:" << actor->GetAID().Name() << " with output index:" << actor_output_index;
      graph_output_to_actor_.emplace(origin_output_with_index, GraphOutputPair(actor, actor_output_index));
    }
  }
}

void GraphScheduler::Link(ActorSet *actor_set, const GraphCompilerInfo &graph_compiler_info,
                          const FrontToBackendNodeWithContext &front_to_backend_parameter,
                          GraphExecutionStrategy strategy) {
  MS_EXCEPTION_IF_NULL(actor_set);
  std::vector<KernelActor *> auto_monad_actors;

  // Foreach the execution order to link the actors.
  for (size_t index = 0; index < graph_compiler_info.graphs_.size(); ++index) {
    const auto &graph = graph_compiler_info.graphs_[index];
    MS_EXCEPTION_IF_NULL(graph);
    auto execution_order = graph->execution_order();
    for (auto &kernel : execution_order) {
      if (!IsKernelActor(kernel)) {
        continue;
      }
      const auto &kernel_actor = dynamic_cast<KernelActor *>(FetchActor(kernel->fullname_with_scope()));
      MS_EXCEPTION_IF_NULL(kernel_actor);

      for (size_t i = 0; i < AnfAlgo::GetInputNum(kernel); ++i) {
        auto input_node = AnfAlgo::GetInputNode(kernel, i);
        // Link the control arrows of kernel actor by the auto monad, the inputs include monad node.
        LinkControlArrowByAutoMonad(kernel_actor, input_node);
        if (HasAbstractMonad(input_node)) {
          auto_monad_actors.emplace_back(kernel_actor);
          continue;  // No data arrow for monad input.
        }

        KernelWithIndex from_kernel_with_output_idx = AnfAlgo::VisitKernelWithReturnType(input_node, 0, false);
        KernelWithIndex to_kernel_with_input_idx = std::make_pair(kernel, i);
        const auto &tensor = FetchInputTensor(graph_compiler_info, index, i);
        // The gather of linking data allows of kernel by the different from kernel type.
        LinkDataArrow(graph_compiler_info, actor_set, graph, from_kernel_with_output_idx, to_kernel_with_input_idx,
                      tensor);
      }
    }
  }

  for (const auto &aa : front_to_backend_parameter) {
    MS_LOG(ERROR) << "hello boy ******************************************** front:"
                  << AnfAlgo::GetNodeDebugString(aa.first) << " end:" << AnfAlgo::GetNodeDebugString(aa.second.first);
  }

  for (const auto &node : graph_compiler_info.control_nodes_) {
    MS_LOG(ERROR) << "hello boy ********************************************** handle node:"
                  << AnfAlgo::GetNodeDebugString(node);
    CNodePtr cnode = node->cast<CNodePtr>();
    auto inputs = cnode->inputs();
    if (AnfAlgo::CheckPrimitiveType(node, prim::kPrimSwitch) ||
        AnfAlgo::CheckPrimitiveType(node, prim::kPrimSwitchLayer)) {
      auto actor = actor_name_to_actor_[node->fullname_with_scope()];
      MS_LOG(ERROR) << "hello boy ********************************************** Link switch actor:"
                    << node->fullname_with_scope();
      LinkDataArrowForSwitchActor(graph_compiler_info, front_to_backend_parameter, dynamic_cast<SwitchActor *>(actor));
      MS_LOG(ERROR) << "hello boy ********************************************** handle end";
    } else if (inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(inputs[0])) {
      auto func_graph = GetValueNode<FuncGraphPtr>(inputs[0]);
      auto actor = actor_name_to_actor_[func_graph->ToString()];
      for (size_t i = kCallInputStartPos; i < inputs.size(); ++i) {
        LinkDataArrowForActorInput(graph_compiler_info, front_to_backend_parameter, inputs[i], actor,
                                   i - kCallInputStartPos);
      }
    } else if (inputs[0]->isa<CNode>()) {
      if ((!AnfAlgo::CheckPrimitiveType(inputs[0], prim::kPrimSwitch)) &&
          (!AnfAlgo::CheckPrimitiveType(inputs[0], prim::kPrimSwitchLayer))) {
        MS_LOG(EXCEPTION) << "First input node of call node is not switch, node:"
                          << AnfAlgo::GetNodeDebugString(inputs[0]);
      }
      auto switch_op_actor = FetchActor(inputs[0]->fullname_with_scope());
      if (switch_op_actor == nullptr) {
        MS_LOG(EXCEPTION) << "Cannot find actor of switch node:" << AnfAlgo::GetNodeDebugString(inputs[0]);
      }
      auto switch_actor = dynamic_cast<SwitchActor *>(switch_op_actor);
      for (size_t i = kCallInputStartPos; i < inputs.size(); ++i) {
        switch_actor->AddCommonInput(inputs[i]);
        auto pos = switch_actor->FetchDataNodePosition(inputs[i]);
        LinkDataArrowForActorInput(graph_compiler_info, front_to_backend_parameter, inputs[i], switch_actor,
                                   pos - kCallInputStartPos);
      }
    }
  }
  MS_LOG(ERROR) << "hello boy ********************************************** link";

  LinkBranchArrowForGatherActor(graph_compiler_info, actor_set);
  MS_LOG(ERROR) << "hello boy ********************************************** link";

  // Link the control arrows of kernel actors.
  LinkControlArrowForKernelActor(&(actor_set->kernel_actors_), actor_set->loop_count_actor_.get(), strategy);

  // Link the control arrows of gather actors.
  LinkControlArrowForGatherActor(&(actor_set->gather_actors_), actor_set->loop_count_actor_.get());
  MS_LOG(ERROR) << "hello boy ********************************************** link";
  // Auto monad actor may modify the device tensor store.
  LinkDeviceTensorStoreForAutoMonadActor(auto_monad_actors);

  MS_LOG(ERROR) << "hello boy ********************************************** link";
  // BuildNoInputKernelActor depends on whether kernel actors have input, so must be behind the link of kernel actors.
  actor_set->no_input_kernel_actors_ = BuildNoInputKernelActor(actor_set);

  MS_LOG(ERROR) << "hello boy ********************************************** link";
  // Link the control arrows of loop count actor, which depends on the no input kernel actors.
  LinkControlArrowForLoopCountActor(actor_set, strategy);

  MS_LOG(ERROR) << "hello boy ********************************************** link";
  // Link the output result arrows for output actors.
  LinkOutputResultArrowForOutputActor(actor_set, graph_compiler_info);
}

std::vector<DataSourceActorPtr> GraphScheduler::BuildDataSourceActor(
  const GraphCompilerInfo &graph_compiler_info, const FrontToBackendNodeWithContext &front_to_backend_parameter,
  const HostTensorQueuePtr &host_queue) {
  std::vector<DataSourceActorPtr> data_source_actors;
  HostQueueDSActorPtr host_queue_ds_actor = nullptr;
  size_t data_node_position = 0;
  std::unordered_map<AnfNodePtr, size_t> front_node_position_temp_map;

  MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
  for (size_t i = 0; i < graph_compiler_info.graphs_.size(); ++i) {
    const auto &graph = graph_compiler_info.graphs_[i];
    const auto &device_context = graph_compiler_info.device_contexts_[i];
    MS_EXCEPTION_IF_NULL(graph);
    // Build host queue data source actor.
    const std::vector<AnfNodePtr> &input_nodes = graph->input_nodes();
    const std::vector<TensorPtr> *input_tensors = nullptr;
    std::vector<TensorPtr> tensors_without_value_node;

    if (graph_compiler_info.input_tensors_.size() != 0) {
      // Erase value node tensor.
      EraseValueNodeTensor(graph_compiler_info.tensors_mask_[i], graph_compiler_info.input_tensors_[i],
                           &tensors_without_value_node);
      if (tensors_without_value_node.size() != input_nodes.size()) {
        MS_LOG(EXCEPTION) << "Tensor input:" << tensors_without_value_node.size()
                          << " is not equal graph inputs:" << input_nodes.size();
      }
      input_tensors = &tensors_without_value_node;
    }

    for (size_t j = 0; j < input_nodes.size(); j++) {
      const auto &input_node = input_nodes[j];
      MS_EXCEPTION_IF_NULL(input_node);
      if (IsHostQueueDSActor(input_node, graph, graph_compiler_info.origin_parameters_order_)) {
        // There is device address in tensor, indicating the input tensor is certain kernel's output,
        // so it's unnecessary to put the input node to host queue data source actor.
        bool tensor_has_device_address =
          input_tensors != nullptr &&
          (std::dynamic_pointer_cast<DeviceTensor>((*input_tensors)[j]->device_address()) != nullptr);
        if (tensor_has_device_address) {
          continue;
        }

        if (host_queue_ds_actor == nullptr) {
          auto actor_name = graph_compiler_info.name_ + "_HostDSActor";
          MS_LOG(INFO) << "Create host queue data source actor: " << actor_name;
          host_queue_ds_actor =
            std::make_shared<HostQueueDataSourceActor>(actor_name, 1, memory_manager_aid_, host_queue);
          InsertActor(host_queue_ds_actor.get());
          data_source_actors.emplace_back(host_queue_ds_actor);
        }

        const auto &front_node = FetchFrontNodeByBackendNode(input_node, graph);
        // In the scenario where multiple backend nodes correspond to the same front node, only the first backend node
        // is saved in the host queue data source actor.
        if (front_node_position_temp_map.count(front_node) > 0) {
          host_queue_ds_actor->data_node_position_map_.emplace(input_node, front_node_position_temp_map[front_node]);
          continue;
        }
        host_queue_ds_actor->data_nodes_.emplace_back(input_node);
        host_queue_ds_actor->device_contexts_.emplace_back(device_context);
        host_queue_ds_actor->data_node_position_map_.emplace(input_node, data_node_position);
        front_node_position_temp_map.emplace(front_node, data_node_position);
        data_node_position++;
      }
    }

    // Build device queue data source actor.
    const auto &execution_order = graph->execution_order();
    const auto &iter = std::find_if(execution_order.begin(), execution_order.end(),
                                    [](const CNodePtr &node) { return IsDeviceQueueDSActor(node); });
    if (iter != execution_order.end()) {
      auto actor_name = graph_compiler_info.name_ + "_DeviceDSActor" + "_" + std::to_string(graph->graph_id());
      MS_LOG(INFO) << "Create queue data source actor: " << actor_name;
      auto device_queue_ds_actor =
        std::make_shared<DeviceQueueDataSourceActor>(actor_name, 1, device_context, memory_manager_aid_);
      MS_EXCEPTION_IF_NULL(device_queue_ds_actor);
      InsertActor(device_queue_ds_actor.get());
      data_source_actors.emplace_back(device_queue_ds_actor);
      device_queue_ds_actor->data_kernel_ = *iter;
    }
  }

  MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
  std::vector<AnfNodePtr> control_node_parameters =
    FetchControlNodeParameter(graph_compiler_info.control_nodes_);
  MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
  for (const auto parameter : control_node_parameters) {
    MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
    auto backend_iter = front_to_backend_parameter.find(parameter);
    if (backend_iter == front_to_backend_parameter.end()) {
      MS_LOG(EXCEPTION) << "Cannot find backend node for front node:" << AnfAlgo::GetNodeDebugString(parameter);
    }

    if (host_queue_ds_actor == nullptr) {
      MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
      auto actor_name = graph_compiler_info.name_ + "_HostDSActor";
      MS_LOG(INFO) << "Create host queue data source actor: " << actor_name;
      host_queue_ds_actor = std::make_shared<HostQueueDataSourceActor>(actor_name, 1, memory_manager_aid_, host_queue);
      InsertActor(host_queue_ds_actor.get());
      data_source_actors.emplace_back(host_queue_ds_actor);
      MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
    }

    MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
    const auto &backend_node = backend_iter->second.first;
    auto iter = find(host_queue_ds_actor->data_nodes_.begin(), host_queue_ds_actor->data_nodes_.end(), backend_node);

    MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
    if (iter != host_queue_ds_actor->data_nodes_.end()) {
      MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
      host_queue_ds_actor->data_node_position_map_.emplace(parameter, iter - host_queue_ds_actor->data_nodes_.begin());
    } else {
      host_queue_ds_actor->data_node_position_map_.emplace(parameter, host_queue_ds_actor->data_nodes_.size());
      MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor push node"
                    << AnfAlgo::GetNodeDebugString(parameter) << " pos:" << host_queue_ds_actor->data_nodes_.size();
      host_queue_ds_actor->data_nodes_.emplace_back(backend_iter->second.first);
      MS_LOG(ERROR) << "hello boy ********************************************** BuildDataSourceActor";
      host_queue_ds_actor->device_contexts_.emplace_back(backend_iter->second.second);
    }
  }
  return data_source_actors;
}

std::vector<KernelActorPtr> GraphScheduler::BuildKernelActor(const GraphCompilerInfo &graph_compiler_info) {
  std::vector<KernelActorPtr> kernel_actors;

  for (size_t i = 0; i < graph_compiler_info.graphs_.size(); ++i) {
    const auto &graph = graph_compiler_info.graphs_[i];
    const auto &device_context = graph_compiler_info.device_contexts_[i];
    MS_EXCEPTION_IF_NULL(graph);
    auto execution_order = graph->execution_order();
    for (auto &kernel : execution_order) {
      if (IsKernelActor(kernel)) {
        auto kernel_actor =
          std::make_shared<KernelActor>(kernel->fullname_with_scope(), kernel, device_context, memory_manager_aid_);
        MS_EXCEPTION_IF_NULL(kernel_actor);
        InsertActor(kernel_actor.get());
        kernel_actors.emplace_back(kernel_actor);
        auto front_node = graph->GetFrontAnfByBackendAnf(kernel);
        if (front_node != nullptr) {
          front_node_to_actor_[front_node] = kernel_actor;
        }
      }
    }
  }
  return kernel_actors;
}

std::vector<SwitchActorPtr> GraphScheduler::BuildSwitchActor(const GraphCompilerInfo &graph_compiler_info) {
  std::vector<SwitchActorPtr> switch_actors;

  for (const auto &control_node : graph_compiler_info.control_nodes_) {
    if (AnfAlgo::CheckPrimitiveType(control_node, prim::kPrimSwitch) ||
        AnfAlgo::CheckPrimitiveType(control_node, prim::kPrimSwitchLayer)) {
      auto actor_name = control_node->fullname_with_scope();
      auto switch_actor = std::make_shared<SwitchActor>(actor_name, control_node->cast<CNodePtr>());
      MS_LOG(ERROR) << "hello boy ********************************************** build a switch actor:" << actor_name;
      switch_actor->Initialize();
      InsertActor(switch_actor.get());
      switch_actors.emplace_back(switch_actor);
    }
  }
  return switch_actors;
}

std::vector<GatherActorPtr> GraphScheduler::BuildGatherActor(
  const GraphCompilerInfo &graph_compiler_info, const FrontToBackendNodeWithContext &front_to_backend_parameter) {
  std::vector<GatherActorPtr> gather_actors;

  bool is_main_return = true;
  for (const auto &control_node : graph_compiler_info.control_nodes_) {
    if (AnfAlgo::CheckPrimitiveType(control_node, prim::kPrimReturn)) {
      if (is_main_return) {
        is_main_return = false;
        continue;
      }

      auto func_graph = control_node->func_graph();
      /*
      if (func_graph->output()->isa<Parameter>()) {
        continue;
      }*/
      auto actor_name = func_graph->ToString();
      std::vector<AnfNodePtr> parameters;
      for (const auto &parameter : func_graph->get_inputs()) {
        if (!HasAbstractMonad(parameter)) {
          parameters.emplace_back(parameter);
        }
      }

      auto loop_count_actor_name = graph_compiler_info.name_ + "_LoopCountActor";
      auto actor = FetchActor(loop_count_actor_name);
      if (actor == nullptr) {
        MS_LOG(EXCEPTION) << "Cannot find loop count actor by name:" << loop_count_actor_name;
      }
      auto gather_actor = std::make_shared<GatherActor>(actor_name, parameters, actor->GetAID());
      MS_LOG(ERROR) << "hello boy ********************************************** build a gather actor:" << actor_name;
      InsertActor(gather_actor.get());
      gather_actors.emplace_back(gather_actor);
    }
  }
  return gather_actors;
}

LoopCountActorPtr GraphScheduler::BuildLoopCountActor(const GraphCompilerInfo &graph_compiler_info,
                                                      GraphExecutionStrategy strategy) {
  if (strategy == GraphExecutionStrategy::kStep) {
    return nullptr;
  }

  auto loop_count = ConfigManager::GetInstance().iter_num();
  auto actor_name = graph_compiler_info.name_ + "_LoopCountActor";
  auto loop_count_actor = std::make_shared<LoopCountActor>(actor_name, loop_count);
  MS_LOG(INFO) << "Create loop count actor: " << actor_name;
  MS_EXCEPTION_IF_NULL(loop_count_actor);
  InsertActor(loop_count_actor.get());
  return loop_count_actor;
}

OutputActorPtr GraphScheduler::BuildOutputActor(const GraphCompilerInfo &graph_compiler_info,
                                                GraphExecutionStrategy strategy) {
  auto loop_count = ConfigManager::GetInstance().iter_num();
  auto actor_name = graph_compiler_info.name_ + "_" + "OutputActor";
  bool need_loop_count = (strategy == GraphExecutionStrategy::kPipeline) ? true : false;

  auto output_actor = std::make_shared<OutputActor>(actor_name, loop_count,
                                                    graph_compiler_info.outputs_num_, need_loop_count);
  MS_LOG(INFO) << "Create output actor: " << actor_name;
  MS_EXCEPTION_IF_NULL(output_actor);
  InsertActor(output_actor.get());
  return output_actor;
}

std::vector<KernelActorPtr> GraphScheduler::BuildNoInputKernelActor(const ActorSet *actor_set) {
  MS_EXCEPTION_IF_NULL(actor_set);
  std::vector<KernelActorPtr> no_input_kernel_actors;

  for (auto &kernel_actor : actor_set->kernel_actors_) {
    MS_EXCEPTION_IF_NULL(kernel_actor);
    if ((kernel_actor->input_datas_num_ == 0) && (kernel_actor->input_controls_num_ == 0)) {
      no_input_kernel_actors.emplace_back(kernel_actor);
      // The no input kernel actor will be triggered by loop count actor, so need set the input_controls_num_.
      kernel_actor->input_controls_num_ = 1;
    }
  }
  return no_input_kernel_actors;
}

void GraphScheduler::LinkDataArrow(const GraphCompilerInfo &graph_compiler_info, const ActorSet *actor_set,
                                   const KernelGraphPtr &graph, KernelWithIndex from_kernel_with_output_idx,
                                   KernelWithIndex to_kernel_with_input_idx, const TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(actor_set);
  MS_EXCEPTION_IF_NULL(graph);

  auto to_actor = dynamic_cast<KernelActor *>(FetchActor(to_kernel_with_input_idx.first->fullname_with_scope()));
  MS_EXCEPTION_IF_NULL(to_actor);

  auto from_kernel = from_kernel_with_output_idx.first;
  MS_LOG(ERROR) << "hello boy ***************************************** link kernel:"
                << AnfAlgo::GetNodeDebugString(from_kernel);
  auto front_node = GetFrontNodeByBackendNode(from_kernel);
  if (IsDeviceQueueDSActor(from_kernel)) {
    // Link the data arrows of device queue data source actor.
    std::string actor_name = actor_set->name_ + "_DeviceDSActor" + "_" + std::to_string(graph->graph_id());
    const auto &from_actor = dynamic_cast<DeviceQueueDataSourceActor *>(FetchActor(actor_name));
    LinkDataArrowForDeviceDSActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else if (front_node != nullptr && IsGatherActor(front_node, actor_name_to_actor_)) {
    MS_LOG(ERROR) << "hello boy ***************************************** kernel:"
                  << AnfAlgo::GetNodeDebugString(from_kernel) << " is a gather actor";
    auto func_graph = GetFuncgraphByBackendNode(from_kernel);
    if (func_graph == nullptr) {
      MS_LOG(EXCEPTION) << "Cannot find funcgraph of node:" << AnfAlgo::GetNodeDebugString(from_kernel);
    }
    auto actor_name = func_graph->ToString();
    const auto &from_actor = dynamic_cast<GatherActor *>(FetchActor(actor_name));
    LinkDataArrowForGatherActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else if (IsHostQueueDSActor(from_kernel, graph, graph_compiler_info.origin_parameters_order_)) {
    bool tensor_has_device_address =
      tensor != nullptr && (std::dynamic_pointer_cast<DeviceTensor>(tensor->device_address()) != nullptr);
    if (tensor_has_device_address) {
      return;
    }

    // Link the data arrows of host queue data source actor.
    std::string actor_name = actor_set->name_ + "_HostDSActor";
    const auto &from_actor = dynamic_cast<HostQueueDataSourceActor *>(FetchActor(actor_name));
    LinkDataArrowForHostDSActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else if (IsKernelActor(from_kernel)) {
    // Link the data arrows of kernel actor.
    const auto &from_actor = dynamic_cast<KernelActor *>(FetchActor(from_kernel->fullname_with_scope()));
    LinkDataArrowForKernelActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else if (IsInternalParameter(from_kernel, graph)) {
    // Link data arrow for internal parameter, convert internal parameter to actor by internal parameter cache to link.
    LinkDataArrowForInternalParameter(graph_compiler_info.origin_parameters_order_, from_kernel, graph, to_actor,
                                      to_kernel_with_input_idx);
  } else if (IsPersistentDeviceTensor(from_kernel)) {
    const auto devcie_tensor_store_key = FetchFrontNodeByBackendNode(from_kernel, graph);
    to_actor->device_tensor_store_keys_.emplace_back(to_kernel_with_input_idx.second, devcie_tensor_store_key.get());
  } else {
    MS_LOG(EXCEPTION) << "Invalid from kernel: " << from_kernel->fullname_with_scope();
  }
}

void GraphScheduler::LinkDataArrowForInternalParameter(const std::vector<AnfNodePtr> &host_parameters,
                                                       const AnfNodePtr &internal_parameter,
                                                       const KernelGraphPtr &graph, KernelActor *to_actor,
                                                       KernelWithIndex to_kernel_with_input_idx) {
  MS_EXCEPTION_IF_NULL(internal_parameter);
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(to_actor);

  // Parameter ---> front node ---> actor.
  auto front_node_with_index = graph->GetFrontNodeByInternalParameter(internal_parameter);
  MS_EXCEPTION_IF_NULL(front_node_with_index.first);
  const auto &front_output_with_index =
    AnfAlgo::VisitKernelWithReturnType(front_node_with_index.first, front_node_with_index.second, false);
  auto front_output_node = front_output_with_index.first;
  MS_EXCEPTION_IF_NULL(front_output_node);
  MS_LOG(INFO) << "Link data arrow for internal parameter:" << internal_parameter->fullname_with_scope()
               << ", corresponding front node:" << front_output_node->fullname_with_scope()
               << " with output index:" << front_output_with_index.second;
  if (IsPersistentDeviceTensor(front_output_node)) {
    to_actor->device_tensor_store_keys_.emplace_back(to_kernel_with_input_idx.second, front_output_node.get());
    return;
  }
  if (graph_output_to_actor_.count(front_output_with_index) == 0) {
    MS_LOG(EXCEPTION) << "Can't find actor by front node:" << front_output_node->fullname_with_scope()
                      << ", internal parameter:" << internal_parameter->fullname_with_scope();
  }
  auto actor_pair = graph_output_to_actor_[front_output_with_index];

  if (IsDeviceQueueDSActor(front_output_node)) {
    auto from_actor = dynamic_cast<DeviceQueueDataSourceActor *>(actor_pair.first);
    auto from_kernel_with_output_idx = KernelWithIndex(from_actor->data_kernel_, actor_pair.second);
    LinkDataArrowForDeviceDSActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else if (IsKernelActor(front_output_node)) {
    auto from_actor = dynamic_cast<KernelActor *>(actor_pair.first);
    auto from_kernel_with_output_idx = KernelWithIndex(from_actor->kernel_, actor_pair.second);
    LinkDataArrowForKernelActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else if (IsHostQueueDSActor(front_output_node, graph, host_parameters)) {
    auto from_actor = dynamic_cast<HostQueueDataSourceActor *>(actor_pair.first);
    auto from_kernel_with_output_idx = KernelWithIndex(from_actor->data_nodes_[actor_pair.second], 0);
    LinkDataArrowForHostDSActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else {
    MS_LOG(EXCEPTION) << "Invalid internal parameter: " << internal_parameter->fullname_with_scope();
  }
}

void GraphScheduler::LinkDataArrowForGatherActor(GatherActor *from_actor, KernelActor *to_actor,
                                                 KernelWithIndex from_kernel_with_output_idx,
                                                 KernelWithIndex to_kernel_with_input_idx) {
  MS_EXCEPTION_IF_NULL(from_actor);
  MS_EXCEPTION_IF_NULL(to_actor);

  auto from_kernel = from_kernel_with_output_idx.first;
  MS_LOG(ERROR) << "hello boy ******************************* link gather start: from:"
                << AnfAlgo::GetNodeDebugString(from_kernel) << " to "
                << AnfAlgo::GetNodeDebugString(to_kernel_with_input_idx.first);
  MS_EXCEPTION_IF_NULL(from_kernel);
  auto to_input_index = to_kernel_with_input_idx.second;

  auto front_node = GetFrontNodeByBackendNode(from_kernel);
  if (front_node == nullptr) {
    MS_LOG(EXCEPTION) << "Cannot find front node of node:" << AnfAlgo::GetNodeDebugString(from_kernel);
  }

  MS_LOG(ERROR) << "hello boy ******************************* link gather";
  auto position = from_actor->FetchDataNodePosition(front_node);

  auto to_aid = to_actor->GetAID();
  auto op_arrow = std::make_shared<OpArrow>(position, to_aid, to_input_index);
  from_actor->output_op_arrows_.emplace_back(op_arrow);
  to_actor->input_datas_num_++;

  MS_LOG(ERROR) << "hello boy ******************************* link gather";
  // Update the reference count of device tensor.
  //UpdateRefCount(from_actor->device_tensors_[position].get(), true);
  MS_LOG(ERROR) << "hello boy ******************************* link gather end";
}

AnfNodePtr GetCallNodeInputByPos(const AnfNodePtr &call_node, const FuncGraphPtr &func_graph, const size_t pos) {
  auto cnode = call_node->cast<CNodePtr>();
  auto inputs = cnode->inputs();
  if (inputs[0]->isa<CNode>()) {
    if (AnfAlgo::CheckPrimitiveType(inputs[0], prim::kPrimSwitch)) {
      auto switch_cnode = inputs[0]->cast<CNodePtr>();
      auto switch_inputs = switch_cnode->inputs();
      auto true_partial_cnode = switch_inputs[kSwitchTrueBranchPos]->cast<CNodePtr>();
      auto partial_inputs = true_partial_cnode->inputs();
      auto true_func_graph = GetValueNode<FuncGraphPtr>(partial_inputs[kPartialFuncGraphPos]);
      if (true_func_graph != func_graph) {
        auto false_partial_cnode = switch_inputs[kSwitchFalseBranchPos]->cast<CNodePtr>();
        partial_inputs = false_partial_cnode->inputs(); 
      }
      if (pos + kPartialInputStartPos >= partial_inputs.size()) {
        MS_LOG(EXCEPTION) << "Invalid input pos:" << pos << " node:" << AnfAlgo::GetNodeDebugString(call_node);
      }
      return partial_inputs[pos + kPartialInputStartPos];
    } else if (AnfAlgo::CheckPrimitiveType(inputs[0], prim::kPrimSwitchLayer)) {
      auto switch_layer_cnode = inputs[0]->cast<CNodePtr>();
      const auto &make_tuple_node = switch_layer_cnode->input(kSwitchLayerBranchPos);
      const auto &make_tuple_cnode = make_tuple_node->cast<CNodePtr>();
      const auto &tuple_inputs = make_tuple_cnode->inputs();
      for (const auto &node : tuple_inputs) {
        if (node->isa<ValueNode>() && IsValueNode<FuncGraph>(node)) {
          auto branch_graph = GetValueNode<FuncGraphPtr>(node);
          if (branch_graph == func_graph) {
            if (pos + kCallInputStartPos >= inputs.size()) {
              MS_LOG(EXCEPTION) << "Invalid input pos:" << pos << " node:" << AnfAlgo::GetNodeDebugString(call_node);
            }
            return inputs[pos + kCallInputStartPos];
          }
        } else if (AnfAlgo::CheckPrimitiveType(node, prim::kPrimPartial)) {
          auto partial_cnode = node->cast<CNodePtr>();
          auto partial_input = partial_cnode->inputs();
          if (func_graph == GetValueNode<FuncGraphPtr>(partial_input[kPartialFuncGraphPos])) {
            if (pos + kPartialInputStartPos >= partial_input.size()) {
              return inputs[pos + kPartialInputStartPos - partial_input.size()];
            } else {
              return partial_input[pos + kPartialInputStartPos];
            }
          }
        }
      }
    } else {
      MS_LOG(EXCEPTION) << "Invalid input node:" << AnfAlgo::GetNodeDebugString(inputs[0]);
    }
  } else if (inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(inputs[0])) {
    if (pos + kCallInputStartPos >= inputs.size()) {
      MS_LOG(EXCEPTION) << "Invalid input pos:" << pos << " node:" << AnfAlgo::GetNodeDebugString(call_node);    
    }
    return inputs[pos + kCallInputStartPos];
  } else {
    MS_LOG(EXCEPTION) << "Invalid call node:" << AnfAlgo::GetNodeDebugString(call_node);
  }
  return nullptr;
}


void GraphScheduler::LinkDataArrowForCallInput(const GraphCompilerInfo &graph_compiler_info,
                                               const FrontToBackendNodeWithContext &front_to_backend_parameter,
                                               const AnfNodePtr &call_node, OpActor<DeviceTensor> *to_actor,
                                               const size_t to_index) {
  std::vector<FuncGraphPtr> func_graphs = GetFuncGraphbyCallNode(call_node->cast<CNodePtr>());
  for (const auto &func_graph : func_graphs) {
    const auto &outputs = AnfAlgo::GetAllOutput(func_graph->output(), {prim::kPrimTupleGetItem});
    if (outputs.size() != 1) {
      MS_LOG(EXCEPTION) << "Output of func graph is more than one, func graph:" << func_graph->ToString();
    }
    auto output = outputs[0];
    if (IsKernelActor(output)) {
      const auto &iter = front_node_to_actor_.find(output);
      if (iter == front_node_to_actor_.end()) {
        MS_LOG(EXCEPTION) << "Cannot find kernel actor of front node:" << AnfAlgo::GetNodeDebugString(output);
      }
      auto from_actor = iter->second;
      auto op_arrow = std::make_shared<OpArrow>(0, to_actor->GetAID(), to_index);
      from_actor->output_op_arrows_.emplace_back(op_arrow);
      
    } else if (output->isa<Parameter>()) {
      const auto &actor_name = func_graph->ToString();
      auto actor = FetchActor(actor_name);
      if (actor == nullptr) {
        MS_LOG(EXCEPTION) << "Cannot find gather actor of funcgraph:" << actor_name;
      }
      auto gather_actor = dynamic_cast<GatherActor *>(actor);
      const auto &iter = find(gather_actor->data_nodes_.begin(), gather_actor->data_nodes_.end(), output);
      if (iter == gather_actor->data_nodes_.end()) {
        MS_LOG(EXCEPTION) << "Cannot find parameter:" << AnfAlgo::GetNodeDebugString(output)<<" in funcgraph";
      }
      const size_t pos = iter - gather_actor->data_nodes_.begin();
      MS_LOG(ERROR) << "hello boy ********************************************** link call input by input node:"
                    << AnfAlgo::GetNodeDebugString(output);
      auto op_arrow = std::make_shared<OpArrow>(pos, to_actor->GetAID(), to_index);
      gather_actor->output_op_arrows_.emplace_back(op_arrow);
    } else {
      MS_LOG(EXCEPTION) << "Output of func graph is not a parameter or kernel, func graph:" << func_graph->ToString();
    }
  }
}

void GraphScheduler::LinkDataArrowForActorInput(const GraphCompilerInfo &graph_compiler_info,
                                                const FrontToBackendNodeWithContext &front_to_backend_parameter,
                                                const AnfNodePtr &input_node, OpActor<DeviceTensor> *to_actor,
                                                const size_t to_index) {
  MS_LOG(ERROR) << "hello boy ******************************* LinkDataArrowForActorInput"
                << AnfAlgo::GetNodeDebugString(input_node);
  const auto &parameters = graph_compiler_info.origin_parameters_order_;
  if (IsCallNode(input_node)) {
    LinkDataArrowForCallInput(graph_compiler_info, front_to_backend_parameter, input_node, to_actor, to_index);
  } else if (IsGatherActor(input_node, actor_name_to_actor_)) {
    MS_LOG(ERROR) << "hello boy ******************************* switch actor input:"
                  << AnfAlgo::GetNodeDebugString(input_node) << " from gather actor";
    auto from_actor = dynamic_cast<GatherActor *>(actor_name_to_actor_[input_node->func_graph()->ToString()]);
    auto position = from_actor->FetchDataNodePosition(input_node);
    auto op_arrow = std::make_shared<OpArrow>(position, to_actor->GetAID(), to_index);
    from_actor->output_op_arrows_.emplace_back(op_arrow);
  } else if (IsKernelActor(input_node)) {
    MS_LOG(ERROR) << "hello boy ******************************* switch actor input_node:"
                  << AnfAlgo::GetNodeDebugString(input_node) << " from kernel actor";
    auto input_witch_index = AnfAlgo::VisitKernelWithReturnType(input_node, 0);
    if (front_node_to_actor_.find(input_witch_index.first) == front_node_to_actor_.end()) {
      MS_LOG(EXCEPTION) << "Cannot find switch actor input_node:" << AnfAlgo::GetNodeDebugString(input_node);
    }

    auto op_arrow = std::make_shared<OpArrow>(input_witch_index.second, to_actor->GetAID(), to_index);
    auto from_actor = front_node_to_actor_[input_witch_index.first];
    from_actor->output_op_arrows_.emplace_back(op_arrow);
    UpdateRefCount(from_actor->kernel_, input_witch_index.second);
  } else if (find(parameters.begin(), parameters.end(), input_node) != parameters.end()) {
    MS_LOG(ERROR) << "hello boy ******************************* switch actor input_node:"
                  << AnfAlgo::GetNodeDebugString(input_node) << " from host data source actor";

    std::string actor_name = graph_compiler_info.name_ + "_HostDSActor";
    for (const auto iter : actor_name_to_actor_) {
      MS_LOG(ERROR) << "hello boy ******************************* actor:" << iter.first;    
    }
    auto actor = FetchActor(actor_name);
    MS_EXCEPTION_IF_NULL(actor);
    auto from_actor = dynamic_cast<HostQueueDataSourceActor *>(actor);
    MS_EXCEPTION_IF_NULL(from_actor);

    auto backend_iter = front_to_backend_parameter.find(input_node);
    if (backend_iter == front_to_backend_parameter.end()) {
      MS_LOG(EXCEPTION) << "Cannot find backend node for front node:" << AnfAlgo::GetNodeDebugString(input_node);
    }

    MS_LOG(ERROR) << "hello boy ******************************* LinkDataArrowForActorInput";
    const auto &backend_node = backend_iter->second.first;
    MS_LOG(ERROR) << "hello boy ******************************* LinkDataArrowForActorInput";
    auto iter = from_actor->data_node_position_map_.find(input_node);
    MS_LOG(ERROR) << "hello boy ******************************* LinkDataArrowForActorInput";
    if (iter == from_actor->data_node_position_map_.end()) {
      MS_LOG(EXCEPTION) << "Cannot find data node in data source actor, node:"
                        << AnfAlgo::GetNodeDebugString(backend_node);
    }

    auto op_arrow = std::make_shared<OpArrow>(iter->second, to_actor->GetAID(), to_index);
    from_actor->output_op_arrows_.emplace_back(op_arrow);
    UpdateRefCount(from_actor->data_nodes_[iter->second], 0);
  } else {
    MS_LOG(EXCEPTION) << "Cannot find actor of switch input_node:" << AnfAlgo::GetNodeDebugString(input_node);
  }
}

void GraphScheduler::LinkDataArrowForSwitchActor(const GraphCompilerInfo &graph_compiler_info,
                                                 const FrontToBackendNodeWithContext &front_to_backend_parameter,
                                                 SwitchActor *actor) {
  // Link switch input.
  const auto &inputs = actor->input_nodes_;
  MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto input = inputs[i];
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor input:"
                  << AnfAlgo::GetNodeDebugString(input);
    LinkDataArrowForActorInput(graph_compiler_info, front_to_backend_parameter, input, actor, i);
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
  }
  MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
  // Link switch output.
  for (size_t i = 0; i < actor->branch_func_graph_.size(); ++i) {
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
    auto func_graph = actor->branch_func_graph_[i];
    if (func_graph == nullptr /*|| func_graph->output()->isa<Parameter>()*/) {
      continue;
    }
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
    auto gather_name = func_graph->ToString();
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
    if (actor_name_to_actor_.find(gather_name) == actor_name_to_actor_.end()) {
      MS_LOG(EXCEPTION) << "Cannot find gather actor for funcgraph:" << gather_name;
    }
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
    auto to_actor = dynamic_cast<GatherActor *>(actor_name_to_actor_[gather_name]);
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
    for (size_t j = 0; j < actor->branch_inputs_pos_[i].size(); ++j) {
      MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
      auto pos = actor->branch_inputs_pos_[i][j];
      auto op_arrow = std::make_shared<OpArrow>(pos, to_actor->GetAID(), j);
      actor->output_branch_arrows_[i].emplace_back(op_arrow);
      MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
    }
    MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
  }
  MS_LOG(ERROR) << "hello boy ********************************************** LinkDataArrowForSwitchActor";
}

void GraphScheduler::LinkDataArrowForDeviceDSActor(DeviceQueueDataSourceActor *from_actor, KernelActor *to_actor,
                                                   KernelWithIndex from_kernel_with_output_idx,
                                                   KernelWithIndex to_kernel_with_input_idx) {
  MS_EXCEPTION_IF_NULL(from_actor);
  MS_EXCEPTION_IF_NULL(to_actor);

  auto from_kernel = from_kernel_with_output_idx.first;
  MS_EXCEPTION_IF_NULL(from_kernel);
  auto from_output_index = from_kernel_with_output_idx.second;
  auto to_input_index = to_kernel_with_input_idx.second;

  if (IsNeedInsertCopyActor(from_actor->device_context_, to_actor->device_context_)) {
    LinkDataArrowForCopyActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else {
    auto to_aid = to_actor->GetAID();
    auto op_arrow = std::make_shared<OpArrow>(from_output_index, to_aid, to_input_index);
    from_actor->output_op_arrows_.emplace_back(op_arrow);
    to_actor->input_datas_num_++;

    // Update the reference count of device tensor.
    UpdateRefCount(from_kernel, from_output_index);
  }
}

void GraphScheduler::LinkDataArrowForHostDSActor(HostQueueDataSourceActor *from_actor, KernelActor *to_actor,
                                                 KernelWithIndex from_kernel_with_output_idx,
                                                 KernelWithIndex to_kernel_with_input_idx) {
  MS_EXCEPTION_IF_NULL(from_actor);
  MS_EXCEPTION_IF_NULL(to_actor);

  auto from_kernel = from_kernel_with_output_idx.first;
  MS_EXCEPTION_IF_NULL(from_kernel);
  auto from_output_index = from_kernel_with_output_idx.second;
  auto to_input_index = to_kernel_with_input_idx.second;

  // Get the position of from kernel in the data source actor.
  auto position = from_actor->FetchDataNodePosition(from_kernel);

  if (IsNeedInsertCopyActor(from_actor->device_contexts_[position], to_actor->device_context_)) {
    LinkDataArrowForCopyActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else {
    auto to_aid = to_actor->GetAID();
    auto op_arrow = std::make_shared<OpArrow>(position, to_aid, to_input_index);
    from_actor->output_op_arrows_.emplace_back(op_arrow);
    to_actor->input_datas_num_++;

    // Update the reference count of device tensor.
    UpdateRefCount(from_actor->data_nodes_[position], from_output_index);
  }
}

void GraphScheduler::LinkDataArrowForKernelActor(KernelActor *from_actor, KernelActor *to_actor,
                                                 KernelWithIndex from_kernel_with_output_idx,
                                                 KernelWithIndex to_kernel_with_input_idx) {
  MS_EXCEPTION_IF_NULL(from_actor);
  MS_EXCEPTION_IF_NULL(to_actor);

  auto from_kernel = from_kernel_with_output_idx.first;
  MS_EXCEPTION_IF_NULL(from_kernel);
  auto from_output_index = from_kernel_with_output_idx.second;
  auto to_input_index = to_kernel_with_input_idx.second;

  if (IsNeedInsertCopyActor(from_actor->device_context_, to_actor->device_context_)) {
    LinkDataArrowForCopyActor(from_actor, to_actor, from_kernel_with_output_idx, to_kernel_with_input_idx);
  } else {
    auto to_aid = to_actor->GetAID();
    auto op_arrow = std::make_shared<OpArrow>(from_output_index, to_aid, to_input_index);
    from_actor->output_op_arrows_.emplace_back(op_arrow);
    to_actor->input_datas_num_++;

    // Update the reference count of device tensor.
    UpdateRefCount(from_kernel, from_output_index);
  }
}

void GraphScheduler::LinkDataArrowForCopyActor(OpActor<DeviceTensor> *from_actor, KernelActor *to_actor,
                                               KernelWithIndex from_kernel_with_output_idx,
                                               KernelWithIndex to_kernel_with_input_idx) {
  MS_EXCEPTION_IF_NULL(from_actor);
  MS_EXCEPTION_IF_NULL(to_actor);
  auto from_kernel = from_kernel_with_output_idx.first;
  MS_EXCEPTION_IF_NULL(from_kernel);
  auto to_devcie_context = to_actor->device_context_;
  MS_EXCEPTION_IF_NULL(to_devcie_context);
  auto from_output_index = from_kernel_with_output_idx.second;
  auto to_input_index = to_kernel_with_input_idx.second;

  std::string name = "copy_from:" + from_actor->GetAID().Name() + "_node:" + from_kernel->fullname_with_scope() +
                     "_output_index:" + std::to_string(from_output_index);
  CopyActor *copy_actor = dynamic_cast<CopyActor *>(FetchActor(name));
  // Link between from actor and copy actor.
  if (copy_actor == nullptr) {
    // Create the copy actor.
    auto copy_actor_shared_ptr = std::make_shared<CopyActor>(name, memory_manager_aid_);
    copy_actors_.emplace_back(copy_actor_shared_ptr);
    copy_actor = copy_actor_shared_ptr.get();
    MS_EXCEPTION_IF_NULL(copy_actor);
    InsertActor(copy_actor);

    // LInk.
    const DeviceContext *from_devcie_context = nullptr;
    auto from_device_tensor = AnfAlgo::GetMutableOutputAddr(from_kernel, from_output_index, false);
    auto op_arrow_to_copy = std::make_shared<OpArrow>(from_output_index, copy_actor->GetAID(), 0);
    if (IsDeviceQueueDSActor(from_kernel)) {
      auto real_from_actor = dynamic_cast<DeviceQueueDataSourceActor *>(from_actor);
      from_devcie_context = real_from_actor->device_context_;
      real_from_actor->output_op_arrows_.emplace_back(op_arrow_to_copy);
    } else if (IsKernelActor(from_kernel)) {
      auto real_from_actor = dynamic_cast<KernelActor *>(from_actor);
      from_devcie_context = real_from_actor->device_context_;
      real_from_actor->output_op_arrows_.emplace_back(op_arrow_to_copy);
    } else if (IsHostQueueDSActor(from_kernel)) {
      auto real_from_actor = dynamic_cast<HostQueueDataSourceActor *>(from_actor);
      auto position = real_from_actor->FetchDataNodePosition(from_kernel);
      from_devcie_context = real_from_actor->device_contexts_[position];
      op_arrow_to_copy->from_output_index_ = position;
      real_from_actor->output_op_arrows_.emplace_back(op_arrow_to_copy);
      from_device_tensor =
        AnfAlgo::GetMutableOutputAddr(real_from_actor->data_nodes_[position], from_output_index, false);
    }
    copy_actor->input_datas_num_++;

    // Set the member of the copy actor.
    MS_EXCEPTION_IF_NULL(from_device_tensor);
    copy_actor->output_ = to_devcie_context->CreateDeviceAddress(
      nullptr, from_device_tensor->GetSize(), from_device_tensor->format(), from_device_tensor->type_id());
    MS_EXCEPTION_IF_NULL(from_devcie_context);
    copy_actor->input_device_context_ = from_devcie_context;
    copy_actor->output_device_context_ = to_devcie_context;

    // Update the reference count of device tensor.
    UpdateRefCount(from_device_tensor.get());
  }

  // If the copy actor already exists, only need link between copy actor and to actor.
  auto op_arrow_from_copy = std::make_shared<OpArrow>(0, to_actor->GetAID(), to_input_index);
  copy_actor->output_op_arrows_.emplace_back(op_arrow_from_copy);
  to_actor->input_datas_num_++;
  UpdateRefCount(copy_actor->output_.get());
}

void GraphScheduler::LinkControlArrowForKernelActor(std::vector<KernelActorPtr> *from_actors, LoopCountActor *to_actor,
                                                    GraphExecutionStrategy strategy) {
  MS_EXCEPTION_IF_NULL(from_actors);

  if (strategy == GraphExecutionStrategy::kPipeline && to_actor == nullptr) {
    MS_LOG(EXCEPTION) << "The LoopCountActor pointer is nullptr.";
  }

  for (auto &from_actor : *from_actors) {
    MS_EXCEPTION_IF_NULL(from_actor);
    if (strategy == GraphExecutionStrategy::kStep) {
      from_actor->input_controls_num_++;
      continue;
    }

    // If the kernel actor has no output in the pipeline mode, then adds the output control to loop count actor.
    if ((strategy == GraphExecutionStrategy::kPipeline) && (from_actor->output_op_arrows_.size() == 0) &&
        (from_actor->output_op_controls_.size() == 0)) {
      MS_EXCEPTION_IF_NULL(from_actor->kernel_);
      MS_LOG(INFO) << from_actor->kernel_->fullname_with_scope() << " is not real used by other nodes.";
      auto to_aid = to_actor->GetAID();
      from_actor->output_op_controls_.emplace_back(to_aid);
      to_actor->branch_id_to_input_controls_num_[kMainBranchID]++;
    }
  }
}

void GraphScheduler::LinkControlArrowForGatherActor(std::vector<GatherActorPtr> *from_actors,
                                                    LoopCountActor *to_actor) {
  MS_EXCEPTION_IF_NULL(from_actors);

  for (auto &from_actor : *from_actors) {
    MS_EXCEPTION_IF_NULL(from_actor);

    // If the gather actor has no output, then adds the output control to loop count actor.
    if (from_actor->output_op_arrows_.size() == 0 && from_actor->output_op_controls_.size() == 0) {
      auto to_aid = to_actor->GetAID();
      from_actor->output_op_controls_.emplace_back(to_aid);
      to_actor->branch_id_to_input_controls_num_[kMainBranchID]++;
    }
  }
}

void GraphScheduler::LinkControlArrowByAutoMonad(KernelActor *to_actor, const AnfNodePtr &from_node) {
  MS_EXCEPTION_IF_NULL(to_actor);
  MS_EXCEPTION_IF_NULL(from_node);
  if (!from_node->isa<CNode>()) {
    return;
  }
  // Find the real input node, include the monad node and make tuple node.
  const std::vector<PrimitivePtr> &return_types = {prim::kPrimUpdateState, prim::kPrimLoad, prim::kPrimMakeTuple};
  const auto &input_kernel_with_output_idx = AnfAlgo::VisitKernelWithReturnType(from_node, 0, false, return_types);
  MS_EXCEPTION_IF_NULL(input_kernel_with_output_idx.first);
  if (!input_kernel_with_output_idx.first->isa<CNode>()) {
    return;
  }
  const auto &input_cnode = input_kernel_with_output_idx.first->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(input_cnode);

  // Get the real depend input by monad node which needs to link the control arrow.
  AnfNodePtr real_depend_input = nullptr;
  if (AnfAlgo::CheckPrimitiveType(input_cnode, prim::kPrimUpdateState)) {
    real_depend_input = input_cnode->input(kUpdateStateRealInput);
  } else if (AnfAlgo::CheckPrimitiveType(input_cnode, prim::kPrimLoad)) {
    real_depend_input = input_cnode->input(kLoadStateInput);
  } else if (AnfAlgo::CheckPrimitiveType(input_cnode, prim::kPrimMakeTuple)) {
    // Make tuple node needs to be expanded.
    for (size_t i = 1; i < input_cnode->inputs().size(); ++i) {
      LinkControlArrowByAutoMonad(to_actor, input_cnode->input(i));
    }
    return;
  } else {
    return;
  }

  MS_EXCEPTION_IF_NULL(real_depend_input);
  if (!real_depend_input->isa<CNode>()) {
    return;
  }
  // The monad node and make tuple node need recursion.
  if (AnfAlgo::CheckPrimitiveType(real_depend_input, prim::kPrimUpdateState) ||
      AnfAlgo::CheckPrimitiveType(real_depend_input, prim::kPrimLoad) ||
      AnfAlgo::CheckPrimitiveType(real_depend_input, prim::kPrimMakeTuple)) {
    LinkControlArrowByAutoMonad(to_actor, real_depend_input);
    return;
  }

  // Link the control arrow between the kernel actors.
  const auto &from_actor = dynamic_cast<KernelActor *>(FetchActor(real_depend_input->fullname_with_scope()));
  MS_EXCEPTION_IF_NULL(from_actor);
  from_actor->output_op_controls_.emplace_back(to_actor->GetAID());
  to_actor->input_controls_num_++;
}

void GraphScheduler::LinkControlArrowForLoopCountActor(const ActorSet *actor_set, GraphExecutionStrategy strategy) {
  MS_EXCEPTION_IF_NULL(actor_set);
  // There is no loop count actor in step mode.
  if (strategy == GraphExecutionStrategy::kStep) {
    return;
  }

  const LoopCountActorPtr &loop_count_actor = actor_set->loop_count_actor_;
  MS_EXCEPTION_IF_NULL(loop_count_actor);
  // Set the source data actor.
  for (auto &data_source_actor : actor_set->data_source_actors_) {
    MS_EXCEPTION_IF_NULL(data_source_actor);
    loop_count_actor->data_source_aids_.emplace_back(data_source_actor->GetAID());
  }

  // Set the no input kernel actor.
  for (auto &no_input_kernel_actor : actor_set->no_input_kernel_actors_) {
    MS_EXCEPTION_IF_NULL(no_input_kernel_actor);
    loop_count_actor->no_input_kernel_aids_.emplace_back(no_input_kernel_actor->GetAID());
  }

  // Set the output actor.
  MS_EXCEPTION_IF_NULL(actor_set->output_actor_);
  loop_count_actor->output_aid_ = actor_set->output_actor_->GetAID();
}

void GraphScheduler::LinkOutputResultArrowForOutputActor(const ActorSet *actor_set,
                                                         const GraphCompilerInfo &graph_compiler_info) {
  MS_EXCEPTION_IF_NULL(actor_set);
  OutputActor *to_actor = actor_set->output_actor_.get();
  MS_EXCEPTION_IF_NULL(to_actor);

  size_t number = 0;
  for (const auto &node : graph_compiler_info.origin_outputs_order_) {
    MS_LOG(ERROR) << "hello boy ******************************************* node:"
                  << AnfAlgo::GetNodeDebugString(node.first.first) << " index" << node.first.second
                  << " pos:" << node.second;
  }


  for (const auto &graph : graph_compiler_info.graphs_) {
    MS_EXCEPTION_IF_NULL(graph);
    ++number;
    const auto &outputs = AnfAlgo::GetAllOutput(graph->output(), {prim::kPrimTupleGetItem});
    for (const auto &output : outputs) {
      const auto &output_with_index = AnfAlgo::VisitKernelWithReturnType(output, 0, false);
      MS_EXCEPTION_IF_NULL(output_with_index.first);
      const auto &front_node = FetchFrontNodeByBackendNode(output_with_index.first, graph);
      auto origin_output_with_index = KernelWithIndex(front_node, output_with_index.second);
      const auto &iter = graph_compiler_info.origin_outputs_order_.find(origin_output_with_index);
      if (iter == graph_compiler_info.origin_outputs_order_.end()) {
        continue;
      }
      MS_LOG(ERROR) << "hello boy ********************************************* link output front node:"
                    << AnfAlgo ::GetNodeDebugString(front_node)
                    << " backend node:" << AnfAlgo::GetNodeDebugString(output);

      to_actor->device_contexts_[iter->second] = graph_compiler_info.device_contexts_[number - 1];
      // The device tensor of graph out need be taken over by host tensor, so set the max reference count.
      UpdateRefCount(output_with_index.first, output_with_index.second, true);

      // The graph output is from device tensor store.
      if (IsPersistentDeviceTensor(output_with_index.first)) {
        to_actor->device_tensor_store_keys_.emplace_back(iter->second, output_with_index.first);
        continue;
      }

      // The graph output is from kernel actor.
      if (IsKernelActor(output_with_index.first)) {
        const auto &from_actor =
          dynamic_cast<KernelActor *>(FetchActor(output_with_index.first->fullname_with_scope()));
        MS_EXCEPTION_IF_NULL(from_actor);
        auto op_arrow = std::make_shared<OpArrow>(output_with_index.second, to_actor->GetAID(), iter->second);
        from_actor->output_result_arrows_.emplace_back(op_arrow);
        continue;
      }

      // The graph output is from data source actor.
      std::string actor_name;
      DataSourceActor *from_actor = nullptr;
      size_t from_actor_output_index = 0;
      if (IsHostQueueDSActor(output_with_index.first, graph, graph_compiler_info.origin_parameters_order_)) {
        actor_name = graph_compiler_info.name_ + "_HostDSActor";
        const auto &host_queue_ds_actor = dynamic_cast<HostQueueDataSourceActor *>(FetchActor(actor_name));
        from_actor_output_index = host_queue_ds_actor->FetchDataNodePosition(output_with_index.first);
        UpdateRefCount(host_queue_ds_actor->data_nodes_[from_actor_output_index], output_with_index.second, true);
        from_actor = static_cast<DataSourceActor *>(host_queue_ds_actor);
      } else if (IsDeviceQueueDSActor(output_with_index.first)) {
        actor_name = graph_compiler_info.name_ + "_DeviceDSActor" + "_" + std::to_string(graph->graph_id());
        from_actor = dynamic_cast<DataSourceActor *>(FetchActor(actor_name));
        from_actor_output_index = output_with_index.second;
      }
      // When the input is a parameter node, it should be connected by gather actor.
      if (from_actor == nullptr) {
        if (output_with_index.first->isa<CNode>()) {
          MS_LOG(EXCEPTION) << "Cannot find kernel actor for kernel:" << output_with_index.first->fullname_with_scope();
        } else {
          continue;
        }
      }
      auto op_arrow = std::make_shared<OpArrow>(from_actor_output_index, to_actor->GetAID(), iter->second);
      from_actor->output_result_arrows_.emplace_back(op_arrow);
    }
  }

  std::string actor_name = graph_compiler_info.name_ + "_HostDSActor";
  auto actor = FetchActor(actor_name);
  if (actor == nullptr) {
    MS_LOG(INFO) << "Pynative mode.";
    return;
  }
  auto host_ds_actor = dynamic_cast<HostQueueDataSourceActor *>(actor);
  MS_EXCEPTION_IF_NULL(host_ds_actor);

  for (const auto gather_actor : actor_set->gather_actors_) {
    MS_EXCEPTION_IF_NULL(gather_actor);

    for (size_t i = 0; i < gather_actor->data_nodes_.size(); ++i) {
      const auto front_node = gather_actor->data_nodes_[i];
      auto origin_output_with_index = KernelWithIndex(front_node, 0);
      const auto &iter = graph_compiler_info.origin_outputs_order_.find(origin_output_with_index);
      if (iter == graph_compiler_info.origin_outputs_order_.end()) {
        continue;
      }
      auto op_arrow = std::make_shared<OpArrow>(i, to_actor->GetAID(), iter->second);
      gather_actor->output_result_arrows_.emplace_back(op_arrow);
      const auto &backend_nodes = gather_actor->front_to_backend_parameter_[front_node];
      if (backend_nodes.empty()) {
        MS_LOG(EXCEPTION) << "No backend node for data node:" << AnfAlgo::GetNodeDebugString(front_node);
      }
      const auto &backend_node = backend_nodes[0].first;
      if (backend_node->isa<Parameter>()) {
        const auto &data_nodes = host_ds_actor->data_nodes_;
        const auto &node_iter = find(data_nodes.begin(), data_nodes.end(), backend_node);
        if (node_iter == data_nodes.end()) {
          MS_LOG(EXCEPTION) << "Cannot find backend node in host data source actor, node:"
                        << AnfAlgo::GetNodeDebugString(backend_node);
        }
        to_actor->device_contexts_[iter->second] = host_ds_actor->device_contexts_[node_iter - data_nodes.begin()];
      } else {
        auto actor = FetchActor(backend_node->fullname_with_scope());
        MS_EXCEPTION_IF_NULL(actor);
        auto kernel_actor = dynamic_cast<KernelActor *>(actor);
        to_actor->device_contexts_[iter->second] = kernel_actor->device_context_;
      }
    }
  }
}

FuncGraphPtr FetchFuncGraphByNode(const AnfNodePtr& node) {
  auto front_node = GetFrontNodeByBackendNode(node);
  if (front_node == nullptr) {
    if (node->isa<CNode>()) {
      const auto &cnode = node->cast<CNodePtr>();
      const auto &inputs = cnode->inputs();
      for (size_t i = 1; i < inputs.size(); ++i) {
        const auto &func_graph = FetchFuncGraphByNode(inputs[i]);
        if (func_graph != nullptr) {
          return func_graph;
        }
      }
    } else {
      return nullptr;
    }
  }
  const auto &func_graph = front_node->func_graph();
  return func_graph;
}

void GraphScheduler::LinkBranchArrowForGatherActor(const GraphCompilerInfo &graph_compiler_info,
                                                   const ActorSet *actor_set) {
  if (graph_compiler_info.control_nodes_.empty()) {
    return;
  }
  const auto func_graph = graph_compiler_info.control_nodes_[0]->func_graph();

  auto loop_count_actor_name = graph_compiler_info.name_ + "_LoopCountActor";
  auto actor = FetchActor(loop_count_actor_name);
  if (actor == nullptr) {
    MS_LOG(EXCEPTION) << "Cannot find loop count actor by name:" << loop_count_actor_name;
  }
  const auto &loop_count_actor = dynamic_cast<LoopCountActor *>(actor);

  auto outputs = GetAllBranchOutputs(func_graph);
  if (outputs.size() == 1) {
    loop_count_actor->branch_id_ = kMainBranchID;
    return;
  }

  std::vector<FuncGraphPtr> output_func_graphs;
  for_each(outputs.begin(), outputs.end(),
           [&output_func_graphs](const AnfNodePtr &output) { output_func_graphs.push_back(output->func_graph()); });
  int func_graph_num = SizeToInt(output_func_graphs.size());
  std::unordered_map<FuncGraphPtr, size_t> graph_to_control_num;
  for (int i = 0; i < func_graph_num; ++i) {
    auto func_graph = output_func_graphs[i];
    auto actor_name = func_graph->ToString();
    auto actor = FetchActor(actor_name);
    if (actor == nullptr) {
      // TODO
      continue;
    }
    const auto &from_actor = dynamic_cast<GatherActor *>(actor);
    from_actor->branch_id_ = i;
    graph_to_control_num[func_graph] = 0;
    if ((from_actor->output_op_arrows_.size() == 0) && (from_actor->output_op_controls_.size() == 0)) {
      graph_to_control_num[func_graph]++;
    }
  }

  for (const auto &kernel_actor : actor_set->kernel_actors_) {
    MS_EXCEPTION_IF_NULL(kernel_actor);
    if ((kernel_actor->output_op_arrows_.size() == 0) && (kernel_actor->output_op_controls_.size() == 0)) {
      MS_EXCEPTION_IF_NULL(kernel_actor->kernel_);
      MS_LOG(ERROR) << "hello boy *********************************************** no output kernel:"
                    << AnfAlgo::GetNodeDebugString(kernel_actor->kernel_);
      const auto &func_graph = FetchFuncGraphByNode(kernel_actor->kernel_);
      if (func_graph == nullptr) {
        MS_LOG(EXCEPTION) << "Cannot get funcgraph from kernel:" << kernel_actor->kernel_->fullname_with_scope();
      }

      if (graph_to_control_num.find(func_graph) != graph_to_control_num.end()) {
        graph_to_control_num[func_graph]++;
      } else {
        // MS_LOG(EXCEPTION) << "Funcgraph is not a output branch,graph:" << func_graph->ToString();
        for (auto &pair : graph_to_control_num) {
          pair.second++;
        }
      }
    }
  }

  for (size_t i = 0; i < graph_to_control_num.size(); ++i) {
    auto branch_id = SizeToInt(i) + kSubBranchStartID;
    if (AnfAlgo::CheckPrimitiveType(outputs[i], prim::kPrimSwitch)) {
      MS_LOG(ERROR) << "hello boy **************************************** this is a switch output";
      auto actor = FetchActor(outputs[i]->fullname_with_scope());
      if (actor == nullptr) {
        MS_LOG(EXCEPTION) << "Cannot find switch actor of switch node:" << AnfAlgo::GetNodeDebugString(outputs[i]);
      }
      auto switch_actor = dynamic_cast<SwitchActor *>(actor);
      for (size_t i = 0; i < switch_actor->output_branch_arrows_.size(); ++i) {
        if (switch_actor->output_branch_arrows_[i].empty()) {

        }
      }
      continue;
    }
    auto func_graph = output_func_graphs[i];
    auto gather_actor_name = func_graph->ToString();
    auto actor = FetchActor(gather_actor_name);
    if (actor == nullptr) {
      MS_LOG(EXCEPTION) << "Cannot find gather actor of funcgraph:" << gather_actor_name;
    }
    auto gather_actor = dynamic_cast<GatherActor *>(actor);
    gather_actor->branch_id_ = branch_id;

    loop_count_actor->branch_id_to_input_controls_num_[branch_id] = graph_to_control_num[func_graph];
    MS_LOG(ERROR) << "hello boy *********************************************** output branch:" << branch_id
                  << " graph:" << func_graph->ToString()
                  << " control num:" << loop_count_actor->branch_id_to_input_controls_num_[branch_id];
  }
}

void GraphScheduler::LinkDeviceTensorStoreForAutoMonadActor(const std::vector<KernelActor *> &auto_monad_actors) {
  const size_t kNeedUpdateDeviceTensorStoreNum = 2;
  for (auto &kernel_actor : auto_monad_actors) {
    MS_EXCEPTION_IF_NULL(kernel_actor);
    for (auto &device_tensor_store_key : kernel_actor->device_tensor_store_keys_) {
      auto device_tensors = DeviceTensorStore::GetInstance().Fetch(device_tensor_store_key.second);
      if (device_tensors.size() < kNeedUpdateDeviceTensorStoreNum) {
        continue;
      }

      // Create the copy actor.
      std::string name = "copy_from:" + kernel_actor->GetAID().Name() +
                         "_device_tensor_store:" + device_tensor_store_key.second->fullname_with_scope();
      auto copy_actor = std::make_shared<CopyActor>(name, memory_manager_aid_);
      MS_EXCEPTION_IF_NULL(copy_actor);
      copy_actors_.emplace_back(copy_actor);
      InsertActor(copy_actor.get());

      // Set the member of the copy actor.
      copy_actor->device_tensor_store_key_ = std::pair<size_t, AnfNode *>(0, device_tensor_store_key.second);
      auto input_device_context = kernel_actor->device_context_;
      copy_actor->input_device_context_ = input_device_context;
      auto another_device_tensor = (device_tensors[0]->DeviceType() == input_device_context->GetDeviceAddressType())
                                     ? device_tensors[1]
                                     : device_tensors[0];
      MS_EXCEPTION_IF_NULL(another_device_tensor);
      auto another_device_type = another_device_tensor->DeviceType();
      const auto &another_device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
        {device::kDeviceTypeToName.at(another_device_type), input_device_context->device_context_key().device_id_});
      MS_EXCEPTION_IF_NULL(another_device_context);
      copy_actor->output_device_context_ = another_device_context;

      // LInk from copy actor to kernel actor users.
      if (kernel_actor->output_op_controls_.size() == 0) {
        MS_LOG(WARNING) << "The kernel actor has no control arrow:" << kernel_actor->GetAID().Name();
      }
      for (auto &output_contorl : kernel_actor->output_op_controls_) {
        copy_actor->output_op_controls_.emplace_back(output_contorl);
        auto to_actor = FetchActor(output_contorl.Name());
        MS_EXCEPTION_IF_NULL(to_actor);
        if (output_contorl.Name().find("_LoopCountActor") != string::npos) {
          auto real_to_actor = dynamic_cast<LoopCountActor *>(to_actor);
          real_to_actor->branch_id_to_input_controls_num_[kMainBranchID]++;
        } else {
          auto real_to_actor = dynamic_cast<KernelActor *>(to_actor);
          real_to_actor->input_controls_num_++;
        }
      }
      // Link from kernel actor to copy actor.
      kernel_actor->output_op_controls_.emplace_back(copy_actor->GetAID());
      copy_actor->input_controls_num_++;
    }
  }
}

bool GraphScheduler::CheckActorValid(const ActorSet *actor_set, GraphExecutionStrategy strategy) const {
  MS_EXCEPTION_IF_NULL(actor_set);
  // Check the data source actors.
  for (const auto &data_source_actor : actor_set->data_source_actors_) {
    MS_EXCEPTION_IF_NULL(data_source_actor);
    if (data_source_actor->output_op_arrows_.size() == 0) {
      MS_LOG(ERROR) << data_source_actor->GetAID().Name() << " has no user.";
      return false;
    }
  }

  if (strategy == GraphExecutionStrategy::kStep) {
    return true;
  }

  // Check the kernel actors.
  for (const auto &kernel_actor : actor_set->kernel_actors_) {
    MS_EXCEPTION_IF_NULL(kernel_actor);
    if (kernel_actor->output_op_arrows_.size() + kernel_actor->output_op_controls_.size() == 0) {
      MS_LOG(ERROR) << kernel_actor->GetAID().Name() << " has no user.";
      return false;
    }

    auto input_num = AnfAlgo::GetInputTensorNum(kernel_actor->kernel_);
    auto input_data_num = kernel_actor->input_datas_num_;
    auto device_tensor_store_num = kernel_actor->device_tensor_store_keys_.size();
    if (input_data_num + device_tensor_store_num != input_num) {
      MS_LOG(ERROR) << "The input building of " << kernel_actor->GetAID().Name()
                    << " is wrong, input data num: " << input_data_num
                    << ", device tensor store num: " << device_tensor_store_num << ", total input num: " << input_num;
      return false;
    }
  }

  // Check the copy actors.
  for (const auto &copy_actor : actor_set->copy_actors_) {
    MS_EXCEPTION_IF_NULL(copy_actor);
    if (copy_actor->output_op_arrows_.size() + copy_actor->output_op_controls_.size() == 0) {
      MS_LOG(ERROR) << copy_actor->GetAID().Name() << " has no user.";
      return false;
    }

    const size_t kCopyActorInputDataNum = 1;
    auto input_data_num = copy_actor->input_datas_num_;
    auto device_tensor_store_num = (copy_actor->device_tensor_store_key_.second == nullptr) ? 0 : 1;
    if (input_data_num + device_tensor_store_num != kCopyActorInputDataNum) {
      MS_LOG(ERROR) << "The input building of " << copy_actor->GetAID().Name()
                    << " is wrong, input data num: " << input_data_num
                    << ", device tensor store num: " << device_tensor_store_num
                    << ", total input num: " << kCopyActorInputDataNum;
      return false;
    }
  }

  // Check the loop count actor.
  const auto &loop_count_actor = actor_set->loop_count_actor_;
  if (loop_count_actor != nullptr) {
    if (loop_count_actor->branch_id_to_input_controls_num_[kMainBranchID] == 0) {
      MS_LOG(ERROR) << loop_count_actor->GetAID().Name() << " has no source.";
      return false;
    }
  }

  return true;
}

void GraphScheduler::PersistDeviceTensor(const GraphCompilerInfo &graph_compiler_info) {
  for (size_t i = 0; i < graph_compiler_info.graphs_.size(); ++i) {
    const auto &graph = graph_compiler_info.graphs_[i];
    const auto &device_context = graph_compiler_info.device_contexts_[i];
    MS_EXCEPTION_IF_NULL(graph);
    MS_EXCEPTION_IF_NULL(device_context);

    for (auto &value_node : graph->graph_value_nodes()) {
      MS_EXCEPTION_IF_NULL(value_node);
      if (!AnfAlgo::OutputAddrExist(value_node, 0)) {
        MS_LOG(INFO) << "The device address is not exist: " << value_node->ToString();
        continue;
      }
      auto device_tensor = AnfAlgo::GetMutableOutputAddr(value_node, 0, false);
      const auto &front_node = FetchFrontNodeByBackendNode(value_node, graph);
      DeviceTensorStore::GetInstance().Insert(front_node.get(), device_tensor);
      UpdateRefCount(device_tensor.get(), true);
    }

    for (auto &input_node : graph->input_nodes()) {
      MS_EXCEPTION_IF_NULL(input_node);
      if (!IsPersistentDeviceTensor(input_node)) {
        continue;
      }
      auto device_tensor = AnfAlgo::GetMutableOutputAddr(input_node, 0, false);
      MS_EXCEPTION_IF_NULL(device_tensor);
      const auto &front_node = FetchFrontNodeByBackendNode(input_node, graph);
      DeviceTensorStore::GetInstance().Insert(front_node.get(), device_tensor);
      UpdateRefCount(device_tensor.get(), true);

      // If the device tensor store of this device type is not exist, then create the new device tensor of this type.
      if (DeviceTensorStore::GetInstance().Fetch(front_node.get(), device_context->GetDeviceAddressType()) == nullptr) {
        MS_LOG(INFO) << "Fetch no device tensor store by:" << front_node->fullname_with_scope()
                     << ", type:" << device_context->GetDeviceAddressType();
        auto other_type_device_tensor = device_context->CreateDeviceAddress(
          nullptr, device_tensor->GetSize(), device_tensor->format(), device_tensor->type_id());
        DeviceTensorStore::GetInstance().Insert(front_node.get(), other_type_device_tensor);
        UpdateRefCount(other_type_device_tensor.get(), true);
      }
    }
  }
}

HostTensorQueue *GraphScheduler::FetchHostQueue(const ActorInfo &actor_info) const {
  const auto &iter = actor_to_host_queue_.find(actor_info);
  if (iter != actor_to_host_queue_.end()) {
    return iter->second.get();
  } else {
    return nullptr;
  }
}

void GraphScheduler::InsertActor(OpActor<DeviceTensor> *actor) {
  MS_EXCEPTION_IF_NULL(actor);
  if (actor_name_to_actor_.count(actor->GetAID().Name()) > 0) {
    MS_LOG(EXCEPTION) << "The actor already exists: " << actor->GetAID().Name();
  }
  actor_name_to_actor_[actor->GetAID().Name()] = actor;
}

OpActor<DeviceTensor> *GraphScheduler::FetchActor(const std::string actor_name) const {
  const auto &iter = actor_name_to_actor_.find(actor_name);
  if (iter == actor_name_to_actor_.end()) {
    return nullptr;
  }
  return iter->second;
}

void FetchGraphToRealParameterMap(
  const std::vector<AnfNodePtr>& control_nodes,
  std::unordered_map<FuncGraphPtr, std::vector<std::vector<AnfNodePtr>>> *graph_to_real_parameters) {
  MS_LOG(ERROR) << "hello boy *********************************** FetchGraphToRealParameterMap";
  for (const auto &control_node : control_nodes) {
    const auto &cnode = control_node->cast<CNodePtr>();
    const auto &inputs = cnode->inputs();
    if (inputs[0]->isa<CNode>()) {
      const auto &switch_cnode = inputs[0]->cast<CNodePtr>();
      const auto &switch_inputs = switch_cnode->inputs();
      // switch
      if (AnfAlgo::CheckPrimitiveType(switch_cnode, prim::kPrimSwitch)) {
        MS_LOG(ERROR) << "hello boy *********************************** FetchGraphToRealParameterMap";
        for (size_t i = kSwitchTrueBranchPos; i < kSwitchInputNum; ++i) {
          const auto &partial_node = switch_inputs[i];
          MS_LOG(ERROR) << "hello boy *********************************** FetchGraphToRealParameterMap:"
                        << AnfAlgo::GetNodeDebugString(partial_node);
          const auto &func_graph = GetFuncGraphFromPartial(partial_node);
          MS_LOG(ERROR) << "hello boy *********************************** FetchGraphToRealParameterMap";
          std::vector<AnfNodePtr> parameters;
          const auto &partial_inputs = partial_node->cast<CNodePtr>()->inputs();
          for (size_t i = kPartialInputStartPos; i < partial_inputs.size(); ++i) {
            if ((!IsPersistentDeviceTensor(partial_inputs[i])) && (!HasAbstractMonad(partial_inputs[i]))) {
              MS_LOG(ERROR) << "hello boy *********************************** FetchGraphToRealParameterMap push parameter:"
                << AnfAlgo::GetNodeDebugString(partial_inputs[i]);
              parameters.emplace_back(partial_inputs[i]);
            }
          }
          MS_LOG(ERROR) << "hello boy *********************************** FetchGraphToRealParameterMap";
          (*graph_to_real_parameters)[func_graph].emplace_back(parameters);
        }
      } else if (AnfAlgo::CheckPrimitiveType(inputs[0], prim::kPrimSwitchLayer)) {
        auto tuple_inputs = switch_inputs[kSwitchLayerBranchPos]->cast<CNodePtr>()->inputs();
        for (size_t i = kMakeTupleInputStartPos; i < tuple_inputs.size(); ++i) {
          if (AnfAlgo::CheckPrimitiveType(tuple_inputs[i], prim::kPrimPartial)) {
            const auto &func_graph = GetFuncGraphFromPartial(tuple_inputs[i]);
            std::vector<AnfNodePtr> parameters;
            const auto &partial_inputs = tuple_inputs[i]->cast<CNodePtr>()->inputs();
            for (size_t i = kPartialInputStartPos; i < partial_inputs.size(); ++i) {
              if ((!IsPersistentDeviceTensor(partial_inputs[i])) && (!HasAbstractMonad(partial_inputs[i]))) {
                parameters.emplace_back(partial_inputs[i]);
              }
            }
            for (size_t i = kCallInputStartPos; i < inputs.size(); ++i) {
              if ((!IsPersistentDeviceTensor(inputs[i])) && (!HasAbstractMonad(inputs[i]))) {
                parameters.emplace_back(inputs[i]);
              }
            }
            (*graph_to_real_parameters)[func_graph].emplace_back(parameters);
          } else if (tuple_inputs[i]->isa<ValueNode>() && IsValueNode<FuncGraph>(tuple_inputs[i])) {
            const auto &func_graph = GetValueNode<FuncGraphPtr>(tuple_inputs[i]);
            std::vector<AnfNodePtr> parameters;
            for (size_t i = kCallInputStartPos; i < inputs.size(); ++i) {
              if ((!IsPersistentDeviceTensor(inputs[i])) && (!HasAbstractMonad(inputs[i]))) {
                parameters.emplace_back(inputs[i]);
              }
            }
            (*graph_to_real_parameters)[func_graph].emplace_back(parameters);
          }
        }
      } else {
        MS_LOG(EXCEPTION) << "Unable to identify call node" << switch_cnode->DebugString();
      }
    } else if (inputs[0]->isa<ValueNode>() && IsValueNode<FuncGraph>(inputs[0])) {
      const auto &func_graph = GetValueNode<FuncGraphPtr>(inputs[0]);
      std::vector<AnfNodePtr> parameters;
      for (size_t i = kCallInputStartPos; i < inputs.size(); ++i) {
        if ((!IsPersistentDeviceTensor(inputs[i])) && (!HasAbstractMonad(inputs[i]))) {
          parameters.emplace_back(inputs[i]);
        }
      }
      (*graph_to_real_parameters)[func_graph].emplace_back(parameters);
    }
  }
}

std::vector<AnfNodePtr> FetchInputNodeByParameter(
  const AnfNodePtr &parameter, const std::vector<AnfNodePtr> &host_ds_parameters,
  std::vector<AnfNodePtr> *invalid_inputs,
  const std::unordered_map<FuncGraphPtr, std::vector<std::vector<AnfNodePtr>>> &graph_to_real_parameters) {
  std::vector<AnfNodePtr> input_nodes;
  if (find((*invalid_inputs).begin(), (*invalid_inputs).end(), parameter) != (*invalid_inputs).end()) {
    return input_nodes;
  }
  (*invalid_inputs).emplace_back(parameter);

  if (find(host_ds_parameters.begin(), host_ds_parameters.end(), parameter) != host_ds_parameters.end()) {
    input_nodes.emplace_back(parameter);
    return input_nodes;
  }

  const auto &func_graph = parameter->func_graph();
  if (graph_to_real_parameters.find(func_graph) == graph_to_real_parameters.end()) {
    return input_nodes;
  }

  std::vector<AnfNodePtr> self_inputs;
  for (const auto &input : func_graph->get_inputs()) {
    if (!HasAbstractMonad(input)) {
      self_inputs.emplace_back(input);
    }
  }
  size_t pos = find(self_inputs.begin(), self_inputs.end(), parameter) - self_inputs.begin();
  for (const auto parameters : graph_to_real_parameters.at(func_graph)) {
    const auto input = parameters[pos];
    if (input->isa<CNode>()) {
      input_nodes.emplace_back(input);
    } else if (input->isa<Parameter>()) {
      auto inputs = FetchInputNodeByParameter(input, host_ds_parameters, invalid_inputs, graph_to_real_parameters);
      input_nodes.insert(input_nodes.end(), inputs.begin(), inputs.end());
    }
  }
  return input_nodes;
}

void GraphScheduler::FetchGatherActorBackendNode(const GraphCompilerInfo &graph_compiler_info,
                                                 const FrontToBackendNodeWithContext &front_to_backend_parameter) {
  std::unordered_map<FuncGraphPtr, std::vector<std::vector<AnfNodePtr>>> graph_to_real_parameters;
  FetchGraphToRealParameterMap(graph_compiler_info.control_nodes_, &graph_to_real_parameters);

  for (const auto graph_to_real_parameter : graph_to_real_parameters) {
    const auto &func_graph = graph_to_real_parameter.first;
    const auto &actor_name = func_graph->ToString();
    MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
    auto actor = FetchActor(actor_name);
    if (actor == nullptr) {
      MS_LOG(EXCEPTION) << "Cannot find gather actor of funcgraph:" << actor_name;
    }
    
    std::vector<AnfNodePtr> graph_inputs;
    for (const auto &input : func_graph->get_inputs()) {
      if (!HasAbstractMonad(input)) {
        graph_inputs.emplace_back(input);
      }
    }
    MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode actor:"
                  << names[actor->GetAID()] << "  funcgraph:" << actor_name;
    auto gather_actor = dynamic_cast<GatherActor *>(actor);
    for (const auto parameters : graph_to_real_parameter.second) {
      MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode parameters size:"
                    << parameters.size() << "  graph_inputs size:" << graph_inputs.size();
      if (parameters.size() != graph_inputs.size()) {
        MS_LOG(EXCEPTION) << "Parameters num is invalid, current:" << parameters.size()
                          << " need:" << graph_inputs.size();
      }
      for (size_t i = 0; i < parameters.size(); ++i) {
        MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
        if (parameters[i]->isa<Parameter>()) {
          MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
          std::vector<AnfNodePtr> invalid_inputs;
          std::vector<AnfNodePtr> front_inputs = FetchInputNodeByParameter(
            parameters[i], graph_compiler_info.origin_parameters_order_, &invalid_inputs, graph_to_real_parameters);
          for (const auto &front_input : front_inputs) {
            const auto node_with_index = AnfAlgo::VisitKernelWithReturnType(front_input, 0);
            if (node_with_index.first->isa<Parameter>()) {
              const auto &iter = front_to_backend_parameter.find(parameters[i]);
              if (iter == front_to_backend_parameter.end()) {
                MS_LOG(EXCEPTION) << "Cannot find backend node of node:"
                                  << AnfAlgo::GetNodeDebugString(node_with_index.first);
              }
              gather_actor->front_to_backend_parameter_[graph_inputs[i]].push_back({iter->second.first, 0});
            } else {
              const auto iter = front_node_to_actor_.find(node_with_index.first);
              if (iter == front_node_to_actor_.end()) {
                MS_LOG(EXCEPTION) << "Cannot find actor of front node:"
                                  << AnfAlgo::GetNodeDebugString(node_with_index.first);
              }
              const auto kernel = iter->second->kernel_;
              gather_actor->front_to_backend_parameter_[graph_inputs[i]].push_back({kernel, node_with_index.second});
            }
          }

          // gather_actor->front_to_backend_parameter_[graph_parameter[i]].push_back({iter->second.first, 0});
          MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
        } else {
          MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
          const auto node_with_index = AnfAlgo::VisitKernelWithReturnType(parameters[i], 0);
          if (front_node_to_actor_.find(node_with_index.first) == front_node_to_actor_.end()) {
            MS_LOG(EXCEPTION) << "Cannot find backend node of node:"
                              << AnfAlgo::GetNodeDebugString(node_with_index.first);
          }
          const auto &kernel = front_node_to_actor_[node_with_index.first]->kernel_;
          gather_actor->front_to_backend_parameter_[graph_inputs[i]].push_back({kernel, node_with_index.second});
          MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
        }
        MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
      }
      MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
    }
    MS_LOG(ERROR) << "hello boy *********************************** FetchGatherActorBackendNode";
  }
}

std::pair<AnfNodePtr, DeviceContext *> GetBackendNodeByFrontNode(
  const AnfNodePtr &front_node, const std::unordered_map<AnfNodePtr, std::vector<AnfNodePtr>> &front_to_front_parameter,
  const std::unordered_map<AnfNodePtr, std::pair<AnfNodePtr, DeviceContext *>> &front_to_backend_parameter,
  std::set<AnfNodePtr> *invalid_node) {
  if ((*invalid_node).find(front_node) != (*invalid_node).end()) {
    return std::pair<AnfNodePtr, DeviceContext *>();
  }
  (*invalid_node).insert(front_node);
  const auto front_to_backend_iter = front_to_backend_parameter.find(front_node);
  if (front_to_backend_iter != front_to_backend_parameter.end()) {
    return front_to_backend_iter->second;
  }
  const auto &front_to_front_iter = front_to_front_parameter.find(front_node);
  if (front_to_front_iter == front_to_front_parameter.end()) {
    return std::pair<AnfNodePtr, DeviceContext *>();  
  }
  for (const auto &next_node : front_to_front_iter->second) {
    auto banckend_node =
      GetBackendNodeByFrontNode(next_node, front_to_front_parameter, front_to_backend_parameter, invalid_node);
    if (banckend_node.first != nullptr) {
      return banckend_node;
    }
  }
  return std::pair<AnfNodePtr, DeviceContext *>();  
}

void GraphScheduler::GetFrontToBackendParameterMap(
  const GraphCompilerInfo &graph_compiler_info,
  std::unordered_map<AnfNodePtr, std::pair<AnfNodePtr, DeviceContext *>> *front_to_backend_parameter) {
  for (size_t i = 0; i < graph_compiler_info.graphs_.size(); ++i) {
    const auto &graph = graph_compiler_info.graphs_[i];
    auto device_context = graph_compiler_info.device_contexts_[i];
    for (const auto &parameter : graph->parameters()) {
      auto front_node = graph->GetFrontAnfByBackendAnf(parameter);
      if (front_node != nullptr && front_node->isa<Parameter>() &&
          (*front_to_backend_parameter).find(front_node) == (*front_to_backend_parameter).end()) {
        (*front_to_backend_parameter)[front_node] = {parameter, device_context};
      }
    }
  }

  std::unordered_map<AnfNodePtr, std::vector<AnfNodePtr>> front_to_front_parameter;
  std::unordered_map<AnfNodePtr, std::vector<AnfNodePtr>> format_to_real_parameter;
  GetFrontToFrontParameterMap(graph_compiler_info, &front_to_front_parameter, &format_to_real_parameter);
  for (const auto &node_pair : front_to_front_parameter) {
    for (const auto &value_node : node_pair.second) {
      MS_LOG(ERROR) << "hello boy ************************************** front to front, key:"
                    << AnfAlgo::GetNodeDebugString(node_pair.first)
                    << " value:" << AnfAlgo::GetNodeDebugString(value_node);
    }
  }

  for (const auto &front_pair : front_to_front_parameter) {
    std::set<AnfNodePtr> invalid_node;
    auto backend_node =
      GetBackendNodeByFrontNode(front_pair.first, front_to_front_parameter, *front_to_backend_parameter, &invalid_node);
    if (backend_node.first != nullptr) {
      (*front_to_backend_parameter)[front_pair.first] = backend_node;
    }
  } 
}

void GraphScheduler::DumpActor(const ActorSet *actor_set, const GraphCompilerInfo &graph_compiler_info) const {
  MS_EXCEPTION_IF_NULL(actor_set);
  const auto &context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (!save_graphs) {
    return;
  }
  auto save_graphs_path = context_ptr->get_param<std::string>(MS_CTX_SAVE_GRAPHS_PATH);
  if (save_graphs_path.empty()) {
    save_graphs_path = ".";
  }

  std::string filename = save_graphs_path + "/actor_set_" + actor_set->name_ + ".ir";
  std::ofstream ofs(filename);
  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open file [" << filename << "] failed!";
    return;
  }

  ofs << "[Device tensor stores]\n";
  DumpDeviceTensorStore(graph_compiler_info, ofs);

  ofs << "\n\n[Data source actors]\n";
  for (const auto &data_source_actor : actor_set->data_source_actors_) {
    DumpDSActor(data_source_actor.get(), ofs);
  }

  ofs << "\n\n[Kernel actors]\n";
  for (const auto &kernel_actor : actor_set->kernel_actors_) {
    DumpKernelActor(kernel_actor.get(), ofs);
  }

  ofs << "\n\n[No input kernel actors]\n";
  for (const auto &no_input_kernel_actor : actor_set->no_input_kernel_actors_) {
    DumpKernelActor(no_input_kernel_actor.get(), ofs);
  }

  ofs << "\n\n[Copy actors]\n";
  for (const auto &copy_actor : actor_set->copy_actors_) {
    DumpCopyActor(copy_actor.get(), ofs);
  }

  ofs << "\n\n[Loop count actor]\n";
  const auto &loop_count_actor = actor_set->loop_count_actor_;
  if (loop_count_actor != nullptr) {
    DumpLoopCountActor(loop_count_actor.get(), ofs);
  }

  ofs << "\n\n[Output actor]\n";
  const auto &output_actor = actor_set->output_actor_;
  if (output_actor != nullptr) {
    DumpOutputActor(output_actor.get(), ofs);
  }
}

void GraphScheduler::DumpBaseActor(const OpActor<DeviceTensor> *actor, std::ofstream &ofs) const {
  MS_EXCEPTION_IF_NULL(actor);

  const auto &output_op_arrows = actor->output_op_arrows();
  ofs << "\t\toutput_data_arrows:" << output_op_arrows.size() << "\n ";
  for (const auto &data_arrow : output_op_arrows) {
    MS_EXCEPTION_IF_NULL(data_arrow);
    ofs << "\t\t\tfrom_output_index:" << data_arrow->from_output_index_
        << "\tto_actor_name:" << data_arrow->to_op_id_.Name() << "\tto_input_index:" << data_arrow->to_input_index_
        << "\n";
  }

  const auto &output_op_controls = actor->output_op_controls();
  ofs << "\t\toutput_control_arrows:" << output_op_controls.size() << "\n ";
  for (const auto &aid : output_op_controls) {
    ofs << "\t\t\tto_actor_name:" << aid.Name() << "\n";
  }
}

void GraphScheduler::DumpDSActor(const DataSourceActor *actor, std::ofstream &ofs) const {
  MS_EXCEPTION_IF_NULL(actor);
  const auto &actor_name = actor->GetAID().Name();

  if (actor_name.find("_DeviceDSActor") != string::npos) {
    // Dump the member info of device queue data source actor.
    const auto &device_queue_ds_actor = dynamic_cast<const DeviceQueueDataSourceActor *>(actor);
    MS_EXCEPTION_IF_NULL(device_queue_ds_actor->device_context_);
    ofs << "\tactor_name:" << actor_name
        << "\tdevice_context:" << device_queue_ds_actor->device_context_->device_context_key().ToString() << "\n";
    const auto &data_kernel = device_queue_ds_actor->data_kernel_;
    MS_EXCEPTION_IF_NULL(data_kernel);
    ofs << "\t\tdata_kernel_name:" << data_kernel->fullname_with_scope()
        << "\tinput_number:" << AnfAlgo::GetInputTensorNum(data_kernel)
        << "\toutput_number:" << AnfAlgo::GetOutputTensorNum(data_kernel) << "\n";
    for (size_t i = 0; i < AnfAlgo::GetOutputTensorNum(data_kernel); ++i) {
      const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(data_kernel, i, false);
      MS_EXCEPTION_IF_NULL(device_tensor);
      ofs << "\t\t\toutput_index:" << i << "\tptr:" << device_tensor->GetPtr() << "\tsize:" << device_tensor->GetSize()
          << "\toriginal_ref_count:" << device_tensor->original_ref_count() << "\n ";
    }
  } else if (actor_name.find("_HostDSActor") != string::npos) {
    // Dump the member info of host queue data source actor.
    ofs << "\tactor_name:" << actor_name << "\n";
    const auto &host_queue_ds_actor = dynamic_cast<const HostQueueDataSourceActor *>(actor);
    ofs << "\t\tdata_nodes:" << host_queue_ds_actor->data_nodes_.size() << "\n";
    for (size_t i = 0; i < host_queue_ds_actor->data_nodes_.size(); ++i) {
      const auto &data_node = host_queue_ds_actor->data_nodes_[i];
      MS_EXCEPTION_IF_NULL(data_node);
      const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(data_node, 0, false);
      MS_EXCEPTION_IF_NULL(device_tensor);
      ofs << "\t\t\tnode_order_number:" << i << "\tnode_name:" << data_node->fullname_with_scope()
          << "\tptr:" << device_tensor->GetPtr() << "\tsize:" << device_tensor->GetSize()
          << "\toriginal_ref_count:" << device_tensor->original_ref_count()
          << "\tdevice_context:" << host_queue_ds_actor->device_contexts_[i]->device_context_key().ToString() << "\n";
    }
  }

  DumpBaseActor(actor, ofs);

  ofs << "\t\toutput_result_arrows:" << actor->output_result_arrows_.size() << "\n ";
  for (const auto &result_arrow : actor->output_result_arrows_) {
    MS_EXCEPTION_IF_NULL(result_arrow);
    ofs << "\t\t\tfrom_output_index:" << result_arrow->from_output_index_
        << "\tto_actor_name:" << result_arrow->to_op_id_.Name()
        << "\toutput_node_position:" << result_arrow->to_input_index_ << "\n";
  }
  ofs << "\n";
}

void GraphScheduler::DumpLoopCountActor(const LoopCountActor *actor, std::ofstream &ofs) const {
  MS_EXCEPTION_IF_NULL(actor);
  ofs << "\tactor_name:" << actor->GetAID().Name() << "\tloop_count:" << actor->loop_count_
      << "\tinput_controls_num:" << actor->branch_id_to_input_controls_num_.at(kMainBranchID) << "\n";

  ofs << "\t\toutput_control_arrows:" << (actor->data_source_aids_.size() + actor->no_input_kernel_aids_.size() + 1)
      << "\n ";
  for (const auto &aid : actor->data_source_aids_) {
    ofs << "\t\t\tto_actor_name:" << aid.Name() << "\n";
  }
  for (const auto &aid : actor->no_input_kernel_aids_) {
    ofs << "\t\t\tto_actor_name:" << aid.Name() << "\n";
  }
  ofs << "\t\t\tto_actor_name:" << actor->output_aid_.Name() << "\n";
}

void GraphScheduler::DumpKernelActor(const KernelActor *actor, std::ofstream &ofs) const {
  MS_EXCEPTION_IF_NULL(actor);
  MS_EXCEPTION_IF_NULL(actor->device_context_);
  ofs << "\tactor_name:" << actor->GetAID().Name()
      << "\tdevice_context:" << actor->device_context_->device_context_key().ToString()
      << "\tinput_data_num:" << actor->input_datas_num_ << "\tinput_controls_num:" << actor->input_controls_num_
      << "\n";

  const auto &kernel = actor->kernel_;
  MS_EXCEPTION_IF_NULL(kernel);
  ofs << "\t\tkernel_name:" << kernel->fullname_with_scope() << "\tinput_number:" << AnfAlgo::GetInputTensorNum(kernel)
      << "\toutput_number:" << AnfAlgo::GetOutputTensorNum(kernel) << "\n";
  for (size_t i = 0; i < AnfAlgo::GetOutputTensorNum(kernel); ++i) {
    const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(kernel, i, false);
    MS_EXCEPTION_IF_NULL(device_tensor);
    ofs << "\t\t\toutput_index:" << i << "\tptr:" << device_tensor->GetPtr() << "\tsize:" << device_tensor->GetSize()
        << "\toriginal_ref_count:" << device_tensor->original_ref_count() << "\n ";
  }

  ofs << "\t\tdevice_tensor_stores:" << actor->device_tensor_store_keys_.size() << "\n ";
  for (const auto &device_tensor_store_key : actor->device_tensor_store_keys_) {
    MS_EXCEPTION_IF_NULL(device_tensor_store_key.second);
    ofs << "\t\t\tto_input_index:" << device_tensor_store_key.first
        << "\tfrom_node_name:" << device_tensor_store_key.second->fullname_with_scope() << "\n";
  }

  DumpBaseActor(actor, ofs);

  ofs << "\t\toutput_result_arrows:" << actor->output_result_arrows_.size() << "\n ";
  for (const auto &result_arrow : actor->output_result_arrows_) {
    MS_EXCEPTION_IF_NULL(result_arrow);
    ofs << "\t\t\tfrom_output_index:" << result_arrow->from_output_index_
        << "\tto_actor_name:" << result_arrow->to_op_id_.Name()
        << "\toutput_node_position:" << result_arrow->to_input_index_ << "\n";
  }
  ofs << "\n";
}

void GraphScheduler::DumpOutputActor(const OutputActor *actor, std::ofstream &ofs) const {
  MS_EXCEPTION_IF_NULL(actor);
  ofs << "\tactor_name:" << actor->GetAID().Name() << "\tloop_count:" << actor->loop_count_
      << "\toutputs_num:" << actor->outputs_num_ << "\n";

  ofs << "\t\tdevice_tensor_store_keys:" << actor->device_tensor_store_keys_.size() << "\n ";
  for (const auto &device_tensor_store_key : actor->device_tensor_store_keys_) {
    MS_EXCEPTION_IF_NULL(device_tensor_store_key.second);
    ofs << "\t\t\toutput_node_position:" << device_tensor_store_key.first
        << "\toutput_node_name:" << device_tensor_store_key.second->fullname_with_scope() << "\n";
  }
}

void GraphScheduler::DumpCopyActor(const CopyActor *actor, std::ofstream &ofs) const {
  MS_EXCEPTION_IF_NULL(actor);
  MS_EXCEPTION_IF_NULL(actor->input_device_context_);
  MS_EXCEPTION_IF_NULL(actor->output_device_context_);
  ofs << "\tactor_name:" << actor->GetAID().Name()
      << "\tinput_device_context:" << actor->input_device_context_->device_context_key().ToString()
      << "\toutput_device_context:" << actor->output_device_context_->device_context_key().ToString()
      << "\tinput_data_num:" << actor->input_datas_num_ << "\tinput_controls_num:" << actor->input_controls_num_
      << "\n";

  auto device_tensor = actor->output_;
  if (device_tensor != nullptr) {
    ofs << "\t\toutput_index:" << 0 << "\tptr:" << device_tensor->GetPtr() << "\tsize:" << device_tensor->GetSize()
        << "\toriginal_ref_count:" << device_tensor->original_ref_count() << "\n ";
  }

  if (actor->device_tensor_store_key_.second != nullptr) {
    ofs << "\t\tdevice_tensor_stores:" << 1 << "\n ";
    ofs << "\t\t\tto_input_index:" << actor->device_tensor_store_key_.first
        << "\tfrom_node_name:" << actor->device_tensor_store_key_.second->fullname_with_scope() << "\n";
  }

  DumpBaseActor(actor, ofs);
  ofs << "\n";
}

void GraphScheduler::DumpDeviceTensorStore(const GraphCompilerInfo &graph_compiler_info, std::ofstream &ofs) const {
  for (const auto &graph : graph_compiler_info.graphs_) {
    MS_EXCEPTION_IF_NULL(graph);
    ofs << "\tgraph id:" << graph->graph_id() << "\n";

    for (auto &value_node : graph->graph_value_nodes()) {
      MS_EXCEPTION_IF_NULL(value_node);
      if (!AnfAlgo::OutputAddrExist(value_node, 0)) {
        continue;
      }
      ofs << "\t\tdevcie tensor key:" << value_node->fullname_with_scope() << "\n";
      const auto device_tensors = DeviceTensorStore::GetInstance().Fetch(value_node.get());
      for (const auto &device_tensor : device_tensors) {
        ofs << "\t\t\tdevcie tensor value:" << device_tensor << "\tptr:" << device_tensor->GetPtr()
            << "\tsize:" << device_tensor->GetSize() << "\toriginal_ref_count:" << device_tensor->original_ref_count()
            << "\tdevice_type:" << device_tensor->DeviceType() << "\n ";
      }
    }

    for (auto &input_node : graph->input_nodes()) {
      MS_EXCEPTION_IF_NULL(input_node);
      if (!IsPersistentDeviceTensor(input_node)) {
        continue;
      }
      const auto &front_node = FetchFrontNodeByBackendNode(input_node, graph);
      ofs << "\t\tdevcie tensor key:" << front_node->fullname_with_scope() << "\n";
      const auto device_tensors = DeviceTensorStore::GetInstance().Fetch(front_node.get());
      for (const auto &device_tensor : device_tensors) {
        ofs << "\t\t\tdevcie tensor value:" << device_tensor << "\tptr:" << device_tensor->GetPtr()
            << "\tsize:" << device_tensor->GetSize() << "\toriginal_ref_count:" << device_tensor->original_ref_count()
            << "\tdevice_type:" << device_tensor->DeviceType() << "\n ";
      }
    }
    ofs << "\n";
  }
}
}  // namespace runtime
}  // namespace mindspore
