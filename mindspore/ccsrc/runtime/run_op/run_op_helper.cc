/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "runtime/run_op/run_op_helper.h"

#include "utils/log_adapter.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/convert_utils.h"
#include "runtime/device/ms_device_shape_transfer.h"
#include "runtime/run_op/op_runtime_info.h"

namespace mindspore::runtime {
// 1. Device type is different in heterogeneous scenes.
// 2. The device address format is different.
void UpdateInputTensorFromDevice(const std::vector<AnfNodePtr> &input_nodes,
                                 const std::vector<tensor::TensorPtr> &input_tensors,
                                 const device::DeviceContext *device_context) {
  MS_LOG(DEBUG) << "Start";
  auto input_size = input_nodes.size();
  for (size_t i = 0; i < input_size; ++i) {
    auto &tensor = input_tensors[i];
    auto &input_node = input_nodes[i];
    auto tensor_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor->device_address());
    auto node_address = AnfAlgo::GetMutableOutputAddr(input_node, 0);
    // node_address can't be null
    MS_EXCEPTION_IF_NULL(node_address);
    if (tensor_address != nullptr) {
      if (tensor_address->DeviceType() != device_context->GetDeviceAddressType() ||
          tensor_address->format() != node_address->format()) {
        // Need wait for OpExecutor task finish
        tensor->data_sync();
        // If tensor address is null, we will set Parameter address to the Tensor.
        tensor->set_device_address(nullptr);
      }
    }
  }
  MS_LOG(DEBUG) << "End";
}

void UpdateInputNodeDeviceAddress(const std::vector<AnfNodePtr> &input_nodes,
                                  const std::vector<tensor::TensorPtr> &input_tensors,
                                  const device::DeviceContext *device_context) {
  MS_LOG(DEBUG) << "Start";
  auto input_size = input_nodes.size();
  auto tensor_size = input_tensors.size();
  if (input_size != tensor_size) {
    MS_LOG(EXCEPTION) << "input node size:" << input_size << " not equal to tensors size:" << tensor_size;
  }
  for (size_t i = 0; i < input_size; ++i) {
    auto &input_node = input_nodes[i];
    auto &input_tensor = input_tensors[i];
    auto tensor_address = std::dynamic_pointer_cast<device::DeviceAddress>(input_tensor->device_address());
    auto node_address = AnfAlgo::GetMutableOutputAddr(input_node, 0);

    MS_EXCEPTION_IF_NULL(node_address);
    if (tensor_address == nullptr) {
      input_tensor->set_device_address(node_address);
      input_tensor->set_sync_status(kNeedSyncHostToDevice);
    }

    // The DeviceType and format of DeviceAddress is always the same after UpdateInputTensor
    if (tensor_address != nullptr && tensor_address != node_address) {
      AnfAlgo::SetOutputAddr(tensor_address, 0, input_node.get());
    }
  }
  MS_LOG(DEBUG) << "End";
}

void UpdateRefNodeOutputDeviceAddress(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto ref_node_map = graph->GetRefMap();
  for (const auto &iter : ref_node_map) {
    auto &output_pair = iter.first;
    auto &input_pair = iter.second;
    auto &ref_node = output_pair.first;
    auto output_index = output_pair.second;
    auto &input_node = input_pair.first;
    auto input_node_output_index = input_pair.second;

    auto input_addr = AnfAlgo::GetMutableOutputAddr(input_node, input_node_output_index, false);
    auto ref_node_output_addr = AnfAlgo::GetMutableOutputAddr(ref_node, output_index, false);
    if (input_addr != ref_node_output_addr) {
      AnfAlgo::SetOutputAddr(input_addr, output_index, ref_node.get());
    }
  }
}

void CopyTensorDataToDevice(const tensor::TensorPtr &tensor, const AnfNodePtr &node,
                            const device::DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(tensor);
  MS_EXCEPTION_IF_NULL(device_context);
  auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor->device_address());

  if ((device_address->GetPtr() == nullptr) &&
      (!device_context->AllocateMemory(device_address.get(), device_address->GetSize()))) {
    MS_LOG(EXCEPTION) << "Allocate memory failed";
  }

  // Copy data from host tensor to device.
  auto tensor_size = LongToSize(tensor->data().nbytes());
  auto tensor_type = tensor->data_type();
  if (!device_address->SyncHostToDevice(trans::GetRuntimePaddingShape(node, 0), tensor_size, tensor_type,
                                        tensor->data_c(), tensor->device_info().host_format_)) {
    MS_LOG(EXCEPTION) << "SyncHostToDevice failed";
  }
}

void CopyDataForTensorValue(const ValueNodePtr &node, const device::DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(device_context);

  auto &node_value = node->value();
  MS_EXCEPTION_IF_NULL(node_value);

  std::vector<tensor::TensorPtr> tensors;
  TensorValueToTensor(node_value, &tensors);
  for (size_t i = 0; i < tensors.size(); i++) {
    const auto &tensor = tensors[i];
    MS_EXCEPTION_IF_NULL(tensor);

    const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(node, i, false);
    MS_EXCEPTION_IF_NULL(device_tensor);
    if (device_tensor->GetPtr() != nullptr) {
      return;
    }
    tensor->set_device_address(device_tensor);
    CopyTensorDataToDevice(tensor, node, device_context);
  }
}

void CopyDataForStringValue(const ValueNodePtr &node, const device::DeviceContext *device_context) {
  const auto &device_tensor = AnfAlgo::GetMutableOutputAddr(node, 0, false);
  MS_EXCEPTION_IF_NULL(device_tensor);
  // If the ptr of device tensor is not nullptr, it indicates that the device data has been prepared.
  if (device_tensor->GetPtr() != nullptr) {
    return;
  }

  if (!device_context->AllocateMemory(device_tensor.get(), device_tensor->GetSize())) {
    MS_LOG(EXCEPTION) << "Allocate memory failed";
  }

  auto &node_value = node->value();
  MS_EXCEPTION_IF_NULL(node_value);
  // Copy data to device.
  auto value = GetValue<std::string>(node_value);
  size_t tensor_size = value.size();
  ShapeVector shape = {1, SizeToLong(tensor_size)};
  if (!device_tensor->SyncHostToDevice(shape, tensor_size, kNumberTypeUInt8, value.data())) {
    MS_LOG(EXCEPTION) << "SyncHostToDevice failed";
  }
}

// Determine the address of the graph and do not change the address in subsequent executions
void UpdateRuntimeInfo(const KernelGraphPtr &graph, const std::vector<tensor::TensorPtr> &tensors_without_value_mask,
                       const device::DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(DEBUG) << "Start";
  const auto &input_nodes = graph->input_nodes();
  UpdateInputTensorFromDevice(input_nodes, tensors_without_value_mask, device_context);
  UpdateInputNodeDeviceAddress(input_nodes, tensors_without_value_mask, device_context);
  UpdateRefNodeOutputDeviceAddress(graph);
  MS_LOG(DEBUG) << "End";
}

void CopyDataForValueNode(const KernelGraphPtr &graph, const device::DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(DEBUG) << "Start";
  const auto &value_nodes = graph->graph_value_nodes();
  for (const auto &value_node : value_nodes) {
    auto &node_value = value_node->value();
    MS_EXCEPTION_IF_NULL(node_value);
    if (node_value->isa<tensor::Tensor>() || node_value->isa<ValueTuple>()) {
      CopyDataForTensorValue(value_node, device_context);
    } else if (node_value->isa<StringImm>()) {
      CopyDataForStringValue(value_node, device_context);
    } else {
      MS_LOG(EXCEPTION) << "Unknown value node type:" << value_node->DebugString();
    }
  }
  MS_LOG(DEBUG) << "End";
}

void CopyDataForParameter(const std::vector<AnfNodePtr> &input_nodes,
                          const std::vector<tensor::TensorPtr> &input_tensors,
                          const device::DeviceContext *device_context) {
  MS_LOG(DEBUG) << "Start";
  auto input_size = input_nodes.size();
  for (size_t i = 0; i < input_size; ++i) {
    if (input_tensors[i]->NeedSyncHostToDevice()) {
      CopyTensorDataToDevice(input_tensors[i], input_nodes[i], device_context);
      input_tensors[i]->set_sync_status(kNoNeedSync);
    }
  }
  MS_LOG(DEBUG) << "End";
}

// Host to Device or Device to Host
void CopyDataToDevice(const KernelGraphPtr &graph, const std::vector<tensor::TensorPtr> &input_tensors,
                      const device::DeviceContext *device_context) {
  CopyDataForValueNode(graph, device_context);
  CopyDataForParameter(graph->input_nodes(), input_tensors, device_context);
}

void MallocForKernel(const KernelGraphPtr &graph, const device::DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(device_context);
  const auto &execution_order = graph->execution_order();
  for (const auto &node : execution_order) {
    auto runtime_info = node->user_data<runtime::OpRuntimeInfo>();
    MS_EXCEPTION_IF_NULL(runtime_info);
    auto output_size = runtime_info->GetOutputSize();
    for (size_t i = 0; i < output_size; ++i) {
      auto device_address = runtime_info->GetOutputDeviceAddress(i);
      MS_EXCEPTION_IF_NULL(device_address);
      if (!device_context->AllocateMemory(device_address.get(), device_address->GetSize())) {
        MS_LOG(EXCEPTION) << "Allocate memory failed";
      }
    }

    auto workspace_size = runtime_info->GetWorkspaceSize();
    for (size_t i = 0; i < workspace_size; ++i) {
      auto device_address = runtime_info->GetWorkspaceDeviceAddress(i);
      MS_EXCEPTION_IF_NULL(device_address);
      if (!device_context->AllocateMemory(device_address.get(), device_address->GetSize())) {
        MS_LOG(EXCEPTION) << "Allocate memory failed";
      }
    }
  }
}

// kernel_mode launch
void LaunchKernels(const KernelGraphPtr &graph, const device::DeviceContext *device_context, bool is_dynamic_shape) {
  MS_EXCEPTION_IF_NULL(device_context);
  MS_LOG(DEBUG) << "Start";

  // Get device address from OpRuntimeInfo
  auto &execution_order = graph->execution_order();
  for (auto const &node : execution_order) {
    auto runtime_info = node->user_data<runtime::OpRuntimeInfo>();
    MS_EXCEPTION_IF_NULL(runtime_info);

    // Kernel input
    auto input_size = runtime_info->GetInputSize();
    kernel::AddressPtrList inputs;
    for (size_t i = 0; i < input_size; ++i) {
      auto device_address = runtime_info->GetInputDeviceAddress(i);
      MS_EXCEPTION_IF_NULL(device_address);
      inputs.emplace_back(
        std::make_shared<kernel::Address>(device_address->GetMutablePtr(), device_address->GetSize()));
      MS_LOG(DEBUG) << "input[" << i << "]:" << inputs.back()->addr << " size:" << inputs.back()->size;
    }

    // Workspace
    auto workspace_size = runtime_info->GetWorkspaceSize();
    kernel::AddressPtrList workspaces;
    for (size_t i = 0; i < workspace_size; ++i) {
      auto device_address = runtime_info->GetWorkspaceDeviceAddress(i);
      MS_EXCEPTION_IF_NULL(device_address);
      workspaces.emplace_back(
        std::make_shared<kernel::Address>(device_address->GetMutablePtr(), device_address->GetSize()));
      MS_LOG(DEBUG) << "workspace[" << i << "]:" << workspaces.back()->addr << " size:" << workspaces.back()->size;
    }

    // Output
    auto output_size = runtime_info->GetOutputSize();
    kernel::AddressPtrList outputs;
    for (size_t i = 0; i < output_size; ++i) {
      auto device_address = runtime_info->GetOutputDeviceAddress(i);
      outputs.emplace_back(
        std::make_shared<kernel::Address>(device_address->GetMutablePtr(), device_address->GetSize()));
      MS_LOG(DEBUG) << "output[" << i << "]:" << outputs.back()->addr << " size:" << outputs.back()->size;
    }

    device_context->LaunchKernel(node, inputs, workspaces, outputs, is_dynamic_shape);
  }
  MS_LOG(DEBUG) << "End";
}
}  // namespace mindspore::runtime
