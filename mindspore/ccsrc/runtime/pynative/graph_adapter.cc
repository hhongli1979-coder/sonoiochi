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

#include "runtime/pynative/graph_adapter.h"

#include <string>
#include <memory>
#include <vector>
#include "ir/tensor.h"
#include "include/common/utils/convert_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "runtime/graph_scheduler/device_tensor_store.h"

namespace mindspore::pynative {
namespace {
tensor::TensorPtr GetTensorFromValueNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<ValueNode>()) {
    return nullptr;
  }
  auto value_node = node->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  auto value = value_node->value();
  MS_EXCEPTION_IF_NULL(value);
  // ValueTuple is already expanded into tensors in backend.
  if (!value->isa<tensor::Tensor>()) {
    MS_LOG(DEBUG) << "Only need to process forward output tensor. value:" << value->ToString();
    return nullptr;
  }

  auto tensor = value->cast<tensor::TensorPtr>();
  return tensor;
}

void InitializeValueNodeRefCount(const KernelGraphPtr &graph) {
  for (auto &value_node : graph->graph_value_nodes()) {
    MS_EXCEPTION_IF_NULL(value_node);
    auto value = value_node->value();
    MS_EXCEPTION_IF_NULL(value);
    // ValueTuple has been expanded. So the value can only be a tensor or a constant.
    if (!value->isa<tensor::Tensor>()) {
      MS_LOG(DEBUG) << "value is not a tensor, value node:" << value_node->DebugString();
      continue;
    }

    auto tensor = value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->is_forward_output()) {
      if (!AnfAlgo::OutputAddrExist(value_node, 0)) {
        MS_LOG(WARNING) << "The forward output tensor address not exist, value_node " << value_node->DebugString();
        continue;
      }
      auto device_address = AnfAlgo::GetMutableOutputAddr(value_node, 0);
      if (device_address == nullptr) {
        MS_LOG(WARNING) << "The device address of value node:" << value_node->DebugString() << " is null";
        continue;
      }

      device_address->set_original_ref_count(0);
      device_address->ResetRefCount();
    }
  }
}
}  // namespace

void GraphAdapter::UpdateForwardOutputInBpropGraph(const KernelGraphPtr &graph) {
  // Update ValueNode device address
  for (auto &value_node : graph->graph_value_nodes()) {
    MS_EXCEPTION_IF_NULL(value_node);
    auto tensor = GetTensorFromValueNode(value_node);
    if (tensor == nullptr) {
      continue;
    }

    auto device_sync = tensor->device_address();
    if (device_sync == nullptr) {
      if (tensor->is_forward_output()) {
        MS_LOG(WARNING) << "Forward output " << tensor->ToString() << " device address is null";
      }
      continue;
    }

    auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(device_sync);
    auto front_node = AnfAlgo::FetchFrontNodeByBackendNode(value_node, *graph);

    auto old_address = runtime::DeviceTensorStore::GetInstance().Fetch(front_node.get());
    if (old_address.empty()) {
      MS_LOG(EXCEPTION) << "Get value node old device address empty";
    }
    MS_EXCEPTION_IF_NULL(old_address[0]);
    device_address->set_original_ref_count(old_address[0]->original_ref_count());
    device_address->ResetRefCount();
    MS_LOG(DEBUG) << "Forward output " << value_node->DebugString() << " address " << device_address.get()
                  << " ref_count " << device_address->ref_count();
    device_address->SetNodeIndex(value_node, 0);
    runtime::DeviceTensorStore::GetInstance().Insert(front_node.get(), device_address);
  }
}

bool GraphAdapter::ReplaceBpropGraphParameter(const KernelGraphPtr &graph,
                                              const std::vector<tensor::TensorPtr> &input_tensors) {
  size_t index = 0;
  bool changed = false;
  for (const auto &input_node : graph->input_nodes()) {
    auto params = common::AnfAlgo::GetAllOutput(input_node);
    for (const auto &param : params) {
      if (index >= input_tensors.size()) {
        MS_LOG(EXCEPTION) << "Parameter size out of range. Parameter index: " << index
                          << ", input size: " << input_tensors.size();
      }
      const auto &input_tensor = input_tensors[index++];
      const auto &tensor_address = input_tensor->device_address();
      auto address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor_address);
      if (address != nullptr) {
        auto tensor_format = address->format();
        auto param_format = AnfAlgo::GetOutputFormat(param, 0);
        if (tensor_format != param_format) {
          // Update parameter format
          auto kernel_build_info_builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
          kernel_build_info_builder->SetOutputsFormat(std::vector<std::string>{address->format()});
          kernel_build_info_builder->SetOutputsDeviceType(std::vector<TypeId>{address->type_id()});
          kernel_build_info_builder->SetOutputsReshapeType({input_tensor->padding_type()});
          AnfAlgo::SetOutputAddr(address, 0, param.get());
          AnfAlgo::SetSelectKernelBuildInfo(kernel_build_info_builder->Build(), param.get());

          // Update abstract
          auto type_of_tensor = input_tensor->Dtype();
          auto shape_of_tensor = input_tensor->shape();
          auto abstract = std::make_shared<abstract::AbstractTensor>(type_of_tensor, shape_of_tensor);
          param->set_abstract(abstract);
          changed = true;
        }
      }
    }
  }
  return changed;
}

// The device address of graph value node need to release
// if the value node is output of forward_graph in PyNative mode.
void GraphAdapter::GenerateRefCountForBpropValueNode(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  InitializeValueNodeRefCount(graph);

  auto execution_nodes = graph->execution_order();
  for (auto &node : execution_nodes) {
    std::vector<session::KernelWithIndex> real_inputs;
    common::AnfAlgo::GetRealInputs(node, &real_inputs);
    for (auto &real_input : real_inputs) {
      auto forward_output_tensor = GetTensorFromValueNode(real_input.first);
      if (forward_output_tensor == nullptr || !forward_output_tensor->is_forward_output()) {
        continue;
      }

      auto device_sync = forward_output_tensor->device_address();
      if (device_sync != nullptr) {
        device_sync->IncreaseOriginalRefCount();
        device_sync->ResetRefCount();
        MS_LOG(DEBUG) << "Tensor " << forward_output_tensor->ToString() << " device address " << device_sync.get()
                      << " ref_cout " << device_sync->ref_count() << " after increase";
      } else {
        MS_LOG(WARNING) << "The device_address of forward output value node " << forward_output_tensor->ToString()
                        << " is null";
      }
    }
  }
}
}  // namespace mindspore::pynative
