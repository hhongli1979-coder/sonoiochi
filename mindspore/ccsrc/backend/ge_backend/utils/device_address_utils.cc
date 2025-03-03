/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "backend/ge_backend/utils/device_address_utils.h"

#include <algorithm>
#include <string>
#include <map>
#include <vector>
#include <memory>
#include "ops/op_def.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "ir/tensor.h"
#include "include/backend/device_address.h"
#include "include/backend/kernel_info.h"
#include "include/backend/py_execute_utils.h"
#include "runtime/device/hash_table.h"
#include "include/common/utils/ms_device_shape_transfer.h"
#include "runtime/pynative/op_runner.h"
#include "runtime/pynative/op_executor.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pybind_api/ir/tensor_py.h"
#include "include/backend/mem_reuse/mem_tracker.h"
#ifdef ENABLE_DEBUGGER
#include "include/backend/debug/debugger/debugger.h"
#include "include/backend/debug/data_dump/dump_json_parser.h"
#include "utils/device_type.h"
#endif
#include "runtime/pipeline/pipeline.h"
#include "runtime/device/res_manager/utils/utils.h"
#include "runtime/device/res_manager/hal_res_manager.h"

namespace mindspore {
using tensor::TensorPtr;
namespace runtime {
namespace {
constexpr auto kParamterDiskUserDataName = "parameter_device";

device::DeviceAddressPtr CreateDeviceAddressForScalarAndString(const ValueNodePtr &value_node) {
  MS_EXCEPTION_IF_NULL(value_node);
  const auto &ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(value_node->func_graph());
  auto node_target = AnfAlgo::FetchDeviceTarget(value_node, kernel_graph.get());
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::ResKey res_key{device::GetDeviceTypeByName(node_target), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);

  device::DeviceAddressPtr address = nullptr;
  const auto &node_value = value_node->value();
  MS_EXCEPTION_IF_NULL(node_value);
  if (node_value->isa<StringImm>()) {
    auto value = GetValue<std::string>(node_value);
    // Allocate one more byte to '/0'
    size_t tensor_size = value.size() + 1;
    if (node_target == kAscendDevice) {
      // size of ge::StringHead which defined in Ascend/latest.aarch64-linux/include/types.h
      constexpr size_t GE_STRING_HEAD_SIZE = 16;
      // NOTE: on Ascend, string type need a head of type ge::StringHead
      tensor_size += GE_STRING_HEAD_SIZE;
    }
    const auto &kernel_tensor =
      AnfAlgo::CreateOutputKernelTensorWithDeviceInfo({value_node, 0}, nullptr, tensor_size, kOpFormat_DEFAULT,
                                                      kObjectTypeString, ShapeVector(), node_target, device_id);
    kernel_tensor->set_stream_id(AnfAlgo::GetStreamId(value_node));
    address = res_manager->CreateDeviceAddress(kernel_tensor);
  } else if (node_value->isa<Scalar>()) {
    auto scalar_value = node_value->cast<ScalarPtr>();
    MS_EXCEPTION_IF_NULL(scalar_value);
    TypePtr data_type = scalar_value->type();
    MS_EXCEPTION_IF_NULL(data_type);
    TypeId type_id = data_type->type_id();
    const auto &kernel_tensor = AnfAlgo::CreateOutputKernelTensorWithDeviceInfo(
      {value_node, 0}, nullptr, GetTypeByte(TypeIdToType(type_id)), kOpFormat_DEFAULT, type_id, ShapeVector(),
      node_target, device_id);
    kernel_tensor->set_stream_id(AnfAlgo::GetStreamId(value_node));
    address = res_manager->CreateDeviceAddress(kernel_tensor);
  } else if (node_value->isa<None>()) {
    const auto &kernel_tensor = AnfAlgo::CreateOutputKernelTensorWithDeviceInfo(
      {value_node, 0}, nullptr, 0, kOpFormat_DEFAULT, kTypeNone->type_id(), ShapeVector(), node_target, device_id);
    kernel_tensor->set_stream_id(AnfAlgo::GetStreamId(value_node));
    address = res_manager->CreateDeviceAddress(kernel_tensor);
  }

  return address;
}

void SetHeteInfoForParamDeviceAddress(const ParameterPtr &parameter, const KernelTensorPtr &kernel_tensor) {
  const auto value = parameter->default_param();
  if (value == nullptr) {
    return;
  }
  const auto meta_tensor = value->cast_ptr<tensor::MetaTensor>();
  if (meta_tensor == nullptr) {
    return;
  }
  const auto &user_data = meta_tensor->user_data<tensor::TensorPybind::TensorPyUserData>(kParamterDiskUserDataName);
  if (user_data == nullptr) {
    return;
  }
  if (!py::isinstance<py::str>(user_data->obj)) {
    return;
  }
  std::string device_str = py::cast<std::string>(user_data->obj);
  if (device_str.empty()) {
    return;
  }
  if (device_str == kToCpu) {
    kernel_tensor->set_heterogeneous_info(std::make_shared<kernel::HeterogeneousInfo>());
    kernel_tensor->heterogeneous_info()->need_alloc_hete_res_ = kernel::NeedAllocateHeteRes::NeedHostMem;
  } else if (device_str == kToDisk) {
    kernel_tensor->set_heterogeneous_info(std::make_shared<kernel::HeterogeneousInfo>());
    kernel_tensor->heterogeneous_info()->need_alloc_hete_res_ = kernel::NeedAllocateHeteRes::NeedDiskFile;
  }
}
}  // namespace

bool DeviceAddressUtils::NodeDeviceAddressExist(const device::DeviceType &node_device_type, const AnfNodePtr &node,
                                                size_t index) {
  MS_EXCEPTION_IF_NULL(node);
  if (AnfAlgo::OutputAddrExist(node, index)) {
    const auto address = AnfAlgo::GetMutableOutputAddr(node, index, false);
    MS_EXCEPTION_IF_NULL(address);
    CreateKernelTensor(address, session::AnfRuntimeAlgorithm::GetNodeAbstractByIndex(node, index));
    return address->GetDeviceType() == node_device_type;
  }
  return false;
}

void DeviceAddressUtils::CreateDeviceAddressByMapTensorNode(const AnfNodePtr &node, size_t index) {
  MS_EXCEPTION_IF_NULL(node);
  const auto &abstract_base = AnfAlgo::GetNodeAbstractByIndex(node, index);
  MS_EXCEPTION_IF_NULL(abstract_base);
  if (!abstract_base->isa<abstract::AbstractMapTensor>()) {
    MS_LOG_WITH_NODE(EXCEPTION, node) << "Parameter:" << node->DebugString() << " is not a map tensor type.";
  }

  const auto &abstract = abstract_base->cast<abstract::AbstractMapTensorPtr>();
  MS_EXCEPTION_IF_NULL(abstract);

  // Parse attrs for user data by abstract.
  const auto &value_shape = abstract->value_shape();
  MS_EXCEPTION_IF_NULL(value_shape);
  const auto &shape_vector = value_shape->shape();
  const auto &map_tensor_type = abstract->map_tensor_type();
  MS_EXCEPTION_IF_NULL(map_tensor_type);
  MS_EXCEPTION_IF_NULL(map_tensor_type->key_dtype());
  MS_EXCEPTION_IF_NULL(map_tensor_type->value_dtype());

  auto user_data = std::make_shared<UserData>();
  user_data->set(kUserDataType, std::make_shared<UserDataType>(UserDataType::kUserTypeHashTable));
  user_data->set(kHashTableKeyType, std::make_shared<TypeId>(map_tensor_type->key_dtype()->type_id()));
  user_data->set(kHashTableValueType, std::make_shared<TypeId>(map_tensor_type->value_dtype()->type_id()));
  user_data->set(kHashTableShapeVector, std::make_shared<ShapeVector>(shape_vector));
  user_data->set(kHashTableDefaultValue, abstract->default_value());
  user_data->set(kHashTablePermitFilter, abstract->permit_filter_value());
  user_data->set(kHashTableEvictFilter, abstract->evict_filter_value());

  const auto &ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(node->func_graph());
  auto node_target = AnfAlgo::FetchDeviceTarget(node, kernel_graph.get());
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::ResKey res_key{device::GetDeviceTypeByName(node_target), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);

  // Create device for map tensor node and the ptr size is 1 byte.
  const auto &kernel_tensor = AnfAlgo::CreateOutputKernelTensorWithDeviceInfo(
    {node, index}, nullptr, 1, kOpFormat_DEFAULT, TypeId::kObjectTypeMapTensorType, ShapeVector(), node_target,
    device_id, user_data);
  kernel_tensor->set_stream_id(AnfAlgo::GetStreamId(node));
  auto device_address = res_manager->CreateDeviceAddress(kernel_tensor);
  MS_LOG(DEBUG) << "Create device tensor:" << device_address << " type:" << device_address->type_id();
  AnfAlgo::SetOutputAddr(device_address, index, node.get());
}

void DeviceAddressUtils::CreateParameterDeviceAddress(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::vector<AnfNodePtr> graph_inputs = graph->inputs();
  const std::vector<bool> &graph_valid_input = graph->valid_inputs();
  (void)graph_inputs.insert(graph_inputs.end(), graph->child_graph_result().begin(), graph->child_graph_result().end());

  // Anf nodes which need create device address.
  std::vector<AnfNodePtr> nodes_list;
  for (size_t i = 0; i < graph_inputs.size(); ++i) {
    AnfNodePtr item = graph_inputs[i];
    MS_EXCEPTION_IF_NULL(item);
    if (i < graph_valid_input.size() && !graph_valid_input[i]) {
      continue;
    }

    auto node_target = device::GetDeviceTypeByName(AnfAlgo::FetchDeviceTarget(item, graph.get()));

    if (common::AnfAlgo::CheckPrimitiveType(item, prim::kPrimMakeTuple)) {
      std::vector<AnfNodePtr> outs = common::AnfAlgo::GetAllOutput(item);
      for (const auto &out : outs) {
        MS_EXCEPTION_IF_NULL(out);
        if (!out->isa<Parameter>() || NodeDeviceAddressExist(node_target, out, 0)) {
          continue;
        }
        nodes_list.push_back(out);
      }
    }
    if (!item->isa<Parameter>() || NodeDeviceAddressExist(node_target, item, 0)) {
      continue;
    }
    nodes_list.push_back(item);
  }

  // Create device address for anf node in nodes_list
  const auto &ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  const auto enable_offload = ms_context->get_param<bool>(MS_CTX_ENABLE_MEM_OFFLOAD);
  for (const auto &item : nodes_list) {
    MS_EXCEPTION_IF_NULL(item);
    auto node_target = AnfAlgo::FetchDeviceTarget(item, graph.get());
    auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    device::ResKey res_key{device::GetDeviceTypeByName(node_target), device_id};
    auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
    MS_EXCEPTION_IF_NULL(res_manager);

    auto output_size = AnfAlgo::GetOutputTensorNum(item);
    for (size_t index = 0; index < output_size; index++) {
      const auto &abstract = AnfAlgo::GetNodeAbstractByIndex(item, index);
      if (abstract != nullptr && abstract->isa<abstract::AbstractMapTensor>()) {
        CreateDeviceAddressByMapTensorNode(item, index);
        continue;
      }

      TypeId output_type_id = AnfAlgo::GetOutputDeviceDataType(item, index);
      if (output_type_id == kTypeUnknown) {
        output_type_id = common::AnfAlgo::GetOutputInferDataType(item, index);
      }

      size_t tensor_size = AnfAlgo::GetOutputTensorMemSize(item, index);
      const auto &kernel_tensor = AnfAlgo::CreateOutputKernelTensorWithDeviceInfo(
        {item, index}, nullptr, tensor_size, AnfAlgo::GetOutputFormat(item, index), output_type_id,
        AnfAlgo::GetRuntimePaddingShape(item, index), node_target, device_id);
      MS_EXCEPTION_IF_NULL(kernel_tensor);
      kernel_tensor->set_stream_id(AnfAlgo::GetStreamId(item));
      auto device_address = res_manager->CreateDeviceAddress(kernel_tensor);

      MS_EXCEPTION_IF_NULL(device_address);
      MS_LOG(DEBUG) << "Create device address:" << device_address << " for item:" << item->DebugString();
      // Set the flag of no user parameter.
      if (item->isa<Parameter>()) {
        auto input_param = item->cast<ParameterPtr>();
        MS_EXCEPTION_IF_NULL(input_param);
        // Unused address will not alloc memory, which is easy to cause problems for weight node, so skip weight node.
        if (!common::AnfAlgo::IsParameterWeight(input_param) &&
            !input_param->IsUsedByRealKernelInGraph(graph->graph_id())) {
          MS_LOG(INFO) << "Node:" << item->fullname_with_scope() << " debug name:" << item->DebugString()
                       << " is not used in the graph " << graph->graph_id();
          device_address->UpdateFlag(device::kDeviceAddressFlagNotUsed);
        }
        if (enable_offload) {
          SetHeteInfoForParamDeviceAddress(input_param, kernel_tensor);
        }
      }
      device_address->SetNodeIndex(item, index);
      device_address->set_from_persistent_mem(item->isa<Parameter>());
      MS_LOG(DEBUG) << "Create addr for node:" << common::AnfAlgo::GetNodeDebugString(item)
                    << " addr:" << device_address << " type:" << device_address->type_id();
      AnfAlgo::SetOutputAddr(device_address, index, item.get());
    }
  }
}

void DeviceAddressUtils::UpdateDeviceAddressHostInfoByNode(const device::DeviceAddressPtr &addr, const AnfNodePtr &node,
                                                           size_t output_idx) {
  MS_EXCEPTION_IF_NULL(addr);
  CreateKernelTensor(addr, session::AnfRuntimeAlgorithm::GetNodeAbstractByIndex(node, output_idx));
}

device::DeviceAddressPtrList DeviceAddressUtils::CreateDeviceAddressForTensorValue(const ValuePtr &node_value,
                                                                                   size_t output_idx,
                                                                                   const ValueNodePtr &value_node) {
  MS_EXCEPTION_IF_NULL(node_value);
  MS_EXCEPTION_IF_NULL(value_node);
  const auto &ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);

  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(value_node->func_graph());
  auto node_target = AnfAlgo::FetchDeviceTarget(value_node, kernel_graph.get());

  device::DeviceAddressPtrList address_list;
  if (node_value->isa<tensor::BaseTensor>()) {
    auto tensor = node_value->cast<tensor::BaseTensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    auto output_address = std::static_pointer_cast<device::DeviceAddress>(tensor->device_address());
    if (output_address != nullptr) {
      if (output_address->GetDeviceType() == device::GetDeviceTypeByName(node_target)) {
        // We need to set tensor->device_address to ValueNode even if the tensor is a forward_output tensor
        // in PyNative Bprop graph. ValueNode device_address is necessary for GraphSchedule::Transform.
        UpdateDeviceAddressHostInfoByNode(output_address, value_node, output_idx);
        AnfAlgo::SetOutputAddr(std::static_pointer_cast<device::DeviceAddress>(tensor->device_address()), output_idx++,
                               value_node.get());
        (void)address_list.emplace_back(output_address);
        return address_list;
      }
      tensor->data_sync();
    }
  }

  size_t tensor_size = AnfAlgo::GetOutputTensorMemSize(value_node, output_idx);
  TypeId output_type_id = AnfAlgo::GetOutputDeviceDataType(value_node, output_idx);
  if (output_type_id == kTypeUnknown) {
    output_type_id = common::AnfAlgo::GetOutputInferDataType(value_node, output_idx);
    if (output_type_id == kTypeUnknown && value_node->value() != nullptr && value_node->value()->isa<ValueTuple>() &&
        value_node->value()->cast<ValueTuplePtr>()->size() == 0) {
      MS_LOG(DEBUG) << "Set int64 type for empty value tuple node:" << value_node->DebugString();
      output_type_id = TypeId::kNumberTypeInt64;
    }
  }
  std::string output_format = AnfAlgo::GetOutputFormat(value_node, output_idx);

  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::ResKey res_key{device::GetDeviceTypeByName(node_target), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);

  const auto &kernel_tensor = AnfAlgo::CreateOutputKernelTensorWithDeviceInfo(
    {value_node, output_idx}, nullptr, tensor_size, output_format, output_type_id, {}, node_target, device_id);
  kernel_tensor->set_host_shape(kernel_tensor->GetShapeVector());
  kernel_tensor->set_stream_id(AnfAlgo::GetStreamId(value_node));
  device::DeviceAddressPtr address = res_manager->CreateDeviceAddress(kernel_tensor);
  MS_LOG(DEBUG) << "Create addr for node:" << common::AnfAlgo::GetNodeDebugString(value_node) << " addr:" << address
                << " size:" << tensor_size << " format:" << output_format << " type:" << output_type_id
                << " shape:" << kernel_tensor->GetShapeVector();
  MS_EXCEPTION_IF_NULL(address);
  address->set_from_persistent_mem(true);
  AnfAlgo::SetOutputAddr(address, output_idx++, value_node.get());
  (void)address_list.emplace_back(address);
  return address_list;
}

mindspore::HashSet<mindspore::AnfNodePtr> FetchValueNodesNeedDevicePtr(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  mindspore::HashSet<mindspore::AnfNodePtr> nodes;
  auto topo_nodes = TopoSort(graph->get_return());
  for (auto const &n : topo_nodes) {
    if (!n->isa<CNode>()) {
      continue;
    }
    auto node = n->cast<CNodePtr>();
    auto op_name = common::AnfAlgo::GetCNodeName(node);
    auto input_num = common::AnfAlgo::GetInputTensorNum(node);
    mindspore::ops::OpDefPtr op_def = mindspore::ops::GetOpDef(op_name);
    if (op_def == nullptr) {
      MS_LOG(DEBUG) << op_name << " is not found in OpDef.";
      for (size_t i = 0; i < input_num; i++) {
        auto input = common::AnfAlgo::GetInputNode(node, i);
        (void)nodes.insert(input);
      }
      continue;
    }
    auto args = op_def->args_;
    if (input_num != args.size()) {
      int input_with_init_args = std::count_if(args.begin(), args.end(), [](auto arg) { return arg.as_init_arg_; });
      size_t total = input_num - IntToSize(input_with_init_args);
      for (size_t i = 0; i < total; i++) {
        (void)nodes.insert(common::AnfAlgo::GetInputNode(node, i));
      }
      MS_LOG(DEBUG) << "Node " << op_name << ", has " << input_num << " inputs, but has " << args.size()
                    << " inputs in op_def, it means allsame input, input with init args number: "
                    << input_with_init_args;
      continue;
    }
    for (size_t i = 0; i < input_num; i++) {
      if (args[i].as_init_arg_ == 0) {
        auto input = common::AnfAlgo::GetInputNode(node, i);
        (void)nodes.insert(input);
      }
    }
  }
  return nodes;
}

device::DeviceAddressPtr CreateDeviceAddressForTypeValue(const ValueNodePtr &value_node) {
  MS_EXCEPTION_IF_NULL(value_node);
  const auto &ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(value_node->func_graph());
  auto node_target = AnfAlgo::FetchDeviceTarget(value_node, kernel_graph.get());
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::ResKey res_key{device::GetDeviceTypeByName(node_target), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);

  const auto &kernel_tensor = AnfAlgo::CreateOutputKernelTensorWithDeviceInfo(
    {value_node, 0}, nullptr, 0, kOpFormat_DEFAULT, kMetaTypeTypeType, {}, node_target, device_id);
  kernel_tensor->set_stream_id(AnfAlgo::GetStreamId(value_node));
  device::DeviceAddressPtr address = res_manager->CreateDeviceAddress(kernel_tensor);
  MS_LOG(DEBUG) << "Create addr for node:" << value_node->DebugString() << " addr:" << address;
  MS_EXCEPTION_IF_NULL(address);
  address->set_from_persistent_mem(true);
  AnfAlgo::SetOutputAddr(address, 0, value_node.get());
  return address;
}

void DeviceAddressUtils::CreateValueNodeDeviceAddress(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
#ifdef ENABLE_DEBUGGER
  auto &dump_json_parser = DumpJsonParser::GetInstance();
  bool enable_debug = dump_json_parser.InputNeedDump();
#endif
  // store node without init args, means need device addr
  auto value_nodes_without_init_args = FetchValueNodesNeedDevicePtr(graph);
  for (const ValueNodePtr &value_node : graph->graph_value_nodes()) {
    MS_EXCEPTION_IF_NULL(value_node);
    auto node_target = device::GetDeviceTypeByName(AnfAlgo::FetchDeviceTarget(value_node, graph.get()));
    if (NodeDeviceAddressExist(node_target, value_node, 0)) {
      continue;
    }

    const auto &abstract = value_node->abstract();
    if (abstract != nullptr && abstract->isa<abstract::AbstractMapTensor>()) {
      CreateDeviceAddressByMapTensorNode(value_node, 0);
      continue;
    }
    const auto &node_value = value_node->value();
    MS_EXCEPTION_IF_NULL(node_value);
    if (node_value->isa<tensor::BaseTensor>() || node_value->isa<ValueSequence>()) {
      auto address_list = CreateDeviceAddressForTensorValue(node_value, 0, value_node);
      // Deal with tensor and tuple
      if (value_nodes_without_init_args.find(value_node) == value_nodes_without_init_args.end()) {
        for (const auto &address : address_list) {
#ifdef ENABLE_DEBUGGER
          if (enable_debug) {
            continue;
          }
#endif
          MS_EXCEPTION_IF_NULL(address);
          address->UpdateFlag(device::kDeviceAddressFlagIgnoreDevicePtr);
          MS_LOG(DEBUG) << "Find node " << value_node->DebugString() << " has init args";
        }
      }
      continue;
    } else if (node_value->isa<Type>()) {
      CreateDeviceAddressForTypeValue(value_node);
      continue;
    }

    device::DeviceAddressPtr address = CreateDeviceAddressForScalarAndString(value_node);
    // Deal with string and scalar; Address will be nullptr if the input is a type.
    if (address && (value_nodes_without_init_args.find(value_node) == value_nodes_without_init_args.end())) {
      address->UpdateFlag(device::kDeviceAddressFlagIgnoreDevicePtr);
      MS_LOG(DEBUG) << "Find node " << value_node->DebugString() << " has init args";
#ifdef ENABLE_DEBUGGER
      if (enable_debug) {
        address->ClearFlag(device::kDeviceAddressFlagIgnoreDevicePtr);
      }
#endif
    }
    if (address != nullptr) {
      MS_LOG(DEBUG) << "Create addr for node:" << common::AnfAlgo::GetNodeDebugString(value_node)
                    << " addr:" << address;
      address->set_from_persistent_mem(true);
      AnfAlgo::SetOutputAddr(address, 0, value_node.get());
    } else {
      MS_LOG(INFO) << "No device address for value node:" << value_node->fullname_with_scope()
                   << ", debug name:" << common::AnfAlgo::GetNodeDebugString(value_node);
    }
  }
}

// void DeviceAddressUtils::UpdateDeviceAddressForInplaceNode(const KernelGraphPtr &graph) {
//   MS_EXCEPTION_IF_NULL(graph);

//   if (graph->memory_managed_by_ge()) {
//     return;
//   }

//   // Collect the inplace groups.
//   std::map<uint32_t, std::vector<CNodePtr>> inplace_groups;
//   const std::vector<CNodePtr> &kernels = graph->execution_order();
//   for (const auto &kernel : kernels) {
//     if (!common::AnfAlgo::IsInplaceNode(kernel, "inplace_algo")) {
//       continue;
//     }
//     auto primitive = common::AnfAlgo::GetCNodePrimitive(kernel);
//     MS_EXCEPTION_IF_NULL(primitive);
//     auto inplace_group_attr = primitive->GetAttr("inplace_group");
//     MS_EXCEPTION_IF_NULL(inplace_group_attr);
//     auto group_id = GetValue<uint32_t>(inplace_group_attr);
//     (void)inplace_groups[group_id].emplace_back(kernel);
//   }

//   constexpr size_t kMinInplaceGroupSize = 2;
//   for (const auto &inplace_group : inplace_groups) {
//     auto &group_nodes = inplace_group.second;
//     if (group_nodes.size() < kMinInplaceGroupSize) {
//       continue;
//     }
//     // Get the device address of the first node in the inplace group.
//     auto node_primitive = common::AnfAlgo::GetCNodePrimitive(group_nodes[0]);
//     MS_EXCEPTION_IF_NULL(node_primitive);
//     auto output_index = GetValue<uint32_t>(node_primitive->GetAttr("inplace_output_index"));
//     auto device_address = AnfAlgo::GetMutableOutputAddr(group_nodes[0], output_index, false);
//     MS_EXCEPTION_IF_NULL(device_address);

//     // Update the device address of other nodes using device address of the first node in the inplace group.
//     for (size_t i = 1; i < group_nodes.size(); ++i) {
//       auto &group_node = group_nodes[i];
//       auto prim = common::AnfAlgo::GetCNodePrimitive(group_node);
//       MS_EXCEPTION_IF_NULL(prim);
//       auto index = GetValue<uint32_t>(prim->GetAttr("inplace_output_index"));
//       auto group_node_device_address = AnfAlgo::GetMutableOutputAddr(group_node, index, false);
//       MS_EXCEPTION_IF_NULL(group_node_device_address);
//       // Update the reference count of device address.
//       device_address->IncreaseOriginalRefCount();
//       MS_LOG(DEBUG) << "After increase ref count for device address:" << device_address
//                     << " ref count:" << device_address->original_ref_count();
//       device_address->ResetRefCount();
//       group_node_device_address->set_pointer_ref_count(device_address->pointer_ref_count());
//     }
//   }
// }

// void DeviceAddressUtils::UpdateDeviceAddress(const session::AnfWithOutIndex &cur_pair,
//                                              const session::AnfWithOutIndex &origin_pair) {
//   MS_EXCEPTION_IF_NULL(cur_pair.first);
//   MS_EXCEPTION_IF_NULL(origin_pair.first);
//   MS_LOG(INFO) << "Ref node pair: origin kernel is " << origin_pair.first->fullname_with_scope() << ", index is "
//                << origin_pair.second << "; cur kernel is " << cur_pair.first->fullname_with_scope() << ", index is "
//                << cur_pair.second;
//   // If the output of ref node is parameter, need add the monad attr(for example Transdata/Cast node to ref
//   // parameter).
//   if (!common::AnfAlgo::HasMonadInput(cur_pair.first) && origin_pair.first->isa<Parameter>()) {
//     MS_LOG(INFO) << cur_pair.first->fullname_with_scope() << "with index " << cur_pair.second
//                  << " ref node to parameter " << origin_pair.first->fullname_with_scope() << " and add the monad
//                  attr.";
//     common::AnfAlgo::SetNodeAttr(kAttrRefNodeMonadOutputIdx, MakeValue(cur_pair.second), cur_pair.first);
//   }

//   auto origin_node_output_addr = AnfAlgo::GetMutableOutputAddr(origin_pair.first, origin_pair.second, false);
//   MS_EXCEPTION_IF_NULL(origin_node_output_addr);
//   auto cur_node_output_addr = AnfAlgo::GetMutableOutputAddr(cur_pair.first, cur_pair.second, false);
//   MS_EXCEPTION_IF_NULL(cur_node_output_addr);
//   auto origin_stream_id = origin_node_output_addr->stream_id();
//   auto cur_stream_id = cur_node_output_addr->stream_id();
//   if (origin_stream_id != cur_stream_id) {
//     MS_LOG(DEBUG) << "Origin node output addr : " << origin_node_output_addr << " stream id : " << origin_stream_id
//                   << " is not equal to cur node output addr stream id : " << cur_stream_id << ".";
//   }

//   // Update the device address flag.
//   origin_node_output_addr->UpdateFlag(device::kDeviceAddressFlagRefNode);

//   if (origin_node_output_addr->pointer_ref_count() != cur_node_output_addr->pointer_ref_count()) {
//     // Check the device target whether consistent.
//     if (origin_node_output_addr->GetDeviceType() != cur_node_output_addr->GetDeviceType()) {
//       MS_LOG(INFO) << "Device target is not consistent: ref origin device address " << origin_node_output_addr
//                    << "kernel is " << origin_pair.first->fullname_with_scope() << ", index is "
//                    << std::to_string(origin_pair.second) << ", device target is "
//                    << device::GetDeviceNameByType(origin_node_output_addr->GetDeviceType()) << "; cur device address
//                    "
//                    << cur_node_output_addr << "kernel is " << cur_pair.first->fullname_with_scope() << ", index is "
//                    << std::to_string(cur_pair.second) << ", device target is "
//                    << device::GetDeviceNameByType(cur_node_output_addr->GetDeviceType());
//       return;
//     }
//     MS_LOG(INFO) << "Update device address: ref origin device address:" << origin_node_output_addr << "kernel is "
//                  << origin_pair.first->fullname_with_scope() << ", index is " << origin_pair.second
//                  << "; cur device address " << cur_node_output_addr << " kernel is "
//                  << cur_pair.first->fullname_with_scope() << ", index is " << cur_pair.second;
//     // Update the reference count of device address.
//     cur_node_output_addr->DecreaseOriginalRefCount();
//     cur_node_output_addr->ResetRefCount();
//     origin_node_output_addr->IncreaseOriginalRefCount();
//     MS_LOG(DEBUG) << "After increase ref count for device address:" << origin_node_output_addr
//                   << " ref count:" << origin_node_output_addr->original_ref_count();
//     origin_node_output_addr->ResetRefCount();
//     cur_node_output_addr->set_pointer_ref_count(origin_node_output_addr->pointer_ref_count());
//     cur_node_output_addr->UpdateFlag(device::kDeviceAddressFlagRefNode);
//   } else {
//     MS_LOG(DEBUG) << "No need update device address: ref origin kernel is " <<
//     origin_pair.first->fullname_with_scope()
//                   << ", index is " << origin_pair.second << "; cur kernel is " <<
//                   cur_pair.first->fullname_with_scope()
//                   << ", index is " << cur_pair.second;
//   }
// }

// void DeviceAddressUtils::UpdateDeviceAddressForRefNode(const KernelGraphPtr &graph) {
//   MS_EXCEPTION_IF_NULL(graph);

//   if (graph->memory_managed_by_ge()) {
//     return;
//   }

//   AnfAlgo::UpdateGraphValidRefPair(graph);
//   for (const auto &pair : graph->GetRefMap()) {
//     MS_LOG(DEBUG) << "Ref node pair for node:" << pair.first.first->DebugString() << " index:" << pair.first.second
//                   << " and node:" << pair.second.first->DebugString() << " index:" << pair.second.second;
//   }
//   for (const auto &ref_pair : graph->GetRefMap()) {
//     const auto &out_pair = ref_pair.first;
//     const auto &origin_pair = ref_pair.second;
//     const auto &recursive_origin_pair = graph->GetRefNodeRecursive(out_pair);
//     UpdateDeviceAddress(out_pair, recursive_origin_pair);
//     // Update ref map in kernel info which will be used in kernel actor on swap scenario.
//     for (size_t input_index = 0; input_index < common::AnfAlgo::GetInputTensorNum(out_pair.first); ++input_index) {
//       const auto &prev_node_output = common::AnfAlgo::GetPrevNodeOutput(out_pair.first, input_index, false);
//       if (prev_node_output == origin_pair) {
//         auto kernel_info = dynamic_cast<device::KernelInfo *>(out_pair.first->kernel_info());
//         MS_EXCEPTION_IF_NULL(kernel_info);
//         kernel_info->AddRefMap(out_pair.second, input_index);
//         break;
//       }
//     }
//   }
// }

device::DeviceAddressPtr DeviceAddressUtils::CloneEmptyDeviceAddress(
  const device::DeviceAddressPtr &old_device_address) {
  MS_EXCEPTION_IF_NULL(old_device_address);
  const auto &kernel_tensor = old_device_address->kernel_tensor();
  MS_EXCEPTION_IF_NULL(kernel_tensor);
  auto new_kernel_tensor = kernel_tensor->CloneKernelTensor();
  MS_EXCEPTION_IF_NULL(new_kernel_tensor);

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);

  new_kernel_tensor->set_device_name(device_name);
  new_kernel_tensor->set_device_id(device_id);
  new_kernel_tensor->set_device_ptr(nullptr);

  device::ResKey res_key{device::GetDeviceTypeByName(device_name), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);
  auto new_device_address = res_manager->CreateDeviceAddress(new_kernel_tensor);
  MS_EXCEPTION_IF_NULL(new_device_address);
  MS_LOG(DEBUG) << "Create device tensor:" << new_device_address << " type:" << new_device_address->type_id();

  new_device_address->set_original_ref_count(old_device_address->original_ref_count());
  new_device_address->ResetRefCount();
  auto node = old_device_address->GetNodeIndex();
  new_device_address->SetNodeIndex(node.first, node.second);
  new_device_address->set_padding_type(old_device_address->padding_type());
  return new_device_address;
}

void DeviceAddressUtils::CreateKernelTensor(const device::DeviceAddressPtr &device_address,
                                            const tensor::BaseTensor *tensor) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(tensor);
  if (device_address->kernel_tensor() != nullptr) {
    return;
  }
  {
    GilReleaseWithCheck no_gil;
    // DeviceAddress is used by backebd queue.
    runtime::Pipeline::Get().backend_stage()->Wait();
  }
  const auto &address_common = device_address->address_common();
  MS_EXCEPTION_IF_NULL(address_common);
  auto real_kernel_tensor = std::make_shared<kernel::KernelTensor>(
    address_common, std::make_shared<abstract::TensorShape>(tensor->shape()),
    std::make_shared<TensorType>(TypeIdToType(tensor->data_type())), nullptr, tensor->shape());
  device_address->set_kernel_tensor(real_kernel_tensor);
  device_address->DeviceSynchronizerInit();
}

void DeviceAddressUtils::CreateKernelTensor(const ValuePtr &input_value) {
  MS_EXCEPTION_IF_NULL(input_value);
  if (input_value->isa<tensor::BaseTensor>()) {
    auto tensor = input_value->cast<tensor::BaseTensorPtr>();
    if (tensor->device_address() != nullptr) {
      auto device_address = std::static_pointer_cast<device::DeviceAddress>(tensor->device_address());
      MS_EXCEPTION_IF_NULL(device_address);
      CreateKernelTensor(device_address, tensor.get());
    }
  }
}

void DeviceAddressUtils::CreateKernelTensor(const tensor::TensorPtr &input_tensor) {
  MS_EXCEPTION_IF_NULL(input_tensor);
  if (input_tensor->device_address() != nullptr) {
    auto device_address = std::static_pointer_cast<device::DeviceAddress>(input_tensor->device_address());
    MS_EXCEPTION_IF_NULL(device_address);
    CreateKernelTensor(device_address, input_tensor.get());
  }
}

void DeviceAddressUtils::CreateKernelTensor(const device::DeviceAddressPtr &device_address,
                                            const AbstractBasePtr &abs) {
  MS_EXCEPTION_IF_NULL(device_address);
  if (device_address->kernel_tensor() != nullptr) {
    return;
  }
  {
    GilReleaseWithCheck no_gil;
    // DeviceAddress is used by backebd queue.
    runtime::Pipeline::Get().backend_stage()->Wait();
  }
  const auto address_common = device_address->address_common();
  MS_EXCEPTION_IF_NULL(address_common);
  MS_EXCEPTION_IF_NULL(abs);
  const auto &shape = abs->GetShape();
  const auto &type = abs->GetType();
  auto real_kernel_tensor =
    std::make_shared<kernel::KernelTensor>(address_common, shape, type, nullptr, shape->GetShapeVector());
  device_address->set_kernel_tensor(real_kernel_tensor);
  device_address->DeviceSynchronizerInit();
}

void DeviceAddressUtils::ConvertContiguousTensorSync(const tensor::BaseTensorPtr &tensor) {
  if (tensor == nullptr || tensor->storage_info() == nullptr) {
    return;
  }

  MS_LOG(DEBUG) << "Tensor storage_info is not nullptr, need to contiguous, id:" << tensor->id();
  const auto &new_device_address = ConvertContiguousDeviceAddress(
    nullptr, std::static_pointer_cast<device::DeviceAddress>(tensor->device_address()), true);
  MS_EXCEPTION_IF_NULL(new_device_address);
  tensor->set_device_address(new_device_address);
}

device::DeviceAddressPtr DeviceAddressUtils::ConvertContiguousDeviceAddress(
  const DeviceContext *input_device_context, const device::DeviceAddressPtr &old_device_address, bool is_sync) {
  MS_EXCEPTION_IF_NULL(old_device_address);

  const DeviceContext *device_context = input_device_context == nullptr
                                          ? runtime::OpRunner::GetDeviceContext(old_device_address->device_name())
                                          : input_device_context;
  MS_EXCEPTION_IF_NULL(device_context);
  auto stream_id = device_context->device_res_manager_->GetCurrentStreamId();

  GilReleaseWithCheck release_gil;
  const auto &old_storage_info = old_device_address->GetTensorStorageInfo();
  if (old_storage_info == nullptr) {
    return old_device_address;
  }

  auto address_size = GetTypeByte(TypeIdToType(old_device_address->type_id())) * SizeOf(old_storage_info->shape);
  auto kernel_tensor = std::make_shared<kernel::KernelTensor>(
    nullptr, address_size, Format::DEFAULT_FORMAT, old_device_address->type_id(), old_storage_info->shape,
    device_context->device_context_key().device_name_, device_context->device_context_key().device_id_);
  kernel_tensor->SetType(std::make_shared<TensorType>(TypeIdToType(old_device_address->type_id())));
  kernel_tensor->SetShape(std::make_shared<abstract::TensorShape>(old_storage_info->shape));
  kernel_tensor->set_stream_id(stream_id);

  auto new_device_address = device_context->device_res_manager_->CreateDeviceAddress(kernel_tensor);
  new_device_address->set_device_shape(old_storage_info->shape);
  new_device_address->set_original_ref_count(SIZE_MAX);
  new_device_address->ResetRefCount();

  if (is_sync) {
    // ExecuteKernelTask sync, need to wait until all tasks in queue are complete.
    runtime::Pipeline::Get().WaitForward();
    if (!device_context->GetKernelExecutor(false)->ExecuteKernelTask(
          runtime::KernelTaskType::kCONTIGUOUS_TASK, {old_device_address}, {new_device_address}, stream_id)) {
      MS_LOG(EXCEPTION) << "ExecuteKernelTask failed, task_type:" << runtime::KernelTaskType::kCONTIGUOUS_TASK;
    }
    runtime::Pipeline::Get().WaitForward();
  } else {
    auto async_task = [device_context, old_device_address, new_device_address, stream_id]() {
      if (!device_context->GetKernelExecutor(false)->ExecuteKernelTask(
            runtime::KernelTaskType::kCONTIGUOUS_TASK, {old_device_address}, {new_device_address}, stream_id)) {
        MS_LOG(EXCEPTION) << "ExecuteKernelTask failed, task_type:" << runtime::KernelTaskType::kCONTIGUOUS_TASK;
      }
    };

    runtime::OpExecutor::GetInstance().PushSimpleOpRunTask(
      std::make_shared<runtime::PassthroughDeviceTask>(async_task));
  }

  return new_device_address;
}

}  // namespace runtime
}  // namespace mindspore
