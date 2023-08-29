/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ir_fission/add_status_input_for_random_operator.h"
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include "proto/random_status.pb.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/anf_runtime_algorithm.h"

namespace mindspore::opt {
namespace {
struct RandomNode {
  std::string name;
  std::string code;
  size_t status0;
  size_t status1;
  std::map<std::string, int64_t> seed_attr;
};

// key: code. value: ordered in index
std::map<std::string, std::vector<RandomNode>> Deserialization(const std::string &proto_str) {
  std::map<std::string, std::vector<RandomNode>> snap_map;
  mindspore::RandomNodeList proto_random_node_list;
  auto ret = proto_random_node_list.ParseFromString(proto_str);
  if (!ret) {
    MS_LOG(WARNING) << "Parse proto str " << proto_str << " failed, random status will be ignored.";
    return snap_map;
  }
  for (auto &proto_random_node : proto_random_node_list.nodes()) {
    snap_map[proto_random_node.code()].emplace_back(
      RandomNode{proto_random_node.name(), proto_random_node.code(), proto_random_node.status0(),
                 proto_random_node.status1(), [](const auto &protobuf_map) -> std::map<std::string, int64_t> {
                   std::map<std::string, int64_t> ret;
                   for (const auto &[key, value] : protobuf_map) {
                     ret.emplace(key, value);
                   }
                   return ret;
                 }(proto_random_node.seed_attr())});
  }
  return snap_map;
}

bool CheckMatch(const std::map<std::string, std::vector<AnfNodePtr>> &random_node_in_cur_graph,
                const std::map<std::string, std::vector<RandomNode>> &snap_map) {
  if (random_node_in_cur_graph.size() > snap_map.size()) {
    MS_LOG(WARNING) << "filter_map size " << random_node_in_cur_graph.size() << " and snap_map size " << snap_map.size()
                    << " not match.";
    return false;
  }
  for (const auto &[key, filter_list] : random_node_in_cur_graph) {
    auto iter = snap_map.find(key);
    if (iter == snap_map.end()) {
      MS_LOG(WARNING) << "filter_map has key " << key << " but snap_map has not.";
      return false;
    }
    const auto &snap_list = iter->second;
    if (filter_list.size() != snap_list.size()) {
      MS_LOG(WARNING) << "Key " << key << " in filter_map size " << filter_list.size() << " and snap_map one size "
                      << snap_list.size() << " not match.";
      return false;
    }
    for (size_t i = 0; i < filter_list.size(); ++i) {
      MS_EXCEPTION_IF_NULL(filter_list[i]);
      auto cnode_name = common::AnfAlgo::GetCNodeName(filter_list[i]);
      if (snap_list[i].name.find(cnode_name) == std::string::npos) {
        MS_LOG(WARNING) << "Key " << key << " index " << i << " filter_map node name " << cnode_name
                        << " and snap_map node name " << snap_list[i].name << " not match.";
        return false;
      }
    }
  }
  return true;
}

std::map<std::string, std::vector<AnfNodePtr>> FilterRandomNodeFromToposortList(
  const std::vector<AnfNodePtr> &toposort_list) {
  std::map<std::string, std::vector<AnfNodePtr>> random_node_filter_map;
  for (const auto &node : toposort_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->isa<CNode>()) {
      continue;
    }
    auto cnode_name = common::AnfAlgo::GetCNodeName(node);
    if (kRandomNodeWhiteList.find(cnode_name) == kRandomNodeWhiteList.end()) {
      continue;
    }
    std::string key = {};
    auto debug_info = trace::GetSourceCodeDebugInfo(node->debug_info());
    if (debug_info != nullptr) {
      auto location = debug_info->location();
      if (location != nullptr) {
        key = location->file_name() + ":" + std::to_string(location->line());
      }
    }
    random_node_filter_map[key].push_back(node);
  }

  return random_node_filter_map;
}

std::tuple<uint64_t, uint64_t, std::map<std::string, int64_t>> GetSnapStatus(
  const std::map<std::string, std::vector<RandomNode>> &snap_map, const std::string &key, size_t index) {
  if (snap_map.empty()) {
    return {0, 0, {}};
  }
  auto iter = snap_map.find(key);
  if (iter == snap_map.end()) {
    return {0, 0, {}};
  }
  const auto &list = iter->second;
  if (list.size() <= index) {
    return {0, 0, {}};
  }
  return {list[index].status0, list[index].status1, list[index].seed_attr};
}

// ValueNodePtr CreateInput(const KernelGraphPtr &kg, uint64_t value) {
//   std::vector<int64_t> shape = {1};
//   TensorTypePtr tensor_type = std::make_shared<TensorType>(kUInt64);
//   MS_EXCEPTION_IF_NULL(tensor_type);
//   tensor::DeviceInfo device_info{kOpFormat_DEFAULT, tensor_type};
//   tensor::TensorPtr tensor = std::make_shared<tensor::Tensor>(TypeId::kNumberTypeUInt64, shape);
//   MS_EXCEPTION_IF_NULL(tensor);
//   tensor->set_device_info(device_info);
//   auto data_ptr = tensor->data_c();
//   MS_EXCEPTION_IF_NULL(data_ptr);
//   auto ptr = static_cast<uint64_t *>(data_ptr);
//   *ptr = value;
//   auto value_node = std::make_shared<ValueNode>(tensor);
//   MS_EXCEPTION_IF_NULL(value_node);
//   auto abstract = tensor->ToAbstract();
//   value_node->set_abstract(abstract);
//   auto indices_kernel_info = std::make_shared<device::KernelInfo>();
//   MS_EXCEPTION_IF_NULL(indices_kernel_info);
//   value_node->set_kernel_info(indices_kernel_info);
//   kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
//   builder.SetOutputsFormat({kOpFormat_DEFAULT});
//   builder.SetOutputsDeviceType({kNumberTypeUInt64});
//   builder.SetOutputsKernelObjectType({kernel::KernelObjectType::TENSOR});
//   AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), value_node.get());
//   kg->AddValueNodeToGraph(value_node);
//   return value_node;
// }

// CNodePtr BroadcasttoFission::AddAssignToNode(const FuncGraphPtr &func_graph, const CNodePtr &input_node,
//                                              const std::vector<int64_t> &broad_shape) const {
//   MS_EXCEPTION_IF_NULL(func_graph);
//   MS_EXCEPTION_IF_NULL(input_node);
//   auto input_type = common::AnfAlgo::GetOutputInferDataType(input_node, 0);
//   std::vector<AnfNodePtr> broadcastto_inputs = {
//     NewValueNode(std::make_shared<Primitive>(prim::kPrimBroadcastTo->name()))};
//   broadcastto_inputs.emplace_back(input_node);
//   CNodePtr broadcastto_node = NewCNode(broadcastto_inputs, func_graph);
//   broadcastto_node->set_scope(input_node->scope());
//   broadcastto_node->set_abstract(input_node->abstract());
//   common::AnfAlgo::SetNodeAttr(kAttrShape, MakeValue<std::vector<int64_t>>(broad_shape), broadcastto_node);
//   common::AnfAlgo::SetOutputInferTypeAndShape({input_type}, {broad_shape}, broadcastto_node.get());
//   return broadcastto_node;
// }

ParamInfoPtr GetParamDefaultValue(const AnfNodePtr &node) {
  if (node == nullptr) {
    return nullptr;
  }
  auto parameter = node->cast<ParameterPtr>();
  if (parameter == nullptr || !parameter->has_default()) {
    return nullptr;
  }
  return parameter->param_info();
}

ParameterPtr CreateNewParameter(const AnfNodePtr &anf, KernelGraphPtr graph) {
  MS_EXCEPTION_IF_NULL(anf);
  MS_EXCEPTION_IF_NULL(graph);
  if (!anf->isa<Parameter>()) {
    MS_LOG(EXCEPTION) << "Anf[" << anf->DebugString() << "] is not a parameter";
  }

  auto param_value = GetParamDefaultValue(anf);
  ParameterPtr new_parameter = nullptr;
  // if parameter's python parameter has been exist a backend parameter, reuse the exist parameter
  if (param_value != nullptr) {
    new_parameter = param_value->parameter();
    if (new_parameter == nullptr) {
      TraceGuard trace_guard(std::make_shared<TraceCopy>(anf->debug_info()));
      new_parameter = graph->NewParameter(anf->cast<ParameterPtr>());
      param_value->set_parameter(new_parameter);
    }
  } else {
    TraceGuard trace_guard(std::make_shared<TraceCopy>(anf->debug_info()));
    new_parameter = graph->NewParameter(anf->cast<ParameterPtr>());
  }

  new_parameter->IncreaseUsedGraphCount();

  return new_parameter;
}

ParameterPtr CreateInputParam(const FuncGraphPtr &fg, uint64_t value, const std::string &name) {
// 直接加parameter
  value = 888;
  MS_EXCEPTION_IF_NULL(fg);
  auto kg = fg->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kg);

  // create tensor
  std::vector<int64_t> shape = {1};
  tensor::TensorPtr tensor = std::make_shared<tensor::Tensor>(TypeId::kNumberTypeUInt64, shape);
  MS_EXCEPTION_IF_NULL(tensor);
  auto data_ptr = tensor->data_c();
  MS_EXCEPTION_IF_NULL(data_ptr);
  auto ptr = static_cast<uint64_t *>(data_ptr);
  *ptr = value;

  // create function graph parameter
  ParameterPtr param = fg->add_parameter();
  MS_EXCEPTION_IF_NULL(param);
  tensor->set_param_info(std::make_shared<mindspore::ParamInfo>());
  param->set_abstract(tensor->ToAbstract());
  param->set_default_param(tensor);
  auto indices_kernel_info = std::make_shared<device::KernelInfo>();
  MS_EXCEPTION_IF_NULL(indices_kernel_info);
  param->set_kernel_info(indices_kernel_info);
  kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
  builder.SetOutputsFormat({kOpFormat_DEFAULT});
  builder.SetOutputsDeviceType({kNumberTypeUInt64});
  builder.SetOutputsKernelObjectType({kernel::KernelObjectType::TENSOR});
  AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), param.get());

  // add new parameter to kernel graph
  auto kg_inputs = kg->MutableInputs();
  MS_EXCEPTION_IF_NULL(kg_inputs);
  auto new_param = CreateNewParameter(param, kg);
  kg_inputs->push_back(param);
  kg->FrontBackendMapAdd(param, new_param);
  return param;

// 加assign版本
  // value = 888888;
  // MS_EXCEPTION_IF_NULL(fg);
  // auto kg = fg->cast<KernelGraphPtr>();
  // MS_EXCEPTION_IF_NULL(kg);

  // // create tensor value node
  // std::vector<int64_t> shape = {1};
  // tensor::TensorPtr tensor = std::make_shared<tensor::Tensor>(TypeId::kNumberTypeUInt64, shape);
  // MS_EXCEPTION_IF_NULL(tensor);
  // auto data_ptr = tensor->data_c();
  // MS_EXCEPTION_IF_NULL(data_ptr);
  // auto ptr = static_cast<uint64_t *>(data_ptr);
  // *ptr = value;
  // AbstractBasePtr tensor_abstract = std::make_shared<abstract::AbstractTensor>(kUInt64, shape);
  // auto tensor_node = kg->NewValueNode(tensor_abstract, tensor);
  // common::AnfAlgo::SetOutputInferTypeAndShape({TypeId::kNumberTypeUInt64}, {shape}, tensor_node.get());

  // // create parameter node
  // auto param_node = kg->NewParameter(tensor_abstract);
  // param_node->set_default_param(tensor);

  // create assign ops node
  // std::vector<AnfNodePtr> assign_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimAssign->name()))};
  // assign_inputs.emplace_back(param_node);
  // assign_inputs.emplace_back(tensor_node);
  // CNodePtr assign_node = NewCNode(assign_inputs, fg);
  // assign_node->set_abstract(tensor_abstract);
  // MS_EXCEPTION_IF_NULL(assign_node);
  // common::AnfAlgo::SetOutputInferTypeAndShape({TypeId::kNumberTypeUInt64}, {shape}, assign_node.get());

// 参考AddFvParameter版本
  // value = 888888;
  // std::vector<int64_t> shape = {1};
  // tensor::TensorPtr tensor = std::make_shared<tensor::Tensor>(TypeId::kNumberTypeUInt64, shape);
  // MS_EXCEPTION_IF_NULL(tensor);
  // auto data_ptr = tensor->data_c();
  // MS_EXCEPTION_IF_NULL(data_ptr);
  // auto ptr = static_cast<uint64_t *>(data_ptr);
  // *ptr = value;

  // ParamInfoPtr param_info = std::make_shared<ParamInfo>();
  // param_info->set_name(name);
  // tensor->set_param_info(param_info);

  // MS_LOG(WARNING) << "MyTest Add Input Pass, WZB5555555555555";
  // ParameterPtr param = fg->AddStatesParameter(name, tensor);
  // auto param = fg->add_parameter();
  // param->set_name("counts");
  // MS_EXCEPTION_IF_NULL(param->debug_info());
  // param->debug_info()->set_name("counts");
  // param->debug_info()->set_trace_info(nullptr);
  // MS_EXCEPTION_IF_NULL(tensor);
  // param->set_abstract(tensor->ToAbstract());
  // param->set_default_param(tensor);
  // if (fg->manager_.lock()) {
  //   manager_.lock()->AddParameter(shared_from_base<FuncGraph>(), param);
  // } else {
  //   parameters_.push_back(param);
  // }
  // return param;
// 原始版本
  // kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
  // builder.SetOutputsFormat({kOpFormat_DEFAULT});
  // builder.SetOutputsDeviceType({kNumberTypeUInt64});
  // builder.SetOutputsKernelObjectType({kernel::KernelObjectType::TENSOR});
  // AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), param.get());

  // auto kg = fg->cast<KernelGraphPtr>();
  // MS_EXCEPTION_IF_NULL(kg);
  // auto kg_inputs = kg->MutableInputs();
  // MS_EXCEPTION_IF_NULL(kg_inputs);
  // auto new_parameter = CreateNewParameter(param, kg.get());
  // kg_inputs->push_back(new_parameter);
  // kg->FrontBackendMapAdd(param, new_parameter);
  // MS_EXCEPTION_IF_NULL(fg);
  // std::vector<int64_t> shape = {1};
  // auto param = fg->add_parameter();
  // MS_EXCEPTION_IF_NULL(param);
  // tensor::TensorPtr tensor = std::make_shared<tensor::Tensor>(TypeId::kNumberTypeUInt64, shape);
  // MS_EXCEPTION_IF_NULL(tensor);
  // auto data_ptr = tensor->data_c();
  // MS_EXCEPTION_IF_NULL(data_ptr);
  // auto ptr = static_cast<uint64_t *>(data_ptr);
  // *ptr = value;
  // tensor->set_param_info(std::make_shared<mindspore::ParamInfo>());
  // param->set_abstract(tensor->ToAbstract());
  // parameter->set_kernel_info(vnode->kernel_info_ptr());
  // param->set_default_param(tensor);
  // return param_node;
}
}  // namespace
bool AddStatusInputForRandomOperator::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  bool changed = false;
  // get random snap from attr
  std::map<std::string, std::vector<RandomNode>> snap_map = {};
  if (graph->has_attr(kAttrRandomOpSnapShot)) {
    auto value = graph->get_attr(kAttrRandomOpSnapShot);
    MS_EXCEPTION_IF_NULL(value);
    snap_map = Deserialization(GetValue<std::string>(value));
  }

  std::vector<AnfNodePtr> node_list = TopoSort(graph->get_return());
  auto random_node_in_cur_graph = FilterRandomNodeFromToposortList(node_list);
  if (!snap_map.empty() && !CheckMatch(random_node_in_cur_graph, snap_map)) {
    MS_LOG(WARNING) << "Graph " << graph->ToString() << " attr " << kAttrRandomOpSnapShot
                    << " and actual nodes is not matched, this attr will be ignored.";
    snap_map = {};
  }
  for (const auto &[k, v] : random_node_in_cur_graph) {
    for (size_t i = 0; i < v.size(); ++i) {
      MS_EXCEPTION_IF_NULL(v[i]);
      auto cnode = v[i]->cast<CNodePtr>();
      std::string node_fullname = cnode->fullname_with_scope();
      auto [s0, s1, seed_attrs] = GetSnapStatus(snap_map, k, i);
      for (const auto &[attr_name, attr_value] : seed_attrs) {
        if (!common::AnfAlgo::HasNodeAttr(attr_name, cnode)) {
          MS_LOG(EXCEPTION) << "Node " << cnode->fullname_with_scope() << " does not have attr " << attr_name
                            << ", but read " << attr_value << " from checkpoint.";
        }
        int64_t value = common::AnfAlgo::GetNodeAttr<int64_t>(cnode, attr_name);
        if (value == 0) {
          MS_LOG(EXCEPTION) << "Node " << cnode->fullname_with_scope() << " have attr " << attr_name << " value is "
                            << value << ", in this case the randomness cannot be fixed.";
        }
        if (value != attr_value) {
          MS_LOG(EXCEPTION)
            << "Node " << cnode->fullname_with_scope() << " have attr " << attr_name << " value is " << value
            << ", but read " << attr_value
            << " from checkpoint. When loading the operators’ random state, please do not modify the network script.";
        }
      }
      MS_LOG(WARNING) << "MyTest Add Input Pass, WZB";
      // cnode->add_input(CreateInput(kernel_graph, s0));
      // cnode->add_input(CreateInput(kernel_graph, s1));
      cnode->add_input(CreateInputParam(graph, s0, "counts"));
      cnode->add_input(CreateInputParam(graph, s1, "states"));
    }
  }
  return changed;
}
}  // namespace mindspore::opt
