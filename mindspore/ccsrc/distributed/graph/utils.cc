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

#include <map>
#include <tuple>
#include <utility>
#include <string>
#include <memory>
#include <vector>
#include "include/backend/distributed/graph/utils.h"

namespace mindspore {
namespace distributed {
// Create a dummy value or parameter node just with value 1.0.
AnfNodePtr CreateDummyANode(const FuncGraphPtr &fg, bool is_parameter) {
  MS_EXCEPTION_IF_NULL(fg);
  tensor::TensorPtr fake_tensor = std::make_shared<tensor::Tensor>(1.0);
  MS_EXCEPTION_IF_NULL(fake_tensor);

  if (is_parameter) {
    ParameterPtr dummy_param = fg->add_parameter();
    MS_EXCEPTION_IF_NULL(dummy_param);
    dummy_param->set_abstract(fake_tensor->ToAbstract());
    return dummy_param;
  } else {
    ValueNodePtr dummy_value = NewValueNode(fake_tensor);
    MS_EXCEPTION_IF_NULL(dummy_value);
    return dummy_value;
  }
  return nullptr;
}

// Create a dummy value or parameter node with same type as origin node, while only gets shape [1];
AnfNodePtr CreateANodeByOriginType(const AnfNodePtr &origin_node) { return nullptr; }

// Create a dummy value or parameter node with same abstract as the origin node.
AnfNodePtr CreateANodeByOriginNode(const AnfNodePtr &origin_node, bool is_parameter) {
  MS_EXCEPTION_IF_NULL(origin_node);
  if (!origin_node->abstract()->isa<abstract::AbstractTensor>()) {
    MS_LOG(EXCEPTION) << "Only support tensor abstract for now, but got node " << origin_node->DebugString()
                      << " abstract " << origin_node->abstract()->ToString();
  }

  auto origin_abs = origin_node->abstract()->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(origin_abs);
  if (is_parameter) {
    ParameterPtr dummy_param = origin_node->func_graph()->add_parameter();
    MS_EXCEPTION_IF_NULL(dummy_param);
    dummy_param->set_abstract(origin_abs);
    return dummy_param;
  } else {
    TypeId type_id = origin_abs->element()->BuildType()->type_id();
    ShapeVector shape = origin_abs->shape()->shape();
    ValueNodePtr dummy_value = NewValueNode(std::make_shared<tensor::Tensor>(type_id, shape));
    MS_EXCEPTION_IF_NULL(dummy_value);
    return dummy_value;
  }
  return nullptr;
}

AnfNodePtr CreateReplacedNode(const FuncGraphPtr &func_graph, const AnfNodePtr &origin_node) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(origin_node);
  MS_EXCEPTION_IF_NULL(origin_node->abstract());
  if (origin_node->abstract()->isa<abstract::AbstractTuple>()) {
    auto kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(origin_node, kIndex0);
    auto real_output = kernel_with_index.first;
    if (!IsPrimitiveCNode(real_output, prim::kPrimMakeTuple)) {
      MS_LOG(EXCEPTION) << "Tuple output is not a MakeTuple node: " << real_output->DebugString();
    }
    AnfNodePtrList tuple_inputs;
    auto tuple_elements = origin_node->abstract()->cast<abstract::AbstractTuplePtr>()->elements();
    for (size_t i = kIndex0; i < tuple_elements.size(); i++) {
      // If tuple input is a ValueNode, use it as new tuple's input.
      const auto tuple_input = real_output->cast<CNodePtr>()->input(i + kSizeOne);
      if (tuple_input->isa<Parameter>() || tuple_input->isa<ValueNode>()) {
        MS_LOG(INFO) << "Use " << tuple_input->DebugString() << " as replaced output.";
        (void)tuple_inputs.emplace_back(tuple_input);
        continue;
      }

      const auto &element = tuple_elements[i];
      MS_EXCEPTION_IF_NULL(element);
      auto tensor_abstract = element->cast<abstract::AbstractTensorPtr>();
      if (!tensor_abstract) {
        MS_LOG(EXCEPTION) << "Only support to replace tuple with all tensor elements.";
      }
      auto fake_tensor = std::make_shared<tensor::Tensor>(tensor_abstract->element()->BuildType()->type_id(),
                                                          tensor_abstract->shape()->shape());
      MS_EXCEPTION_IF_NULL(fake_tensor);
      auto fake_value_node = NewValueNode(fake_tensor);
      MS_EXCEPTION_IF_NULL(fake_value_node);
      fake_value_node->set_abstract(fake_tensor->ToAbstract());
      (void)tuple_inputs.emplace_back(fake_value_node);
    }
    return CreateMakeTupleNode(func_graph, tuple_inputs);
  } else {
    return CreateDummyANode(func_graph);
  }
}

AnfNodePtr CreateDependNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input1, const AnfNodePtr &input2) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(input1);
  MS_EXCEPTION_IF_NULL(input2);

  AnfNodePtrList depend_node_inputs = {NewValueNode(prim::kPrimDepend), input1, input2};
  auto depend_node = func_graph->NewCNode(depend_node_inputs);
  MS_EXCEPTION_IF_NULL(depend_node);
  return depend_node;
}

AnfNodePtr CreateMakeTupleNode(const FuncGraphPtr &func_graph, const AnfNodePtrList &tuple_inputs) {
  MS_EXCEPTION_IF_NULL(func_graph);
  AnfNodePtrList new_make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
  (void)new_make_tuple_inputs.insert(new_make_tuple_inputs.cend(), tuple_inputs.cbegin(), tuple_inputs.cend());
  auto make_tuple_node = func_graph->NewCNode(new_make_tuple_inputs);
  MS_EXCEPTION_IF_NULL(make_tuple_node);
  return make_tuple_node;
}

CNodePtr CreateP2PSendNode(const FuncGraphPtr &func_graph, const SrcNodeInfo &single_src_info, const DstNodeInfo &) {
  MS_EXCEPTION_IF_NULL(func_graph);
  const auto &src_node = single_src_info.src_node;
  MS_EXCEPTION_IF_NULL(src_node);

  AnfNodePtrList send_inputs = {NewValueNode(std::make_shared<Primitive>(kRpcSendOpName))};
  AnfNodePtr dummy_value = nullptr;
  if (IsPrimitiveCNode(src_node, prim::kPrimUpdateState)) {
    // This means it's a control edge originally.
    // Sends a dummy tensor to remote.
    dummy_value = CreateDummyANode(func_graph);
    MS_EXCEPTION_IF_NULL(dummy_value);
    AnfNodePtr depend_node = CreateDependNode(src_node->func_graph(), dummy_value, src_node);
    MS_EXCEPTION_IF_NULL(depend_node);
    send_inputs.push_back(depend_node);
  } else {
    send_inputs.push_back(src_node);
  }

  CNodePtr send_node = func_graph->NewCNode(send_inputs);
  MS_EXCEPTION_IF_NULL(send_node);
  return send_node;
}

CNodePtr CreateP2PRecvNode(const FuncGraphPtr &func_graph, const SrcNodeInfo &single_src_info,
                           const DstNodeInfo &single_dst_info) {
  MS_EXCEPTION_IF_NULL(func_graph);
  const auto &src_node = single_src_info.src_node;
  MS_EXCEPTION_IF_NULL(src_node);
  const auto &dst_node = single_dst_info.dst_node;
  MS_EXCEPTION_IF_NULL(dst_node);

  // For recv node, it must has monad as last input because it always updates the input tensor.
  AnfNodePtrList recv_inputs = {NewValueNode(std::make_shared<Primitive>(kRpcRecvOpName))};
  AnfNodePtr dummy_val = nullptr;
  if (IsPrimitiveCNode(src_node, prim::kPrimUpdateState)) {
    // This means it's a control edge originally.
    // Receive a dummy tensor from remote.
    dummy_val = CreateDummyANode(func_graph);
  } else {
    dummy_val = CreateANodeByOriginNode(src_node);
  }

  recv_inputs.push_back(dummy_val);
  CNodePtr recv_node = func_graph->NewCNode(recv_inputs);
  MS_EXCEPTION_IF_NULL(recv_node);
  return recv_node;
}

FuncGraphPtr GetCallNodeFuncGraph(const CNodePtr &call_node) {
  MS_EXCEPTION_IF_NULL(call_node);
  auto input_0 = call_node->input(kIndex0);
  if (!input_0->isa<ValueNode>()) {
    return nullptr;
  }
  auto value_node = input_0->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  auto value = value_node->value();
  MS_EXCEPTION_IF_NULL(value);
  return value->cast<FuncGraphPtr>();
}

AnfNodePtrMatrix FilterDependencyToHangNodes(const FuncGraphSet &all_fgs, const AnfNodePtrMatrix &hanging_src_nodes) {
  AnfNodePtrMatrix depend_matrix;
  for (const auto &fg : all_fgs) {
    MS_EXCEPTION_IF_NULL(fg);
    auto return_node = fg->get_return();
    MS_EXCEPTION_IF_NULL(return_node);
    AnfNodePtrList nodes = FuncGraph::TopoSort(return_node);
    // Trasverse all nodes in topo-sort so that time complexity is O(n).
    for (const auto &node : nodes) {
      MS_EXCEPTION_IF_NULL(node);
      if (!node->isa<CNode>()) {
        continue;
      }
      CNodePtr cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      const auto &inputs = cnode->inputs();
      // Traverse all inputs and only filter out inputs which is in target nodes set.
      for (const auto &input : inputs) {
        MS_EXCEPTION_IF_NULL(input);
        // If the input is stored already, this means it depends on some of target nodes, so we expand its inputs and
        // insert them.
        if (depend_matrix.count(input) != 0) {
          (void)depend_matrix[node].insert(depend_matrix[input].begin(), depend_matrix[input].end());
        }
        // If input itself is in target nodes set, insert it as well.
        if (hanging_src_nodes.count(input) != 0) {
          (void)depend_matrix[node].insert(input);
        }
      }
    }
  }
  return depend_matrix;
}

AnfNodePtrSet ReduceToMinDependNodeSet(const AnfNodePtrSet &depended_hanging_nodes,
                                       const AnfNodePtrMatrix &hanging_src_nodes) {
  AnfNodePtrSet min_nodes_set(depended_hanging_nodes);
  for (const AnfNodePtr &depended_node : depended_hanging_nodes) {
    if (hanging_src_nodes.count(depended_node) != 0) {
      const AnfNodePtrSet &already_depend_nodes = hanging_src_nodes.at(depended_node);
      // If this depended hanging node depends on nodes that's already in depended_hanging_nodes set, erase these nodes.
      std::for_each(already_depend_nodes.begin(), already_depend_nodes.end(),
                    [&min_nodes_set](const auto &n) { (void)min_nodes_set.erase(n); });
    }
  }
  return min_nodes_set;
}

void Depend(const AnfNodePtrSet &src_nodes, const AnfNodePtrList &dst_nodes) {
  if (dst_nodes.empty()) {
    MS_LOG(EXCEPTION) << "Depend nodes list is empty.";
  }
  // dst_nodes must be all cnodes so that they can depend on other nodes.
  bool is_all_cnodes = std::all_of(dst_nodes.begin(), dst_nodes.end(), [](const AnfNodePtr &n) {
    MS_EXCEPTION_IF_NULL(n);
    return n->isa<CNode>();
  });
  if (!is_all_cnodes) {
    MS_LOG(EXCEPTION) << "Depend nodes must be cnodes so topo relationship can be created.";
  }

  // Create depended node from src_nodes.
  AnfNodePtr depend_input2 = nullptr;
  if (src_nodes.size() == kSizeOne) {
    depend_input2 = *src_nodes.begin();
  } else {
    AnfNodePtrList make_tuple_list;
    for (const AnfNodePtr &n : src_nodes) {
      make_tuple_list.push_back(n);
    }
    depend_input2 = CreateMakeTupleNode(dst_nodes[kIndex0]->func_graph(), make_tuple_list);
  }
  MS_EXCEPTION_IF_NULL(depend_input2);

  // Update connection relationship.
  for (const AnfNodePtr &n : dst_nodes) {
    CNodePtr cnode = n->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    AnfNodePtr depend_node = CreateDependNode(cnode->func_graph(), cnode->input(kIndex1), depend_input2);
    MS_EXCEPTION_IF_NULL(depend_node);

    cnode->func_graph()->manager()->SetEdge(cnode, kIndex1, depend_node);
  }
}
}  // namespace distributed
}  // namespace mindspore
