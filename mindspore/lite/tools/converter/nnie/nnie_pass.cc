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

#include "./nnie_pass.h"
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <utility>
#include "checker/op_checker.h"
#include "checker/links_checker.h"
#include "./nnie_segdata_generate.h"
#include "./nnie_inplace_fusion_pass.h"
#include "./mindir_to_wk_pass.h"
#include "deparser/caffe_node_deparser.h"
#include "./unify_format_to_caffe_pass.h"
#include "./conv_weight_to_caffe_pass.h"
#include "./dump_graph.h"
#include "./pass_registry.h"
#include "./ops_def.h"
#include "ops/custom.h"
#include "ops/eltwise.h"
#include "ops/bias_add.h"
#include "ops/fusion/activation.h"

namespace mindspore {
namespace opt {
SubgraphC::SubgraphC(int32_t id) {
  id_ = id;
  flag_ = true;
  has_roipooling_ = false;
}

SubgraphC::~SubgraphC() {
  custom_ = nullptr;
  nodes_.clear();
  inputs_nodes_.clear();
  inputs_dims_.clear();
  inputs_names_.clear();
  outputs_nodes_.clear();
  outputs_dims_.clear();
  outputs_names_.clear();
}

namespace {
STATUS Relu6SubGraph(const CNodePtr &node, const FuncGraphPtr &func_graph) {
  auto clip_node = node->input(1)->cast<CNodePtr>();
  auto name = clip_node->fullname_with_scope();

  auto prim0 = std::make_unique<ops::Activation>();
  prim0->set_activation_type(mindspore::ActivationType::RELU);
  std::vector<AnfNodePtr> inputs0(clip_node->inputs().begin() + 1, clip_node->inputs().end());
  auto new_cnode0 = func_graph->NewCNode(std::shared_ptr<PrimitiveC>(prim0.release()), inputs0);
  new_cnode0->set_fullname_with_scope(name + "-relu-0");
  new_cnode0->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, node->input(1)->Shape()));

  auto prim1 = std::make_unique<mindspore::ops::BiasAdd>();
  prim1->AddAttr("num_axes", MakeValue(1));
  prim1->AddAttr("axis", MakeValue(1));
  std::vector<AnfNodePtr> inputs1 = {new_cnode0};
  std::vector<int64_t> dims;
  nnie::GetShapeVectorFromCNode(clip_node, &dims);
  ShapeVector shape = {dims[1]};
  auto tensor_info = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, shape);
  auto *tensor_info_data = reinterpret_cast<float *>(malloc(dims[1] * sizeof(float)));
  for (int j = 0; j < dims[1]; j++) {
    tensor_info_data[j] = -6;
  }
  auto tensor_data = static_cast<float *>(tensor_info->data_c());
  memcpy_s(tensor_data, dims[1] * sizeof(float), tensor_info_data, dims[1] * sizeof(float));
  auto param_node = func_graph->add_parameter();
  auto abstract_tensor = tensor_info->ToAbstract();
  if (abstract_tensor == nullptr) {
    MS_LOG(ERROR) << "Create abstract tensor failed.";
    return RET_ERROR;
  }
  param_node->set_abstract(abstract_tensor);
  param_node->set_default_param(tensor_info);
  inputs1.push_back(param_node);
  auto new_cnode1 = func_graph->NewCNode(std::shared_ptr<ops::PrimitiveC>(prim1.release()), inputs1);
  new_cnode1->set_fullname_with_scope(name + "-BiasAdd-0");
  new_cnode1->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, node->input(1)->Shape()));

  auto prim2 = std::make_unique<ops::Activation>();
  prim2->set_activation_type(mindspore::ActivationType::RELU);
  std::vector<AnfNodePtr> inputs2;
  inputs2.push_back(new_cnode1);
  auto new_cnode2 = func_graph->NewCNode(std::shared_ptr<ops::PrimitiveC>(prim2.release()), inputs2);
  new_cnode2->set_fullname_with_scope(name + "-relu-1");
  new_cnode2->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, node->input(1)->Shape()));

  auto prim3 = std::make_unique<mindspore::ops::Eltwise>();
  prim3->set_mode(mindspore::EltwiseMode::SUM);
  prim3->AddAttr("coeff_0", MakeValue(1));
  prim3->AddAttr("coeff_1", MakeValue(-1));
  std::vector<AnfNodePtr> inputs3;
  inputs3.push_back(new_cnode2);
  inputs3.push_back(new_cnode0);
  auto new_cnode3 = func_graph->NewCNode(std::shared_ptr<ops::PrimitiveC>(prim3.release()), inputs3);
  new_cnode3->set_fullname_with_scope(name + "-eltwise-1");
  new_cnode3->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, node->input(1)->Shape()));

  auto manager = Manage(func_graph, true);
  manager->Replace(node->input(1), new_cnode3);
  return RET_OK;
}

STATUS GetNodeShape(const AnfNodePtr &node, std::vector<int64_t> *dims) {
  auto input_cnode = node->cast<CNodePtr>();
  if (input_cnode != nullptr) {
    auto input_prim = GetValueNode<lite::PrimitiveCPtr>(input_cnode->input(0));
    if (input_prim == nullptr) {
      MS_LOG(ERROR) << "input_prim is nullptr:" << input_cnode->fullname_with_scope();
      return RET_ERROR;
    }
    if (nnie::GetShapeVectorFromCNode(input_cnode, dims) != RET_OK) {
      MS_LOG(ERROR) << "get node shape failed.";
      return RET_ERROR;
    }
  } else {
    auto input_param = node->cast<ParameterPtr>();
    if (input_param == nullptr) {
      MS_LOG(ERROR) << "node should be cnode or parameter";
      return RET_ERROR;
    }
    if (nnie::GetParameterShape(input_param, dims) != RET_OK) {
      MS_LOG(ERROR) << "get node shape failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS SetCustomType(const SubgraphC &subgraph, const std::unique_ptr<mindspore::ops::Custom> &prim) {
  std::string op_type;
  if (nnie::GetPrimitiveType(subgraph.nodes_.at(0), &op_type) != RET_OK) {
    MS_LOG(ERROR) << "get cnode primitive type failed:" << subgraph.nodes_.at(0)->fullname_with_scope();
    return RET_ERROR;
  }
  if (op_type == "Proposal") {
    if (subgraph.outputs_nodes_.size() == 1) {
      prim->set_type("Proposal");
    } else {
      MS_LOG(ERROR) << "Proposal node only support single output for now";
      return RET_ERROR;
    }
  } else {
    prim->set_type("Custom");
  }
  return RET_OK;
}
}  // namespace

STATUS NniePass::ReplaceUnSupportedNodes(const FuncGraphPtr &func_graph) {
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      continue;
    }
    auto front_node = cnode->input(1);
    if (front_node == nullptr) {
      continue;
    }
    if (!utils::isa<CNodePtr>(front_node)) {
      continue;
    }
    std::string op_type_name;
    if (nnie::GetPrimitiveType(front_node, &op_type_name) != RET_OK) {
      MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode->fullname_with_scope();
      return RET_ERROR;
    }
    if (op_type_name == "Activation") {
      auto fn = front_node->cast<CNodePtr>();
      auto primitive = mindspore::GetValueNode<mindspore::PrimitivePtr>(fn->input(0));
      if (primitive == nullptr) {
        MS_LOG(ERROR) << "primitive is nullptr:" << cnode->fullname_with_scope();
        return RET_ERROR;
      }
      auto activation_prim = utils::cast<std::shared_ptr<mindspore::ops::Activation>>(primitive);
      auto activation_type = activation_prim->get_activation_type();
      if (activation_type == mindspore::RELU6) {
        Relu6SubGraph(cnode, func_graph);
      }
    }
  }
  return RET_OK;
}

STATUS NniePass::MarkNodes(const FuncGraphPtr &func_graph) {
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      continue;
    }
    auto primitive_c = GetValueNode<lite::PrimitiveCPtr>(cnode->input(0));
    if (primitive_c == nullptr) {
      MS_LOG(ERROR) << "primitive is nullptr:" << cnode->fullname_with_scope();
      return RET_ERROR;
    }

    std::string op_type_name;
    if (nnie::GetPrimitiveType(cnode, &op_type_name) != RET_OK) {
      MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode->fullname_with_scope();
      return RET_ERROR;
    }

    // mark nodes
    bool is_supported;
    if (op_type_name == "Return") {
      is_supported = false;
    } else if (op_type_name == "MakeTuple" || op_type_name == "TupleGetItem") {
      is_supported = true;
    } else {
      auto op_checker = lite::OpCheckerRegistry::GetInstance()->GetOpChecker(op_type_name);
      if (op_checker != nullptr) {
        auto node_users = func_graph->manager()->node_users()[cnode];
        is_supported = op_checker->Check(cnode, node_users.size(), mindspore::Format::NCHW);
      } else {
        MS_LOG(DEBUG) << "op checker is unsupported:" << op_type_name << ", checker result is false";
        is_supported = false;
      }
    }
    primitive_c->AddAttr("nnie_supported_node", MakeValue(is_supported));

    // mark links
    auto front_cnode = cnode->input(1)->cast<CNodePtr>();
    if (front_cnode == nullptr) {
      primitive_c->AddAttr("nnie_supported_link", MakeValue(true));  // for graph inputs
      continue;
    }
    std::string front_prim_type;
    if (nnie::GetPrimitiveType(front_cnode, &front_prim_type) != RET_OK) {
      MS_LOG(ERROR) << "get cnode primitive type failed:" << front_cnode->fullname_with_scope();
      return RET_ERROR;
    }
    if (op_type_name == "MatMul") {
      op_type_name = "FullConnection";
    }
    is_supported = lite::CheckLinks(front_prim_type, op_type_name);
    primitive_c->AddAttr("nnie_supported_link", MakeValue(is_supported));
  }
  return RET_OK;
}

AnfNodePtrList NniePass::GetSubgraphNodes(const AnfNodePtrList &cnode_list, int32_t left_id, int32_t right_id,
                                          int graph_count) {
  AnfNodePtrList nodes;
  for (int32_t i = left_id; i < right_id; i++) {
    auto &item = cnode_list[i];
    nodes.push_back(item);
    node_subgraph_map_.insert(make_pair(item, graph_count));

    auto item_cnode = item->cast<CNodePtr>();
    if (item_cnode != nullptr) {
      for (auto &input_node : item_cnode->inputs()) {
        if (input_node->cast<CNodePtr>() == nullptr &&
            std::find(nodes.begin(), nodes.end(), input_node) == nodes.end()) {
          nodes.push_back(input_node);
        }
      }
    }
  }
  return nodes;
}

STATUS NniePass::SplitSubgraphs(const FuncGraphPtr &func_graph) {
  std::vector<int32_t> split_ids;
  std::vector<bool> flags;

  AnfNodePtrList cnode_list;
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &item : node_list) {
    auto cnode = item->cast<CNodePtr>();
    if (cnode != nullptr) {
      cnode_list.push_back(item);
    }
  }

  for (size_t i = 0; i < cnode_list.size(); i++) {
    if (i < cnode_list.size() - 1) {
      auto f = nnie::GetBoolAttr(cnode_list[i], "nnie_supported_node");
      std::string next_op_type_name;
      if (nnie::GetPrimitiveType(cnode_list[i + 1], &next_op_type_name) != RET_OK) {
        MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode_list[i]->fullname_with_scope();
        return RET_ERROR;
      }
      if (f != nnie::GetBoolAttr(cnode_list[i + 1], "nnie_supported_node") ||
          (f && !nnie::GetBoolAttr(cnode_list[i], "nnie_supported_link")) || next_op_type_name == "Return") {
        split_ids.push_back(i + 1);
        flags.push_back(f);
      }
    }
  }
  split_ids.push_back(cnode_list.size());
  flags.push_back(false);

  for (size_t j = 0; j < split_ids.size(); j++) {
    int32_t left_id = 0;
    if (j != 0) {
      left_id = split_ids[j - 1];
    }

    auto nodes = GetSubgraphNodes(cnode_list, left_id, split_ids[j], j);
    auto subgraph = SubgraphC(j);
    subgraph.flag_ = flags[j];
    std::copy(nodes.begin(), nodes.end(), std::back_inserter(subgraph.nodes_));
    subgraphs_.push_back(subgraph);
  }
  return RET_OK;
}

STATUS NniePass::FindSubgraphInputNodes() {
  for (auto &subgraph : subgraphs_) {
    for (auto &node : subgraph.nodes_) {
      auto cnode = node->cast<CNodePtr>();
      if (cnode != nullptr) {
        for (size_t i = 1; i < cnode->inputs().size(); i++) {
          auto front_node = cnode->input(i);
          auto front_cnode = front_node->cast<CNodePtr>();
          if (front_cnode == nullptr) {
            continue;
          }
          if (std::find(subgraph.nodes_.begin(), subgraph.nodes_.end(), front_node) == subgraph.nodes_.end() &&
              std::find(subgraph.inputs_nodes_.begin(), subgraph.inputs_nodes_.end(), front_node) ==
                subgraph.inputs_nodes_.end()) {
            std::string front_prim_type;
            if (nnie::GetPrimitiveType(front_cnode, &front_prim_type) != RET_OK) {
              MS_LOG(ERROR) << "get cnode primitive type failed:" << front_cnode->fullname_with_scope();
              return RET_ERROR;
            }
            if (front_prim_type == "MakeTuple") {
              for (size_t j = 0; j < front_cnode->inputs().size(); j++) {
                subgraph.inputs_nodes_.push_back(front_cnode->input(j));
              }
            } else {
              subgraph.inputs_nodes_.push_back(front_node);
            }
          }
        }
      } else {
        auto param = node->cast<ParameterPtr>();
        if (param != nullptr && !param->has_default() &&
            std::find(subgraph.inputs_nodes_.begin(), subgraph.inputs_nodes_.end(), param) ==
              subgraph.inputs_nodes_.end()) {
          subgraph.inputs_nodes_.push_back(node);
        }
      }
    }
  }
  return RET_OK;
}

STATUS NniePass::FindSubgraphOutputNodes() {
  for (auto &subgraph : subgraphs_) {
    auto inputs = subgraph.inputs_nodes_;
    for (auto &input : inputs) {
      auto input_cnode = input->cast<CNodePtr>();
      if (input_cnode == nullptr) {
        continue;
      }
      auto iter = node_subgraph_map_.find(input_cnode);
      if (iter == node_subgraph_map_.end()) {
        MS_LOG(ERROR) << "There is no node in node_subgraph_map_:" << input_cnode->fullname_with_scope();
        return RET_ERROR;
      }
      auto input_graph_id = iter->second;
      if (static_cast<size_t>(input_graph_id) > subgraphs_.size()) {
        MS_LOG(ERROR) << "Error input_graph_id:" << input_graph_id;
        return RET_ERROR;
      }
      if (std::find(subgraphs_[input_graph_id].outputs_nodes_.begin(), subgraphs_[input_graph_id].outputs_nodes_.end(),
                    input) == subgraphs_[input_graph_id].outputs_nodes_.end()) {
        subgraphs_[input_graph_id].outputs_nodes_.push_back(input);
      }
    }
  }
  return RET_OK;
}

STATUS NniePass::GetSubgraphOutputShapes() {
  std::vector<int64_t> dims;
  for (auto &subgraph : subgraphs_) {
    for (auto &output : subgraph.outputs_nodes_) {
      auto output_cnode = output->cast<CNodePtr>();
      if (output_cnode == nullptr) {
        MS_LOG(ERROR) << "output node should be a cnode";
        return RET_ERROR;
      }
      auto output_prim = GetValueNode<lite::PrimitiveCPtr>(output_cnode->input(0));
      if (output_prim == nullptr) {
        MS_LOG(ERROR) << "output_prim is nullptr:" << output_cnode->fullname_with_scope();
        return RET_ERROR;
      }
      std::string output_type_name;
      if (nnie::GetPrimitiveType(output_cnode, &output_type_name) != RET_OK) {
        MS_LOG(ERROR) << "get cnode primitive type failed:" << output_cnode->fullname_with_scope();
        return RET_ERROR;
      }

      if (output_type_name == "MakeTuple") {
        for (size_t i = 1; i < output_cnode->inputs().size(); i++) {
          auto item = output_cnode->input(i);
          if (item == nullptr) {
            MS_LOG(ERROR) << "input of MakeTuple is nullptr for input_id = " << i;
            return RET_ERROR;
          }
          auto item_cnode = item->cast<CNodePtr>();
          if (item_cnode == nullptr) {
            MS_LOG(ERROR) << "input of MakeTuple is not a cnode for input_id = " << i;
            return RET_ERROR;
          }
          if (nnie::GetShapeVectorFromCNode(item_cnode, &dims) != RET_OK) {
            MS_LOG(ERROR) << "get node shape failed.";
            return RET_ERROR;
          }
          subgraph.outputs_dims_.push_back(dims);
          dims.clear();
        }
      } else {
        if (nnie::GetShapeVectorFromCNode(output_cnode, &dims) != RET_OK) {
          MS_LOG(ERROR) << "get node shape failed.";
          return RET_ERROR;
        }
        subgraph.outputs_dims_.push_back(dims);
        dims.clear();
      }
    }
  }
  return RET_OK;
}

STATUS NniePass::RemoveLastUnsupportedSubgraph(const FuncGraphPtr &func_graph) {
  auto subgraph_size = this->subgraphs_.size();
  int32_t last_id = subgraph_size - 2;
  if (last_id < 0) {
    MS_LOG(ERROR) << "split subgraph error";
    return RET_ERROR;
  }
  if (last_id == 0 && !subgraphs_[last_id].flag_) {
    MS_LOG(ERROR) << "NNIE unsupported graph";
    return RET_ERROR;
  }
  if (subgraphs_[last_id].flag_) {
    return RET_OK;
  }

  // check return inputs
  auto graph_return = func_graph->get_return();
  auto return_inputs = graph_return->inputs();
  if (return_inputs.size() > 2) {
    MS_LOG(ERROR) << "There are one more inputs of Return";
    return RET_ERROR;
  }
  auto input1 = return_inputs.at(1);
  if (input1 == nullptr) {
    MS_LOG(ERROR) << "input1 is nullptr";
    return RET_ERROR;
  }
  auto input1_cnode = input1->cast<CNodePtr>();
  if (input1_cnode == nullptr) {
    MS_LOG(ERROR) << "input1_cnode is nullptr";
    return RET_ERROR;
  }
  std::string input1_prim_type;
  if (nnie::GetPrimitiveType(input1_cnode, &input1_prim_type) != RET_OK) {
    MS_LOG(ERROR) << "get cnode primitive type failed:" << input1_cnode->fullname_with_scope();
    return RET_ERROR;
  }
  if (input1_prim_type == "MakeTuple") {
    MS_LOG(ERROR) << "The last node is MakeTuple, which should be checked true";
    return RET_ERROR;
  }

  // find the last supported subgraph
  for (; last_id > 0; last_id--) {
    if (subgraphs_.at(last_id).flag_) {
      break;
    }
  }
  auto subgraph = subgraphs_.at(last_id);

  // replace return inputs
  if (subgraph.outputs_nodes_.size() == 1) {
    if (!manager_->Replace(input1, subgraph.outputs_nodes_[0])) {
      MS_LOG(ERROR) << "replace node failed";
      return RET_ERROR;
    }
    replaced_node_map_.insert(std::make_pair(subgraph.outputs_nodes_[0], input1));
  } else {
    std::vector<AnfNodePtr> make_tuple_inputs;
    auto make_tuple_prim_ptr = std::make_shared<lite::MakeTuple>();
    if (make_tuple_prim_ptr == nullptr) {
      MS_LOG(ERROR) << "new MakeTuple failed";
      return RET_ERROR;
    }
    auto make_tuple_prim = NewValueNode(make_tuple_prim_ptr);
    make_tuple_inputs.emplace_back(make_tuple_prim);
    std::copy(subgraph.outputs_nodes_.begin(), subgraph.outputs_nodes_.end(), std::back_inserter(make_tuple_inputs));
    auto make_tuple_cnode = func_graph->NewCNode(make_tuple_inputs);
    make_tuple_cnode->set_fullname_with_scope("return tuple");
    if (!manager_->Replace(input1, make_tuple_cnode)) {
      MS_LOG(ERROR) << "replace node failed";
      return RET_ERROR;
    }
    replaced_node_map_.insert(std::make_pair(make_tuple_cnode, input1));
    subgraph.nodes_.push_back(make_tuple_cnode);
  }
  return RET_OK;
}

STATUS NniePass::BuildCustomOutputs(const FuncGraphPtr &func_graph, SubgraphC *subgraph, CNodePtr *cnode) {
  if (subgraph->outputs_nodes_.size() == 1) {
    auto abstract_tensor = nnie::CreateTensorAbstract(subgraph->outputs_dims_[0], kNumberTypeFloat32);
    if (abstract_tensor == nullptr) {
      MS_LOG(ERROR) << "abstract_tensor is nullptr";
      return RET_ERROR;
    }
    (*cnode)->set_abstract(abstract_tensor);

    if (!manager_->Replace(subgraph->outputs_nodes_[0], *cnode)) {
      MS_LOG(ERROR) << "replace node failed";
      return RET_ERROR;
    }
    replaced_node_map_.insert(std::make_pair(*cnode, subgraph->outputs_nodes_[0]));
    subgraph->nodes_.push_back(*cnode);
  } else {
    AbstractBasePtrList abstract_list;
    int idx = 0;
    for (size_t j = 0; j < subgraph->outputs_nodes_.size(); j++) {
      auto abstract_tensor = nnie::CreateTensorAbstract(subgraph->outputs_dims_[j], kNumberTypeFloat32);
      if (abstract_tensor == nullptr) {
        MS_LOG(ERROR) << "abstract_tensor is nullptr";
        return RET_ERROR;
      }
      abstract_list.emplace_back(abstract_tensor);

      auto tuple_get_item_prim_ptr = std::make_shared<lite::TupleGetItem>();
      if (tuple_get_item_prim_ptr == nullptr) {
        MS_LOG(ERROR) << "new TupleGetItem failed";
        return RET_ERROR;
      }
      auto tuple_get_item_prim = NewValueNode(tuple_get_item_prim_ptr);
      auto get_item_value = NewValueNode(MakeValue<int>(idx));
      AnfNodePtrList inputs{tuple_get_item_prim, *cnode, get_item_value};
      CNodePtr get_item_cnode = func_graph->NewCNode(inputs);
      if (get_item_cnode == nullptr) {
        MS_LOG(ERROR) << "new cnode error";
        return RET_ERROR;
      }
      get_item_cnode->set_fullname_with_scope(subgraph->outputs_nodes_.at(j)->fullname_with_scope());
      auto top_name = nnie::GetNameByAttr(subgraph->outputs_nodes_.at(j)->cast<CNodePtr>(), lite::kTopName);
      if (top_name.empty()) {
        MS_LOG(ERROR) << "get attr name failed. " << subgraph->outputs_nodes_.at(j)->fullname_with_scope();
        return RET_ERROR;
      }
      tuple_get_item_prim_ptr->AddAttr(lite::kTopName, MakeValue(top_name));

      if (!manager_->Replace(subgraph->outputs_nodes_[j], get_item_cnode)) {
        MS_LOG(ERROR) << "replace node failed";
        return RET_ERROR;
      }
      replaced_node_map_.insert(std::make_pair(get_item_cnode, subgraph->outputs_nodes_[j]));
      subgraph->nodes_.push_back(get_item_cnode);
      idx++;
    }
    (*cnode)->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));
  }
  return RET_OK;
}

STATUS NniePass::CreateUnsupportedCustom(const FuncGraphPtr &func_graph) {
  for (auto &subgraph : subgraphs_) {
    if (subgraph.flag_) {
      continue;
    }
    // create prim
    auto prim = std::make_unique<mindspore::ops::Custom>();
    if (prim == nullptr) {
      MS_LOG(ERROR) << "new op failed";
      return RET_ERROR;
    }
    // process proposal
    if (SetCustomType(subgraph, prim) != RET_OK) {
      MS_LOG(ERROR) << "set custom type failed.";
      return RET_ERROR;
    }

    // add "output_shape " attr
    std::map<std::string, std::vector<uint8_t>> custom_attrs;
    std::string dims_attr_value_str;
    for (auto &item : subgraph.outputs_dims_) {
      dims_attr_value_str += std::to_string(item.size()) + ",";
      for (auto &v : item) {
        dims_attr_value_str += std::to_string(v) + ",";
      }
    }
    std::vector<uint8_t> dims_attr_value(dims_attr_value_str.begin(), dims_attr_value_str.end());
    custom_attrs["outputs_shape"] = dims_attr_value;
    prim->set_attr(custom_attrs);
    // set custom top name
    if (subgraph.outputs_nodes_.size() == 1) {
      auto top_name = nnie::GetNameByAttr(subgraph.outputs_nodes_.at(0)->cast<CNodePtr>(), lite::kTopName);
      if (top_name.empty()) {
        MS_LOG(ERROR) << "get attr name failed. " << subgraph.outputs_nodes_.at(0)->fullname_with_scope();
        return RET_ERROR;
      }
      prim->AddAttr(lite::kTopName, MakeValue(top_name));
    }
    // set op inputs
    auto new_cnode = func_graph->NewCNode(std::shared_ptr<ops::PrimitiveC>(prim.release()), subgraph.inputs_nodes_);
    if (new_cnode == nullptr) {
      MS_LOG(ERROR) << "new cnode error";
      return RET_ERROR;
    }
    std::string custom_name = "Custom-" + std::to_string(subgraph.id_);
    for (auto output : subgraph.outputs_nodes_) {
      auto name = output->fullname_with_scope();
      replace(name.begin(), name.end(), '_', '-');
      custom_name += ("_" + name);
    }
    new_cnode->set_fullname_with_scope(custom_name);

    // build op outputs
    if (BuildCustomOutputs(func_graph, &subgraph, &new_cnode) != RET_OK) {
      MS_LOG(ERROR) << "build outputs for custom failed.";
      return RET_ERROR;
    }
    subgraph.custom_ = new_cnode;
  }
  return RET_OK;
}

STATUS NniePass::RestoreGraph(const FuncGraphPtr &func_graph) {
  for (auto &iter : replaced_node_map_) {
    if (!manager_->Replace(iter.first, iter.second)) {
      MS_LOG(ERROR) << "replace node failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS NniePass::GetWKData(const FuncGraphPtr &func_graph) {
  if (ReplaceUnSupportedNodes(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "mark graph nodes failed";
    return RET_ERROR;
  }
  if (MarkNodes(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "mark graph nodes failed";
    return RET_ERROR;
  }
  if (SplitSubgraphs(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "split subgraphs failed";
    return RET_ERROR;
  }
  if (FindSubgraphInputNodes() != RET_OK) {
    MS_LOG(ERROR) << "find subgraph IO nodes failed";
    return RET_ERROR;
  }
  if (FindSubgraphOutputNodes() != RET_OK) {
    MS_LOG(ERROR) << "find subgraph IO nodes failed";
    return RET_ERROR;
  }
  if (GetSubgraphOutputShapes() != RET_OK) {
    MS_LOG(ERROR) << "get subgraph input shapes failed:";
    return RET_ERROR;
  }
  if (RemoveLastUnsupportedSubgraph(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "remove last unsupported subgraph failed";
    return false;
  }
  if (GenerateCustomOutput(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "generate custom output failed";
    return false;
  }

  bool disable_inplace_fusion = false;
  auto disable_inplace_fusion_env = std::getenv("NNIE_DISABLE_INPLACE_FUSION");
  if (disable_inplace_fusion_env == nullptr) {
    MS_LOG(INFO) << "No DISABLE_INPLACE_FUSION, will run inplace fusion pass by default.";
  } else {
    auto disable_inplace_fusion_val = std::string(disable_inplace_fusion_env);
    if (disable_inplace_fusion_val != "on" && disable_inplace_fusion_val != "off") {
      MS_LOG(ERROR) << "NNIE_DISABLE_INPLACE_FUSION should be \"on\" or \"off\"";
      return RET_ERROR;
    }
    if (std::string(disable_inplace_fusion_env) == "on") {
      disable_inplace_fusion = true;
    }
  }
  if (!disable_inplace_fusion) {
    auto inplace_fusion_pass = std::make_shared<opt::NnieInplaceFusionPass>();
    if (!inplace_fusion_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "run inplace fusion pass failed";
      return RET_ERROR;
    }
  }

  if (CreateUnsupportedCustom(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "create custom node for subgrah failed";
    return false;
  }

  auto mindir_to_wk_pass = std::make_shared<opt::MindirToWkPass>();
  mindir_to_wk_pass->SetConfigFile(this->config_file_);
  if (!mindir_to_wk_pass->Run(func_graph)) {
    MS_LOG(ERROR) << "mindir to wk failed";
    return RET_ERROR;
  }

  if (RestoreGraph(func_graph)) {
    MS_LOG(ERROR) << "restore funcgraph from wk failed";
    return RET_ERROR;
  }

  return RET_OK;
}

int NniePass::FindLastSupportedSubGraphId() {
  auto subgraph_size = this->subgraphs_.size();
  size_t last_id = subgraph_size - 2;
  for (; last_id > 0; last_id--) {
    if (subgraphs_.at(last_id).flag_) {
      break;
    }
  }
  return last_id;
}

STATUS NniePass::GetCustomNodeOutputIndex(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                                          std::vector<int> *index) {
  auto node_users = func_graph->manager()->node_users()[cnode];
  for (auto node_user : node_users) {
    auto output_cnode = node_user.first->cast<CNodePtr>();
    if (!nnie::CheckPrimitiveType(output_cnode, prim::kPrimTupleGetItem)) {
      index->push_back(0);
    } else {
      auto post_nodes = func_graph->manager()->node_users()[output_cnode];
      if (post_nodes.empty()) {
        continue;
      }
      auto post_cnode = post_nodes.begin()->first->cast<CNodePtr>();
      if (post_cnode == nullptr) {
        MS_LOG(ERROR) << "The output of tupleGetItem is not a cnode.";
        return RET_ERROR;
      }
      auto prim = GetValueNode<PrimitivePtr>(post_cnode->input(0));
      if (GetValue<bool>(prim->GetAttr("nnie_supported_node")) != true) {
        continue;
      }
      auto inputs = output_cnode->inputs();
      if (inputs.size() != 3) {
        MS_LOG(ERROR) << "The tupleGetItem should have 3 inputs, got " << inputs.size();
        return RET_ERROR;
      }
      auto index_vnode = inputs.at(2);
      if (!utils::isa<ValueNode>(index_vnode)) {
        MS_LOG(ERROR) << "The second input of tupleGetItem is not a ValueNode";
        return RET_ERROR;
      }
      auto value_node = utils::cast<ValueNodePtr>(index_vnode);
      if (value_node == nullptr) {
        MS_LOG(ERROR) << "cast to ValueNode failed.";
        return RET_ERROR;
      }
      auto idx = value_node->value()->type()->number_type() == kNumberTypeInt64 ? GetValue<int64_t>(value_node->value())
                                                                                : GetValue<int>(value_node->value());
      if (std::find(index->begin(), index->end(), idx) == index->end()) {
        index->push_back(idx);
      }
    }
  }
  return RET_OK;
}

STATUS NniePass::GenerateCustomOutput(const FuncGraphPtr &func_graph) {
  // get seg info
  std::map<std::string, std::vector<int>> custom_names;
  for (auto &subgraph : this->subgraphs_) {
    if (!subgraph.flag_) {
      for (auto &output : subgraph.outputs_nodes_) {
        auto output_cnode = output->cast<CNodePtr>();
        if (output_cnode == nullptr) {
          MS_LOG(ERROR) << "output node should be a cnode";
          return RET_ERROR;
        }
        std::string op_type;
        if (nnie::GetPrimitiveType(output_cnode, &op_type) != RET_OK) {
          MS_LOG(ERROR) << "get primitive type failed.";
          return RET_ERROR;
        }
        if (op_type == "Proposal") {
          continue;
        }
        std::vector<int> index;
        if (GetCustomNodeOutputIndex(func_graph, output_cnode, &index) != RET_OK) {
          MS_LOG(ERROR) << "get output index failed.";
          return RET_ERROR;
        }
        custom_names.insert(std::make_pair(output_cnode->fullname_with_scope(), index));
      }
    }
  }
  CustomNodeInfo *custom_node_info = CustomNodeInfo::GetCustomNodeInfo();
  custom_node_info->SetCustomNodes(custom_names);

  auto image_lists = nnie::GetStrFromWkConfigFile(this->config_file_, "image_list");
  size_t image_cnt = image_lists.size() - 1;
  if (!custom_names.empty() && custom_names.size() != image_cnt) {
    std::cout << "prepare to generate custom layer output data." << std::endl;
    if (GenerateCustomLayerOutputData(func_graph, this->config_file_, custom_names) != RET_OK) {
      MS_LOG(ERROR) << "Generate CustomLayer OutputData failed";
      return RET_ERROR;
    }
  }
  std::string model_file = "model.ms";
  if (remove(model_file.c_str()) != RET_OK) {
    MS_LOG(ERROR) << "remove temporary model file failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS NniePass::ParseWKData(const FuncGraphPtr &func_graph) {
  subgraphs_.clear();
  // read data
  auto wk_names = nnie::GetStrFromWkConfigFile(this->config_file_, "instruction_name");
  std::string wk_file;
  if (wk_names.empty()) {
    wk_file = "inst.wk";
  } else {
    wk_file = wk_names[0];
  }
  wk_data_ = nnie::ReadWkFile(wk_file);
  if (wk_data_ == nullptr || wk_data_->empty()) {
    MS_LOG(ERROR) << "read wk file failed";
    return RET_ERROR;
  }
  if (nnie::DeleteWkFile(wk_file) != RET_OK) {
    MS_LOG(ERROR) << "delete wk file failed.";
    return RET_ERROR;
  }

  // get seg info
  int seg_num = static_cast<unsigned char>(wk_data_->at(49));
  size_t seg_start_line_id = 12, zero_id;
  for (auto k = 0; k < seg_num; k++) {
    auto subgraph = SubgraphC(k);

    int seg_type = static_cast<unsigned char>(wk_data_->at(seg_start_line_id * 16));
    int input_num = static_cast<unsigned char>(wk_data_->at(seg_start_line_id * 16 + 1));
    int output_num = static_cast<unsigned char>(wk_data_->at(seg_start_line_id * 16 + 2));
    for (auto i = 0; i < input_num; i++) {
      auto name_line_id = (seg_start_line_id + 2 + i * 4);
      std::string input_name_str(&(wk_data_->at(name_line_id * 16)), 32);
      zero_id = input_name_str.find('\000');
      auto input_name = input_name_str.substr(0, zero_id);
      subgraph.inputs_names_.push_back(input_name);
    }
    for (auto j = 0; j < output_num; j++) {
      auto name_line_id = (seg_start_line_id + 2 + (input_num + j) * 4);
      std::string output_name_str(&(wk_data_->at(name_line_id * 16)), 32);
      zero_id = output_name_str.find('\000');
      auto output_name = output_name_str.substr(0, zero_id);
      subgraph.outputs_names_.push_back(output_name);
    }

    int extra_line = 0;
    if (seg_type == 1) {  // NOTE: extra_line for seg_type=2(LSTM/RNN) is not sure
      extra_line = 7;
      subgraph.has_roipooling_ = true;
      auto name_line_id = seg_start_line_id + 1 + (input_num + output_num) * 4 + 4;
      std::string roipooling_input_name_str(&(wk_data_->at(name_line_id * 16)), 32);
      zero_id = roipooling_input_name_str.find('\000');
      subgraph.roipooling_input_name = roipooling_input_name_str.substr(0, zero_id);
    }
    seg_start_line_id += 1 + (input_num + output_num) * 4 + extra_line;
    subgraphs_.push_back(subgraph);
  }

  // create wk tensor
  wk_parameter_ = func_graph->add_parameter();
  wk_parameter_->set_name("NNIE_wk_data");

  auto type_ptr = TypeIdToType(kNumberTypeUInt8);
  ShapeVector shape_vector = {static_cast<int64_t>(wk_data_->size())};
  auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector);
  wk_parameter_->set_abstract(abstract_tensor);

  auto param_value =
    std::make_shared<tensor::Tensor>(kNumberTypeUInt8, ShapeVector({static_cast<int64_t>(wk_data_->size())}));
  auto tensor_data = param_value->data_c();
  if (tensor_data == nullptr) {
    MS_LOG(ERROR) << "new tensor::Tensor failed.";
    return RET_ERROR;
  }
  if (memcpy_s(tensor_data, param_value->Size(), reinterpret_cast<const void *>(wk_data_->data()), wk_data_->size()) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  wk_parameter_->set_default_param(param_value);
  return RET_OK;
}

STATUS NniePass::MapNodeIOInfo(const FuncGraphPtr &func_graph) {
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &item : node_list) {
    auto cnode = item->cast<CNodePtr>();
    if (cnode == nullptr || nnie::CheckPrimitiveType(cnode, prim::kPrimReturn) ||
        nnie::CheckPrimitiveType(cnode, prim::kPrimMakeTuple) ||
        mindspore::utils::isa<mindspore::abstract::AbstractTuplePtr>(cnode->abstract())) {
      continue;
    }

    auto node_top_name = nnie::GetNameByAttr(cnode, lite::kTopName);
    if (node_top_name.empty()) {
      MS_LOG(ERROR) << "get attr name failed. " << cnode->fullname_with_scope();
      return RET_ERROR;
    }
    auto pos = node_top_name.rfind("_report");
    if (pos != std::string::npos && pos == node_top_name.size() - 7) {
      node_top_name.replace(pos, 7, "");
    }
    outname_node_map_[node_top_name] = cnode;
  }
  // process graph inputs
  for (const auto &input_node : func_graph->get_inputs()) {
    outname_node_map_[input_node->fullname_with_scope()] = input_node;
  }

  return RET_OK;
}

AnfNodePtr NniePass::FindNodeByName(const FuncGraphPtr &func_graph, const std::string &node_name) {
  auto iter = outname_node_map_.find(node_name);
  if (iter != outname_node_map_.end()) {
    return iter->second;
  }

  auto t1_id = node_name.find("_reshape");
  if (t1_id != node_name.npos) {
    auto t1_name = node_name.substr(0, t1_id);
    auto t1_iter = outname_node_map_.find(t1_name);
    if (t1_iter != outname_node_map_.end()) {
      return t1_iter->second;
    }
  }

  auto t2_id = node_name.find("_permute");
  if (t2_id != node_name.npos) {
    auto t2_name = node_name.substr(0, t2_id);
    auto t2_iter = outname_node_map_.find(t2_name);
    if (t2_iter != outname_node_map_.end()) {
      return t2_iter->second;
    }
  }

  if (node_name == "reshape_lstm_0_0") {
    auto graph_return = func_graph->get_return();
    return graph_return->input(1);
  }
  return nullptr;
}

STATUS NniePass::FindSubgraphIOInfo(const FuncGraphPtr &func_graph) {
  std::vector<int64_t> dims;
  for (auto &subgraph : subgraphs_) {
    if (subgraph.has_roipooling_) {
      subgraph.inputs_names_.push_back(subgraph.roipooling_input_name);
    }
    for (const auto &input_name : subgraph.inputs_names_) {
      auto node = FindNodeByName(func_graph, input_name);
      if (node == nullptr) {
        MS_LOG(ERROR) << "can not find input_name in outname_node_map: " << input_name;
        return RET_ERROR;
      }
      subgraph.inputs_nodes_.push_back(node);
      if (GetNodeShape(node, &dims) != RET_OK) {
        MS_LOG(ERROR) << "get node shape failed";
        return RET_ERROR;
      }
      subgraph.inputs_dims_.push_back(dims);
      dims.clear();
    }

    for (const auto &output_name : subgraph.outputs_names_) {
      auto node = FindNodeByName(func_graph, output_name);
      if (node == nullptr) {
        MS_LOG(ERROR) << "can not find output_name in outname_node_map: " << output_name;
        return RET_ERROR;
      }
      subgraph.outputs_nodes_.push_back(node);
      if (GetNodeShape(node, &dims) != RET_OK) {
        MS_LOG(ERROR) << "get node shape failed";
        return RET_ERROR;
      }
      subgraph.outputs_dims_.push_back(dims);
      dims.clear();
    }
  }
  return RET_OK;
}

STATUS NniePass::SetCustomAttrs(const SubgraphC &subgraph, int32_t id,
                                std::map<std::string, std::vector<uint8_t>> *custom_attrs) {
  // add "id" attr
  auto id_attr_value_str = std::to_string(id);
  std::vector<uint8_t> id_attr_value(id_attr_value_str.begin(), id_attr_value_str.end());
  custom_attrs->insert(std::make_pair("id", id_attr_value));

  // add "input_shape " attr
  std::string input_dims_attr_value_str;
  for (auto &item : subgraph.inputs_dims_) {
    input_dims_attr_value_str += std::to_string(item.size()) + ",";
    for (auto &v : item) {
      input_dims_attr_value_str += std::to_string(v) + ",";
    }
  }
  std::vector<uint8_t> input_dims_attr_value(input_dims_attr_value_str.begin(), input_dims_attr_value_str.end());
  custom_attrs->insert(std::make_pair("inputs_shape", input_dims_attr_value));

  // add "output_shape " attr
  std::string output_dims_attr_value_str;
  for (auto &item : subgraph.outputs_dims_) {
    output_dims_attr_value_str += std::to_string(item.size()) + ",";
    for (auto &v : item) {
      output_dims_attr_value_str += std::to_string(v) + ",";
    }
  }
  std::vector<uint8_t> output_dims_attr_value(output_dims_attr_value_str.begin(), output_dims_attr_value_str.end());
  custom_attrs->insert(std::make_pair("outputs_shape", output_dims_attr_value));

  // add "ForwardWithBbox" attr
  for (auto &input : subgraph.inputs_nodes_) {
    auto input_cnode = input->cast<CNodePtr>();
    if (input_cnode == nullptr) {
      continue;
    }
    std::string prim_type;
    if (nnie::GetPrimitiveType(input_cnode, &prim_type) != RET_OK) {
      MS_LOG(ERROR) << "get op primitive type failed";
      return RET_ERROR;
    }
    if (prim_type == "Proposal") {
      auto val_str = std::to_string(1);
      std::vector<uint8_t> val_vec(val_str.begin(), val_str.end());
      custom_attrs->insert(std::make_pair("ForwardWithBbox", val_vec));
    }
  }
  return RET_OK;
}

STATUS NniePass::SetCustomOutputs(const FuncGraphPtr &func_graph, SubgraphC *subgraph, const CNodePtr &new_cnode) {
  std::vector<std::string> outputs_names;
  if (subgraph->outputs_nodes_.size() == 1) {
    auto abstract_tensor = nnie::CreateTensorAbstract(subgraph->outputs_dims_.at(0), kNumberTypeFloat32);
    if (abstract_tensor == nullptr) {
      MS_LOG(ERROR) << "abstract_tensor is nullptr";
      return RET_ERROR;
    }
    new_cnode->set_abstract(abstract_tensor);

    if (subgraph->outputs_names_[0].empty()) {
      MS_LOG(ERROR) << "output node name is empty";
      return RET_ERROR;
    }
    outputs_names.push_back(subgraph->outputs_names_[0]);

    if (!func_graph->manager()->Replace(subgraph->outputs_nodes_.at(0), new_cnode)) {
      MS_LOG(ERROR) << "replace node failed";
      return RET_ERROR;
    }
  } else {
    AbstractBasePtrList abstract_list;
    int idx = 0;
    for (size_t j = 0; j < subgraph->outputs_nodes_.size(); j++) {
      auto abstract_tensor = nnie::CreateTensorAbstract(subgraph->outputs_dims_.at(j), kNumberTypeFloat32);
      if (abstract_tensor == nullptr) {
        MS_LOG(ERROR) << "abstract_tensor is nullptr";
        return RET_ERROR;
      }
      abstract_list.emplace_back(abstract_tensor);

      auto tuple_get_item_prim_ptr = std::make_shared<lite::TupleGetItem>();
      if (tuple_get_item_prim_ptr == nullptr) {
        MS_LOG(ERROR) << "new TupleGetItem failed";
        return RET_ERROR;
      }
      auto tuple_get_item_prim = NewValueNode(tuple_get_item_prim_ptr);
      auto get_item_value = NewValueNode(MakeValue<int>(idx));
      AnfNodePtrList inputs{tuple_get_item_prim, new_cnode, get_item_value};
      CNodePtr get_item_cnode = func_graph->NewCNode(inputs);
      if (get_item_cnode == nullptr) {
        MS_LOG(ERROR) << "new cnode error";
        return RET_ERROR;
      }
      if (subgraph->outputs_names_[j].empty()) {
        MS_LOG(ERROR) << "output node name is empty";
        return RET_ERROR;
      }
      outputs_names.push_back(subgraph->outputs_names_[j]);

      if (!func_graph->manager()->Replace(subgraph->outputs_nodes_.at(j), get_item_cnode)) {
        MS_LOG(ERROR) << "replace node failed";
        return RET_ERROR;
      }
      idx++;
    }
    new_cnode->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));
  }
  new_cnode->AddAttr("outputs_names", MakeValue(outputs_names));
  return RET_OK;
}

STATUS NniePass::CreateCustom(const FuncGraphPtr &func_graph) {
  int32_t custom_num = subgraphs_.size();
  int32_t count = 0;
  for (int32_t i = subgraphs_.size() - 1; i >= 0; i--) {
    auto &subgraph = subgraphs_.at(i);
    count++;
    auto id = custom_num - count;

    // create prim
    auto prim = std::make_unique<mindspore::ops::Custom>();
    if (prim == nullptr) {
      MS_LOG(ERROR) << "new op failed";
      return RET_ERROR;
    }
    prim->set_type("NNIE");

    std::map<std::string, std::vector<uint8_t>> custom_attrs;
    if (SetCustomAttrs(subgraph, id, &custom_attrs) != RET_OK) {
      MS_LOG(ERROR) << "set supported custom op attrs failed";
      return RET_ERROR;
    }
    prim->set_attr(custom_attrs);

    // set op inputs
    auto new_cnode = func_graph->NewCNode(std::shared_ptr<ops::PrimitiveC>(prim.release()), subgraph.inputs_nodes_);
    if (new_cnode == nullptr) {
      MS_LOG(ERROR) << "new cnode error";
      return RET_ERROR;
    }
    new_cnode->set_fullname_with_scope("Custom-" + std::to_string(id));
    new_cnode->add_input(wk_parameter_);  // add wk data as an input

    // build op outputs
    if (SetCustomOutputs(func_graph, &subgraph, new_cnode) != RET_OK) {
      MS_LOG(ERROR) << "set supported custom op outputs failed";
      return RET_ERROR;
    }

    subgraph.custom_ = new_cnode;
  }
  return RET_OK;
}

STATUS NniePass::PrepareGraph(const FuncGraphPtr &func_graph) {
  if (ParseWKData(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "parse wk data failed";
    return RET_ERROR;
  }
  if (MapNodeIOInfo(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "map nodes IO info failed";
    return RET_ERROR;
  }
  if (FindSubgraphIOInfo(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "find subgraphs IO info failed";
    return RET_ERROR;
  }
  if (CreateCustom(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "create custom node for subgraph failed";
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS NniePass::ModifyGraphInputs(const FuncGraphPtr &func_graph) {
  auto image_type = nnie::GetStrFromWkConfigFile(this->config_file_, "image_type");
  if (image_type[0].empty()) {
    MS_LOG(ERROR) << "get image type failed";
    return RET_ERROR;
  } else if (image_type[0] == std::to_string(SVP_BLOB_TYPE_YUV420SP) ||
             image_type[0] == std::to_string(SVP_BLOB_TYPE_YUV422SP)) {
    MS_LOG(ERROR) << image_type[0] + " image type is not currently supported.";
    return RET_ERROR;
  } else if (image_type[0] != std::to_string(SVP_BLOB_TYPE_S32) && image_type[0] != std::to_string(SVP_BLOB_TYPE_U8)) {
    MS_LOG(ERROR) << "error image_type:" << image_type[0];
    return RET_ERROR;
  }

  if (image_type[0] == std::to_string(SVP_BLOB_TYPE_S32)) {
    return RET_OK;
  }
  for (auto &subgraph : subgraphs_) {
    if (subgraph.flag_) {
      for (auto &input : subgraph.inputs_nodes_) {
        auto param = input->cast<ParameterPtr>();
        if (param != nullptr && !param->has_default()) {
          auto param_abstract = param->abstract();
          if (param_abstract == nullptr) {
            MS_LOG(ERROR) << "param_abstract is nullptr";
            return RET_ERROR;
          }
          auto abstractScalar = utils::cast<abstract::AbstractTensorPtr>(param_abstract);
          if (abstractScalar == nullptr) {
            MS_LOG(ERROR) << "abstractScalar is nullptr";
            return RET_ERROR;
          }
          auto element = abstractScalar->element();
          if (element == nullptr) {
            MS_LOG(ERROR) << "element is nullptr";
            return RET_ERROR;
          }
          element->set_type(kInt8);
        }
      }
    }
  }
  return RET_OK;
}

STATUS NniePass::AdjustFormatAndWeight(const FuncGraphPtr &func_graph, bool reset) {
  auto fmk_ptr = func_graph->get_attr("fmk");
  if (fmk_ptr == nullptr) {
    MS_LOG(ERROR) << "fmk_ptr is nullptr";
    return RET_ERROR;
  }
  int fmk = GetValue<int>(fmk_ptr);
  auto format_adjust_pass = std::make_shared<opt::UnifyFormatToCaffe>();
  format_adjust_pass->Init(static_cast<nnie::FmkType>(fmk));
  auto weight_adjust_pass = std::make_shared<opt::ConvWeightToCaffe>();
  weight_adjust_pass->init(static_cast<nnie::FmkType>(fmk));
  if (!reset) {
    if (!format_adjust_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "fy format failed.";
      return RET_ERROR;
    }
    if (!weight_adjust_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "unify weight failed.";
      return RET_ERROR;
    }
  } else {
    if (!format_adjust_pass->RunReset(func_graph)) {
      MS_LOG(ERROR) << "reset format failed.";
      return RET_ERROR;
    }
    if (!weight_adjust_pass->RunReset(func_graph)) {
      MS_LOG(ERROR) << "reset weight failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

bool NniePass::Run(const FuncGraphPtr &func_graph) {
  // prepare
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "func_graph is nullptr";
    return false;
  }
  if (mindspore::lite::DumpGraph(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "export ms model failed.";
    return false;
  }
  manager_ = Manage(func_graph, true);
  if (manager_ == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return false;
  }
  auto nnie_config_path = std::getenv("NNIE_CONFIG_PATH");
  if (nnie_config_path == nullptr) {
    MS_LOG(WARNING) << "No NNIE_CONFIG_PATH, please export NNIE_CONFIG_PATH or use the default path: \"./nnie.cfg\"";
    this->config_file_ = "./nnie.cfg";
  } else {
    this->config_file_ = std::string(nnie_config_path);
  }
  if (AdjustFormatAndWeight(func_graph, false) != RET_OK) {
    MS_LOG(ERROR) << "adjust format and weight failed.";
    return false;
  }

  // prepare graph for NNIE mapper
  if (GetWKData(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "get wk data failed.";
    return false;
  }

  if (PrepareGraph(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "prepare graph failed";
    return false;
  }

  if (ModifyGraphInputs(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "modify graph inputs failed";
    return false;
  }
  if (AdjustFormatAndWeight(func_graph, true) != RET_OK) {
    MS_LOG(ERROR) << "reset graph failed.";
    return false;
  }
  return true;
}

REG_PASS(POSITION_BEGIN, NniePass)
}  // namespace opt
}  // namespace mindspore
