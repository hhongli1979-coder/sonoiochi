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

#include "tools/converter/nnie/nnie_pass.h"
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <utility>
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/checker/links_checker.h"
#include "tools/converter/nnie/nnie_inplace_fusion_pass.h"
#include "tools/converter/nnie/utils.h"
#include "tools/converter/nnie/mindir_to_wk_pass.h"
#include "ops/custom.h"
#include "ops/tuple_get_item.h"
#include "tools/converter/nnie/nnie_segdata_gener.h"

// for sample model
std::map<std::string, std::vector<int64_t>> node_output_shape = {{"conv1", {1, 96, 111, 111}},  // NCHW
                                                                 {"relu1", {1, 96, 111, 111}},
                                                                 {"pool1", {1, 96, 55, 55}},
                                                                 {"conv2", {1, 1, 55, 55}}};

// for lenet model
// std::map<std::string, std::vector<int64_t>> node_output_shape = {
//  {"conv1", {1, 20, 24, 24}}, {"pool1", {1, 20, 12, 12}}, {"conv2", {1, 50, 8, 8}}, {"pool2", {1, 50, 4, 4}},
//  {"ip1", {1, 500}},          {"relu1", {1, 500}},        {"ip2", {1, 10}},         {"prob", {1, 10}}};

namespace mindspore {
namespace opt {
SubgraphC::SubgraphC(int32_t id, bool flag, const AnfNodePtrList &nodes) {
  id_ = id;
  flag_ = flag;
  for (auto &node : nodes) {
    nodes_.push_back(node);
  }
  custom_ = nullptr;
  inputs_.clear();
  outputs_.clear();
  outputs_dims_.clear();
}

SubgraphC::~SubgraphC() {
  custom_ = nullptr;
  nodes_.clear();
  inputs_.clear();
  outputs_.clear();
  outputs_dims_.clear();
}

namespace {
bool GetBoolAttr(const AnfNodePtr &node, const std::string &attr_name) {
  auto cnode = node->cast<CNodePtr>();
  auto primitive_c = GetValueNode<PrimitiveCPtr>(cnode->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr:" << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  std::string op_type_name;
  if (lite::GetPrimitiveType(cnode, &op_type_name) != RET_OK) {
    MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  auto value_ptr = primitive_c->GetAttr(attr_name);
  if (value_ptr == nullptr) {
    MS_LOG(ERROR) << "There is no attr named " << attr_name << " for node " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  return GetValue<bool>(value_ptr);
}
}  // namespace

STATUS NniePass::MarkNodes(const FuncGraphPtr &func_graph) {
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      continue;
    }
    auto primitive_c = GetValueNode<PrimitiveCPtr>(cnode->input(0));
    if (primitive_c == nullptr) {
      MS_LOG(ERROR) << "primitive is nullptr:" << cnode->fullname_with_scope();
      return RET_ERROR;
    }

    std::string op_type_name;
    if (lite::GetPrimitiveType(cnode, &op_type_name) != RET_OK) {
      MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode->fullname_with_scope();
      return RET_ERROR;
    }

    // mark nodes
    bool is_supported;
    if (op_type_name == "Return") {
      is_supported = false;
    } else {
      auto op_checker = lite::OpCheckerRegistry::GetInstance()->GetOpChecker(op_type_name);
      if (op_checker == nullptr) {
        MS_LOG(ERROR) << "op checker is unsupported:" << op_type_name;
        return RET_ERROR;
      }
      is_supported = op_checker->Check(cnode);  // TODO(liuyu): only for NCHW
    }
    primitive_c->AddAttr("nnie_supported_node", MakeValue(is_supported));

    // mark links
    auto front_cnode = cnode->input(1)->cast<CNodePtr>();
    if (front_cnode == nullptr) {
      primitive_c->AddAttr("nnie_supported_link", MakeValue(true));  // for graph inputs
      continue;
    }
    std::string front_prim_type;
    if (lite::GetPrimitiveType(front_cnode, &front_prim_type) != RET_OK) {
      MS_LOG(ERROR) << "get cnode primitive type failed:" << front_cnode->fullname_with_scope();
      return RET_ERROR;
    }

    is_supported = lite::CheckLinks(front_prim_type, op_type_name);
    primitive_c->AddAttr("nnie_supported_link", MakeValue(is_supported));
  }
  return RET_OK;
}

AnfNodePtrList NniePass::GetSubgraphNodes(const AnfNodePtrList &cnode_list, int32_t left_id, int32_t right_id,
                                          int graph_count) {
  AnfNodePtrList nodes;
  for (size_t i = left_id; i < right_id; i++) {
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
      auto f = GetBoolAttr(cnode_list[i], "nnie_supported_node");
      std::string next_op_type_name;
      if (lite::GetPrimitiveType(cnode_list[i + 1], &next_op_type_name) != RET_OK) {
        MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode_list[i]->fullname_with_scope();
        return RET_ERROR;
      }
      if (f != GetBoolAttr(cnode_list[i + 1], "nnie_supported_node") ||
          (f && !GetBoolAttr(cnode_list[i], "nnie_supported_link")) || next_op_type_name == "Return") {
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
    auto subgraph = SubgraphC(j, flags[j], nodes);
    subgraphs_.push_back(subgraph);
  }
  return RET_OK;
}

STATUS NniePass::FindSubgraphIONodes() {
  for (auto &subgraph : subgraphs_) {
    auto inputs = &subgraph.inputs_;
    auto nodes = subgraph.nodes_;
    for (auto &node : nodes) {
      auto cnode = node->cast<CNodePtr>();
      if (cnode != nullptr) {
        auto front_node = cnode->input(1);
        if (std::find(nodes.begin(), nodes.end(), front_node) == nodes.end() &&
            std::find(inputs->begin(), inputs->end(), node) == inputs->end()) {
          inputs->push_back(front_node);
        }
      } else {
        auto param = node->cast<ParameterPtr>();
        if (param != nullptr && !param->has_default()) {
          MS_LOG(INFO) << "This is graph input.";
          inputs->push_back(node);
        }
      }
    }
  }
  for (auto &subgraph : subgraphs_) {
    auto inputs = subgraph.inputs_;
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
      if (input_graph_id > subgraphs_.size()) {
        MS_LOG(ERROR) << "Error input_graph_id:" << input_graph_id;
        return RET_ERROR;
      }
      subgraphs_[input_graph_id].outputs_.push_back(input);
    }
  }
  return RET_OK;
}

STATUS NniePass::CreateCustomNode(const FuncGraphPtr &func_graph) {
  int32_t count = 0;
  for (auto &subgraph : subgraphs_) {
    std::vector<std::string> seg_node_in;
    // get shape of outputs
    for (auto &output : subgraph.outputs_) {
      auto output_cnode = output->cast<CNodePtr>();
      if (output_cnode == nullptr) {
        MS_LOG(ERROR) << "output node should be CNode";
        return RET_ERROR;
      }
      auto dims = node_output_shape[output_cnode->fullname_with_scope()];  // TODO(liuyu): only for tmp
      subgraph.outputs_dims_.push_back(dims);
      if (!subgraph.flag_) {
        seg_node_in.push_back(output_cnode->fullname_with_scope());
      }
    }
    if (!subgraph.flag_ && !seg_node_in.empty()) {
      this->custom_names_.push_back(seg_node_in);
    }
    // set prim attributes
    auto prim = std::make_unique<mindspore::ops::Custom>();
    if (prim == nullptr) {
      MS_LOG(ERROR) << "new op failed";
      return RET_ERROR;
    }

    // set op inputs
    auto new_cnode = func_graph->NewCNode(std::shared_ptr<ops::PrimitiveC>(prim.release()), subgraph.inputs_);
    if (new_cnode == nullptr) {
      MS_LOG(ERROR) << "new cnode error";
      return RET_ERROR;
    }
    new_cnode->set_fullname_with_scope("Custom-" + std::to_string(count));

    // build op outputs
    if (subgraph.outputs_.size() == 1) {
      new_cnode->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, subgraph.outputs_dims_[0]));
    } else {
      AbstractBasePtrList abstract_list;
      int idx = 0;
      for (size_t j = 0; j < subgraph.outputs_.size(); j++) {
        abstract_list.emplace_back(std::make_shared<abstract::AbstractTensor>(kFloat32, subgraph.outputs_dims_[j]));

        auto tuple_get_item_prim_ptr = std::make_shared<ops::TupleGetItem>();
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
        get_item_cnode->set_fullname_with_scope(new_cnode->fullname_with_scope() + "_getitem_" + std::to_string(idx));
        idx++;
      }
      new_cnode->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));
    }
    subgraph.custom_ = new_cnode;
    count++;
  }
  return RET_OK;
}

STATUS NniePass::GenerCustomOutput(const FuncGraphPtr &func_graph,
                                   const std::vector<std::vector<std::string>> &custom_names) {
  if (custom_names.size() > 0) {
    if (GenerateCustomLayerOutputData(func_graph, custom_names, &this->config_file_, this->config_) != RET_OK) {
      MS_LOG(ERROR) << "Generate CustomLayer OutputData failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS NniePass::SetCustomAttr(const FuncGraphPtr &func_graph) {
  int32_t count = 0;
  for (auto &subgraph : subgraphs_) {
    auto custom_node = subgraph.custom_;
    if (custom_node == nullptr) {
      continue;
    }
    auto custom_cnode = custom_node->cast<CNodePtr>();
    if (custom_cnode == nullptr) {
      MS_LOG(ERROR) << "custom cnode is nullptr";
    }
    auto prim = GetValueNode<PrimitivePtr>(custom_cnode->input(0));
    if (prim == nullptr) {
      MS_LOG(ERROR) << "get primitive failed.";
      return RET_ERROR;
    }
    auto custom_prim = utils::cast<std::shared_ptr<mindspore::ops::Custom>>(prim);

    std::map<std::string, std::vector<uint8_t>> custom_attrs;
    // add "output_dims" attr
    std::string dims_attr_value_str;
    for (auto &item : subgraph.outputs_dims_) {
      dims_attr_value_str += std::to_string(item.size()) + ",";
      for (auto &v : item) {
        dims_attr_value_str += std::to_string(v) + ",";
      }
    }
    std::vector<uint8_t> dims_attr_value(dims_attr_value_str.begin(), dims_attr_value_str.end());
    custom_attrs["outputs_shape"] = dims_attr_value;

    if (subgraph.flag_) {
      std::string type = "NNIE";
      prim->set_attr(ops::kType, MakeValue(type));

      // add "id" attribute
      auto id_attr_value_str = std::to_string(count);
      std::vector<uint8_t> id_attr_value(id_attr_value_str.begin(), id_attr_value_str.end());
      custom_attrs["id"] = id_attr_value;
    }
    custom_prim->set_attr(custom_attrs);
    count++;
  }
  return RET_OK;
}

STATUS NniePass::ReplaceSubgraphWithCustom(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                           bool flag) {
  for (auto &subgraph : subgraphs_) {
    auto nodes = subgraph.nodes_;
    for (auto &node : nodes) {
      auto cnode = node->cast<CNodePtr>();
      if (cnode == nullptr) {
        continue;
      }

      auto front_node = cnode->input(1);
      if (std::find(nodes.begin(), nodes.end(), front_node) != nodes.end()) {
        continue;
      }
      auto front_cnode = front_node->cast<CNodePtr>();
      if (front_cnode != nullptr) {
        auto iter = node_subgraph_map_.find(front_cnode);
        if (iter == node_subgraph_map_.end()) {
          MS_LOG(ERROR) << "There is no node in node_subgraph_map_:" << front_cnode->fullname_with_scope();
          return RET_ERROR;
        }
        auto front_graph = subgraphs_[iter->second];
        if (front_graph.custom_ != nullptr && front_graph.flag_ == flag) {
          if (!manager->Replace(cnode->input(1), front_graph.custom_)) {
            MS_LOG(ERROR) << "replace front Custom op failed";
            return lite::RET_ERROR;
          }
          cnode_map_.insert(make_pair(cnode, front_node));
        }
      }
    }
  }
  return RET_OK;
}

STATUS NniePass::RestoreGraphsFromWk(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager) {
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      continue;
    }

    auto front_cnode = cnode->input(1)->cast<CNodePtr>();
    if (front_cnode == nullptr) {
      continue;
    }
    auto front_primitive_c = GetValueNode<PrimitiveCPtr>(front_cnode->input(0));
    if (front_primitive_c == nullptr) {
      MS_LOG(ERROR) << "front_primitive_c is nullptr:" << front_cnode->fullname_with_scope();
      return RET_ERROR;
    }

    std::string front_op_type_name;
    if (lite::GetPrimitiveType(front_cnode, &front_op_type_name) != RET_OK) {
      MS_LOG(ERROR) << "get cnode primitive type failed:" << front_cnode->fullname_with_scope();
      return RET_ERROR;
    }

    if (front_op_type_name == "Custom") {
      auto iter = cnode_map_.find(cnode);
      if (iter == cnode_map_.end()) {
        MS_LOG(ERROR) << "There is no node in node_subgraph_map_:" << cnode->fullname_with_scope();
        return RET_ERROR;
      }
      if (!manager->Replace(cnode->input(1), iter->second)) {
        MS_LOG(ERROR) << "restore node from front Custom failed";
        return lite::RET_ERROR;
      }
    }
  }
  cnode_map_.clear();
  return RET_OK;
}

STATUS NniePass::CreateWKTensor(const FuncGraphPtr &func_graph, const std::shared_ptr<std::vector<char>> &data) {
  if (data->empty()) {
    MS_LOG(ERROR) << "wk data is empty";
    return RET_ERROR;
  }
  wk_parameter_ = func_graph->add_parameter();
  wk_parameter_->set_name("NNIE_wk_data");

  auto type_ptr = TypeIdToType(kNumberTypeUInt8);
  ShapeVector shape_vector = {static_cast<int64_t>(data->size())};
  auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector);
  wk_parameter_->set_abstract(abstract_tensor);

  ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
  param_value->set_tensor_shape({static_cast<int32_t>(data->size())});
  param_value->set_tensor_type(kNumberTypeUInt8);
  auto tensor_data = new (std::nothrow) uint8_t[data->size()];
  if (tensor_data == nullptr) {
    MS_LOG(ERROR) << "new uint8_t[] failed.";
    return RET_ERROR;
  }
  if (memcpy_s(tensor_data, data->size(), reinterpret_cast<const void *>(data->data()), data->size()) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    delete[] tensor_data;
    return RET_ERROR;
  }
  param_value->SetTensorData(tensor_data, data->size());
  wk_parameter_->set_default_param(param_value);
  return RET_OK;
}

STATUS NniePass::GetWKData(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager) {
  if (ReplaceSubgraphWithCustom(func_graph, manager, false)) {
    MS_LOG(ERROR) << "replace subgraph with custom node for wk failed";
    return RET_ERROR;
  }

  auto inplace_fusion_pass = std::make_shared<opt::NnieInplaceFusionPass>();
  if (!inplace_fusion_pass->Run(func_graph)) {
    MS_LOG(ERROR) << "mindir to wk failed";
    return RET_ERROR;
  }

  auto mindir_to_wk_pass = std::make_shared<opt::MindirToWkPass>();
  mindir_to_wk_pass->SetConfigFile(this->config_file_);

  if (!mindir_to_wk_pass->Run(func_graph)) {
    MS_LOG(ERROR) << "mindir to wk failed";
    return RET_ERROR;
  }

  auto wk_names = lite::GetStrFromWkConfigFile(this->config_file_, "instruction_name");
  std::string wk_file;
  if (wk_names.empty()) {
    wk_file = "inst.wk";
  } else {
    wk_file = wk_names[0];
  }
  std::shared_ptr<std::vector<char>> wk_data = lite::ReadWkFile(wk_file);
  if (wk_data == nullptr || wk_data->empty()) {
    MS_LOG(ERROR) << "read wk file failed";
    return RET_ERROR;
  }

  if (CreateWKTensor(func_graph, wk_data) != RET_OK) {
    MS_LOG(ERROR) << "add wk data failed";
    return RET_ERROR;
  }

  if (RestoreGraphsFromWk(func_graph, manager)) {
    MS_LOG(ERROR) << "restore funcgraph from wk failed";
    return RET_ERROR;
  }

  return RET_OK;
}

STATUS NniePass::AddWKDataToCustomNode() {
  for (auto &subgraph : subgraphs_) {
    if (subgraph.flag_) {
      auto custom_node = subgraph.custom_;
      if (custom_node == nullptr) {
        MS_LOG(ERROR) << "get subgraph custom node failed";
        return false;
      }
      auto custom_cnode = custom_node->cast<CNodePtr>();
      if (custom_cnode == nullptr) {
        MS_LOG(ERROR) << "custom node should be a cnode";
        return false;
      }

      custom_cnode->add_input(wk_parameter_);
    }
  }
  return RET_OK;
}

STATUS NniePass::ModifyGraphInputs(const FuncGraphPtr &func_graph) {
  auto image_type = lite::GetStrFromWkConfigFile(this->config_file_, "image_type");
  if (image_type[0].empty()) {
    MS_LOG(ERROR) << "get image type failed";
    return RET_ERROR;
  } else if (image_type[0] != std::to_string(SVP_BLOB_TYPE_S32) && image_type[0] != std::to_string(SVP_BLOB_TYPE_U8) &&
             image_type[0] != std::to_string(SVP_BLOB_TYPE_YUV420SP) &&
             image_type[0] != std::to_string(SVP_BLOB_TYPE_YUV422SP)) {
    MS_LOG(ERROR) << "error image_type:" << image_type[0];
    return RET_ERROR;
  }

  if (image_type[0] == std::to_string(SVP_BLOB_TYPE_S32)) {
    return RET_OK;
  }
  for (auto &subgraph : subgraphs_) {
    if (subgraph.flag_) {
      for (auto &input : subgraph.inputs_) {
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

bool NniePass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return false;
  }

  if (MarkNodes(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "mark graph nodes failed";
    return false;
  }

  if (SplitSubgraphs(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "split subgraphs failed";
    return false;
  }

  if (FindSubgraphIONodes() != RET_OK) {
    MS_LOG(ERROR) << "find subgraph IO nodes failed";
    return false;
  }

  if (CreateCustomNode(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "create custom node for subgrah failed";
    return false;
  }

  if (SetCustomAttr(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "set custom failed";
    return false;
  }

  if (GenerCustomOutput(func_graph, this->custom_names_) != RET_OK) {
    MS_LOG(ERROR) << "create custom node for subgrah failed";
    return false;
  }

  if (GetWKData(func_graph, manager) != RET_OK) {
    MS_LOG(ERROR) << "generate and get WK data failed";
    return false;
  }

  if (AddWKDataToCustomNode() != RET_OK) {
    MS_LOG(ERROR) << "add wk data to custom node failed";
    return false;
  }

  if (ReplaceSubgraphWithCustom(func_graph, manager, true) != RET_OK) {
    MS_LOG(ERROR) << "replace subgraph with custom node failed";
    return false;
  }

  if (ModifyGraphInputs(func_graph) != RET_OK) {
    MS_LOG(ERROR) << "modify graph inputs failed";
    return false;
  }

  return true;
}

}  // namespace opt
}  // namespace mindspore
