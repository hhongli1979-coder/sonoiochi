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

#include "common/insert_transpose.h"
#include <set>
#include "common/format_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
namespace {
const std::vector<int> NH2NC = {0, 3, 1, 2};
const std::vector<int> NC2NH = {0, 2, 3, 1};
}  // namespace

void InsertTranspose::GetTransNodeFormatType(const CNodePtr &cnode, nnie::TransTypePair *trans_info) {
  MS_ASSERT(cnode != nullptr);
  auto prim_node = cnode->input(0);
  auto prim = GetValueNode<PrimitivePtr>(prim_node);
  MS_ASSERT(prim != nullptr);
  auto &specify_ops = nnie::GetAssignedFormatOpSet();
  if (specify_ops.find(prim->name()) != specify_ops.end()) {
    trans_info->pre_ = nnie::kNCHW2NHWC;
    trans_info->post_ = nnie::kNHWC2NCHW;
  }
}

AnfNodePtr InsertTranspose::GenNewInputWithoutShape(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                                                    const std::vector<int> &perm, bool before, size_t index) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  AnfNodePtr trans_input_node = before ? cnode->input(index) : cnode;
  std::string trans_name = before ? cnode->fullname_with_scope() + "_pre_" + std::to_string(index - 1)
                                  : cnode->fullname_with_scope() + "_post_" + std::to_string(index);
  auto trans_cnode = nnie::GenTransposeNode(func_graph, trans_input_node, perm, trans_name);
  auto input_abstract = nnie::GetCNodeInputAbstract(trans_cnode, 1);
  if (input_abstract == nullptr) {
    MS_LOG(ERROR) << "obtain input abstract failed.";
    return nullptr;
  }
  trans_cnode->set_abstract(input_abstract->Clone());
  auto abstract = trans_cnode->abstract();
  ShapeVector shape;
  abstract->set_shape(std::make_shared<abstract::Shape>(shape));
  auto new_input_prim = GetValueNode<PrimitivePtr>(trans_cnode->input(0));
  if (perm == NC2NH) {
    new_input_prim->AddAttr(ops::kFormat, MakeValue<int64_t>(NCHW));
  } else if (perm == NH2NC) {
    new_input_prim->AddAttr(ops::kFormat, MakeValue<int64_t>(NHWC));
  }
  return trans_cnode;
}

STATUS InsertTranspose::GenNewInput(const FuncGraphPtr &func_graph, const CNodePtr &cnode, std::vector<int> perm,
                                    bool before, size_t index) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  AnfNodePtr new_input = nullptr;

  new_input = GenNewInputWithoutShape(func_graph, cnode, perm, before, index);
  if (new_input == nullptr) {
    MS_LOG(ERROR) << "generate a transpose node failed.";
    return lite::RET_ERROR;
  }
  if (new_input == cnode->input(index) || new_input == cnode) {
    return lite::RET_OK;
  }
  auto manager = func_graph->manager();
  if (manager == nullptr) {
    manager = Manage(func_graph, true);
  }
  MS_ASSERT(manager != nullptr);
  auto tr = manager->Transact();
  if (before) {
    tr.SetEdge(cnode, index, new_input);
    tr.Commit();
  } else {
    func_graph->manager()->Replace(cnode, new_input);
  }
  return lite::RET_OK;
}

STATUS InsertTranspose::InsertPreTransNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                                           const std::vector<int> &perm) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  auto prim_node = cnode->input(0);
  auto prim = GetValueNode<PrimitivePtr>(prim_node);
  MS_ASSERT(prim != nullptr);
  auto &specify_ops = nnie::GetAssignedFormatOpSet();
  if (specify_ops.find(prim->name()) == specify_ops.end()) {
    MS_LOG(ERROR) << "p don't meet nhwc condition.";
    return lite::RET_ERROR;
  }
  if (GenNewInput(func_graph, cnode, perm, true, 1) != lite::RET_OK) {
    MS_LOG(ERROR) << "generate a transpose node failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

STATUS InsertTranspose::InsertPostTransNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                                            const std::vector<int> &perm) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  if (!cnode->abstract()->isa<abstract::AbstractTuple>()) {
    if (GenNewInput(func_graph, cnode, perm, false) != lite::RET_OK) {
      MS_LOG(ERROR) << "generate a new input failed.";
      return lite::RET_ERROR;
    }
  } else {
    auto node_users = func_graph->manager()->node_users()[cnode];
    for (auto &node_user : node_users) {
      auto post_node = node_user.first;
      if (!nnie::CheckPrimitiveType(post_node, prim::kPrimTupleGetItem)) {
        MS_LOG(ERROR) << "post node is invalid.";
        return lite::RET_ERROR;
      }
      if (func_graph->manager()->node_users()[post_node].empty()) {
        continue;
      }
      auto post_cnode = post_node->cast<CNodePtr>();
      if (GenNewInput(func_graph, post_cnode, perm, false) != lite::RET_OK) {
        MS_LOG(ERROR) << "generate a new input failed.";
        return lite::RET_ERROR;
      }
    }
  }
  return lite::RET_OK;
}

STATUS InsertTranspose::HandleGraphInput(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  for (size_t i = 1; i < cnode->size(); ++i) {
    auto node = cnode->input(i);
    if (!utils::isa<ParameterPtr>(node)) {
      continue;
    }
    auto param_node = node->cast<ParameterPtr>();
    if (param_node->has_default()) {
      continue;
    }
    auto abstract_base = param_node->abstract();
    if (abstract_base == nullptr) {
      MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << param_node->name();
      return lite::RET_ERROR;
    }
    if (!utils::isa<abstract::AbstractTensorPtr>(abstract_base)) {
      MS_LOG(ERROR) << "Abstract of parameter should be anstract tensor, " << param_node->name();
      return lite::RET_ERROR;
    }
    auto abstract_tensor = utils::cast<abstract::AbstractTensorPtr>(abstract_base);
    if (!utils::isa<abstract::ShapePtr>(abstract_tensor->BuildShape())) {
      MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << param_node->name();
      return lite::RET_ERROR;
    }
    auto shape_vector = utils::cast<abstract::ShapePtr>(abstract_tensor->BuildShape())->shape();
    if (shape_vector.size() != 4) {
      continue;
    }
    auto trans_cnode =
      nnie::GenTransposeNode(func_graph, param_node, NH2NC, param_node->fullname_with_scope() + "_pre_" + "nh2nc");
    trans_cnode->set_abstract(abstract_base->Clone());
    std::vector<int64_t> new_dims = {shape_vector[0], shape_vector[2], shape_vector[3], shape_vector[1]};
    abstract_tensor->set_shape(std::make_shared<abstract::Shape>(new_dims));
    auto new_input_prim = GetValueNode<PrimitivePtr>(trans_cnode->cast<CNodePtr>()->input(0));
    new_input_prim->AddAttr(ops::kFormat, MakeValue<int64_t>(NHWC));
    if (trans_cnode == nullptr) {
      MS_LOG(ERROR) << "generate a transpose node failed.";
      return lite::RET_ERROR;
    }
    func_graph->manager()->Replace(param_node, trans_cnode);
  }
  return lite::RET_OK;
}

STATUS InsertTranspose::HandleGraphNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  nnie::TransTypePair trans_info;
  GetTransNodeFormatType(cnode, &trans_info);
  if (trans_info.pre_ == nnie::kNONE || trans_info.post_ == nnie::kNONE) {
    return lite::RET_NO_CHANGE;
  }
  auto before_perm = trans_info.pre_ == nnie::kNHWC2NCHW ? NH2NC : NC2NH;
  auto after_perm = trans_info.post_ == nnie::kNCHW2NHWC ? NC2NH : NH2NC;
  if (InsertPreTransNode(func_graph, cnode, before_perm) != lite::RET_OK) {
    MS_LOG(ERROR) << "insert pre node failed." << cnode->fullname_with_scope();
    return lite::RET_ERROR;
  }
  if (nnie::CheckPrimitiveType(cnode, prim::kPrimAdam) || nnie::CheckPrimitiveType(cnode, prim::kPrimSGD)) {
    return lite::RET_OK;
  }
  if (InsertPostTransNode(func_graph, cnode, after_perm) != lite::RET_OK) {
    MS_LOG(ERROR) << "insert post node failed." << cnode->fullname_with_scope();
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

bool InsertTranspose::BasicProcess(const FuncGraphPtr &func_graph, bool main_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return false;
  }
  auto node_list = TopoSort(func_graph->get_return());
  int status;
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (nnie::IsSpecialType(cnode)) {
      continue;
    }
    if (main_graph) {
      status = HandleGraphInput(func_graph, cnode);
      if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
        return false;
      }
    }
    if (nnie::CheckPrimitiveType(node, prim::kPrimIf) || nnie::CheckPrimitiveType(node, prim::kPrimWhile)) {
      auto sub_func_graph = GetValueNode<FuncGraphPtr>(cnode->input(1));
      if (sub_func_graph == nullptr) {
        MS_LOG(ERROR) << "sub graph is nullptr.";
        return false;
      }
      (void)BasicProcess(sub_func_graph, false);
      sub_func_graph = GetValueNode<FuncGraphPtr>(cnode->input(2));
      if (sub_func_graph == nullptr) {
        MS_LOG(ERROR) << "sub graph is nullptr.";
        return false;
      }
      (void)BasicProcess(sub_func_graph, false);
      continue;
    }
    status = HandleGraphNode(func_graph, cnode);
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      return false;
    }
  }
  return true;
}

bool InsertTranspose::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    auto prim = GetValueNode<PrimitivePtr>(node);
    if (prim == nullptr) {
      continue;
    }
  }
  if (!BasicProcess(func_graph, true)) {
    MS_LOG(ERROR) << "run framework transpose unify failed.";
    return false;
  }
  return true;
}
}  // namespace lite
}  // namespace mindspore
