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
#include "parser/parser_utils.h"
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include <string>
#include "parser/inputs_adjust.h"
#include "common/data_transpose_utils.h"
#include "common/utils.h"
#include "ops/transpose.h"

namespace mindspore::lite {
namespace {
bool IsWeightNodeSensitive(const AnfNodePtr &node) {
  return nnie::CheckPrimitiveType(node, prim::kPrimConv2DFusion) ||
         nnie::CheckPrimitiveType(node, prim::kPrimConv2dTransposeFusion) ||
         nnie::CheckPrimitiveType(node, prim::kPrimApplyMomentum) || nnie::CheckPrimitiveType(node, prim::kPrimSGD) ||
         nnie::CheckPrimitiveType(node, prim::kPrimAdam);
}

int GetTransposePerm(mindspore::Format src_format, mindspore::Format dst_format, std::vector<int> *perm) {
  MS_ASSERT(perm != nullptr);
  auto src_format_str = nnie::FormatEnumToString(src_format);
  auto dst_format_str = nnie::FormatEnumToString(dst_format);
  if (src_format_str.empty() || dst_format_str.empty() || src_format_str.size() != dst_format_str.size()) {
    MS_LOG(ERROR) << "src_format or dst_format is error.";
    return lite::RET_ERROR;
  }
  for (size_t i = 0; i < src_format_str.size(); ++i) {
    auto pos = src_format_str.find(dst_format_str[i]);
    if (pos == std::string::npos) {
      MS_LOG(ERROR) << "src_format and dst_format don't match.";
      return lite::RET_ERROR;
    }
    perm->push_back(static_cast<int>(pos));
  }
  return lite::RET_OK;
}

int GetTransposePermSharing(mindspore::Format src_format, mindspore::Format dst_format, std::vector<int> *perm) {
  MS_ASSERT(perm != nullptr);
  auto src_format_str = nnie::FormatEnumToString(src_format);
  auto dst_format_str = nnie::FormatEnumToString(dst_format);
  if (src_format_str.empty() || dst_format_str.empty() || src_format_str.size() != dst_format_str.size()) {
    MS_LOG(ERROR) << "src_format or dst_format is error.";
    return lite::RET_ERROR;
  }
  for (size_t i = 0; i < src_format_str.size(); ++i) {
    auto pos = dst_format_str.find(src_format_str[i]);
    if (pos == std::string::npos) {
      MS_LOG(ERROR) << "src_format and dst_format don't match.";
      return lite::RET_ERROR;
    }
    perm->push_back(static_cast<int>(pos));
  }
  return lite::RET_OK;
}

int UnifyVariableConvWeight(const FuncGraphPtr &graph, const AnfNodePtr &weight_node, mindspore::Format src_format,
                            mindspore::Format dst_format, std::set<AnfNodePtr> *has_visited) {
  MS_ASSERT(graph != nullptr && weight_node != nullptr && has_visited != nullptr);
  if (src_format == dst_format) {
    return lite::RET_OK;
  }
  std::vector<int> perm;
  auto status = GetTransposePerm(src_format, dst_format, &perm);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "get perm failed.";
    return status;
  }
  auto manager = Manage(graph);
  MS_ASSERT(manager != nullptr);
  CNodePtr trans_cnode = nullptr;
  auto weight_node_users = manager->node_users()[weight_node];
  for (auto &weight_node_user : weight_node_users) {
    auto post_node = weight_node_user.first;
    if (!utils::isa<CNodePtr>(post_node)) {
      MS_LOG(ERROR) << "post node is invalid.";
      return RET_ERROR;
    }
    if (!IsWeightNodeSensitive(post_node)) {
      continue;
    }
    has_visited->insert(post_node);
    if (trans_cnode == nullptr) {
      trans_cnode = nnie::GenTransposeNode(graph, weight_node, perm, weight_node->fullname_with_scope() + "_post_perm");
      MS_ASSERT(trans_cnode != nullptr);
      auto abstract = weight_node->abstract();
      ShapeVector shape;
      if (abstract != nullptr) {
        ShapeVector weight_shape;
        if (nnie::FetchShapeFromAbstract(abstract, &weight_shape) != RET_OK) {
          MS_LOG(ERROR) << "fetch shape from abstract failed.";
          return RET_ERROR;
        }
        if (!weight_shape.empty()) {
          if (weight_shape.size() != nnie::kInputSizeFour) {
            MS_LOG(ERROR) << "conv weight shape is invalid, which is not 4D, now is " << weight_shape.size();
            return RET_ERROR;
          }
          std::transform(perm.begin(), perm.end(), std::back_inserter(shape),
                         [&weight_shape](const int index) { return weight_shape[index]; });
        }
        abstract = abstract->Clone();
      } else {
        abstract = nnie::CreateTensorAbstract(shape, TypeId::kNumberTypeFloat32);
        MS_ASSERT(abstract != nullptr);
      }
      abstract->set_shape(std::make_shared<abstract::Shape>(shape));
      trans_cnode->set_abstract(abstract);
    }
    auto post_cnode = post_node->cast<CNodePtr>();
    auto tr = manager->Transact();
    tr.SetEdge(post_cnode, weight_node_user.second, trans_cnode);
    tr.Commit();
  }
  return RET_OK;
}

int HandleConstConvWeightShared(const FuncGraphPtr &graph, const AnfNodePtr &weight_node, mindspore::Format src_format,
                                mindspore::Format dst_format, std::set<AnfNodePtr> *has_visited) {
  MS_ASSERT(graph != nullptr && weight_node != nullptr && has_visited != nullptr);
  if (src_format == dst_format) {
    return RET_OK;
  }
  std::vector<int> perm;
  auto status = GetTransposePermSharing(src_format, dst_format, &perm);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "get perm failed.";
    return status;
  }
  auto manager = Manage(graph);
  MS_ASSERT(manager != nullptr);
  CNodePtr trans_cnode = nullptr;
  auto weight_node_users = manager->node_users()[weight_node];
  for (auto &weight_node_user : weight_node_users) {
    auto post_node = weight_node_user.first;
    if (!utils::isa<CNodePtr>(post_node)) {
      MS_LOG(ERROR) << "post node is invalid.";
      return RET_ERROR;
    }
    if (IsWeightNodeSensitive(post_node)) {
      has_visited->insert(post_node);
      continue;
    }
    if (trans_cnode == nullptr) {
      trans_cnode = nnie::GenTransposeNode(graph, weight_node, perm, weight_node->fullname_with_scope() + "_post_perm");
      MS_ASSERT(trans_cnode != nullptr);
      auto prim = GetValueNode<PrimitivePtr>(trans_cnode->input(0));
      MS_ASSERT(prim != nullptr);
      prim->AddAttr(ops::kFormat, MakeValue<int64_t>(dst_format));
      auto weight_value = nnie::GetTensorInfo(weight_node);
      MS_ASSERT(weight_value != nullptr);
      auto weight_shape = weight_value->shape();
      ShapeVector shape;
      if (!weight_shape.empty()) {
        if (weight_shape.size() != nnie::kInputSizeFour) {
          MS_LOG(ERROR) << "conv weight shape is invalid, which is not 4D, now is " << weight_shape.size();
          return RET_ERROR;
        }
        std::transform(perm.begin(), perm.end(), std::back_inserter(shape),
                       [&weight_shape](const int index) { return weight_shape[index]; });
      }
      auto abstract = weight_node->abstract();
      MS_ASSERT(abstract != nullptr);
      abstract = abstract->Clone();
      abstract->set_shape(std::make_shared<abstract::Shape>(shape));
      trans_cnode->set_abstract(abstract);
    }
    auto post_cnode = post_node->cast<CNodePtr>();
    auto tr = manager->Transact();
    tr.SetEdge(post_cnode, weight_node_user.second, trans_cnode);
    tr.Commit();
  }
  return RET_OK;
}

int UnifyConstConvWeight(const FuncGraphPtr &graph, const AnfNodePtr &weight_node, mindspore::Format src_format,
                         mindspore::Format dst_format, std::set<AnfNodePtr> *has_visited) {
  MS_ASSERT(graph != nullptr && weight_node != nullptr && has_visited != nullptr);
  if (src_format == dst_format) {
    return lite::RET_OK;
  }
  auto weight_value = nnie::GetTensorInfo(weight_node);
  if (weight_value == nullptr) {
    MS_LOG(ERROR) << "conv weight is non-const.";
    return RET_ERROR;
  }
  auto status = nnie::TransFilterFormat(weight_value, src_format, dst_format);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "TransFilter " << nnie::FormatEnumToString(src_format) << "To"
                  << nnie::FormatEnumToString(dst_format) << " failed, node : " << weight_node->fullname_with_scope();
    return RET_ERROR;
  }
  auto type_id = static_cast<TypeId>(weight_value->data_type());
  auto shape = weight_value->shape();
  auto abstract = nnie::CreateTensorAbstract(shape, type_id);
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "Create tensor abstarct failed";
    return RET_ERROR;
  }
  weight_node->set_abstract(abstract);
  if (HandleConstConvWeightShared(graph, weight_node, src_format, dst_format, has_visited) != RET_OK) {
    MS_LOG(ERROR) << "handle const conv weight-shared failed, node name is " << weight_node->fullname_with_scope();
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

void GetAllFuncGraph(const FuncGraphPtr &func_graph, std::set<FuncGraphPtr> *all_func_graphs) {
  MS_ASSERT(func_graph != nullptr && all_func_graphs != nullptr);
  if (all_func_graphs->find(func_graph) == all_func_graphs->end()) {
    all_func_graphs->insert(func_graph);
  } else {
    return;
  }

  auto nodes = func_graph->nodes();
  for (auto &node : nodes) {
    if (IsValueNode<FuncGraph>(node)) {
      auto new_fg = (node->cast<ValueNodePtr>()->value())->cast<FuncGraphPtr>();
      GetAllFuncGraph(new_fg, all_func_graphs);
    }
    if (utils::isa<CNodePtr>(node)) {
      auto cnode = node->cast<CNodePtr>();
      for (auto &input : cnode->inputs()) {
        if (input->isa<ValueNode>()) {
          if (IsValueNode<FuncGraph>(input)) {
            auto new_fg = (input->cast<ValueNodePtr>()->value())->cast<FuncGraphPtr>();
            GetAllFuncGraph(new_fg, all_func_graphs);
          }
        }
      }
    }
  }
}

int PostAdjust(const std::set<FuncGraphPtr> &all_func_graphs) {
  for (auto func_graph : all_func_graphs) {
    auto adjust_input = std::make_shared<InputAdjust>();
    if (!adjust_input->Run(func_graph)) {
      MS_LOG(ERROR) << "adjust input failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int UnifyConvWeightFormat(const FuncGraphPtr &graph, const CNodePtr &cnode, mindspore::Format src_format,
                          mindspore::Format dst_format, std::set<AnfNodePtr> *has_visited) {
  MS_ASSERT(graph != nullptr && cnode != nullptr && has_visited != nullptr);
  if (src_format == dst_format) {
    return lite::RET_OK;
  }
  if (!nnie::CheckPrimitiveType(cnode, prim::kPrimConv2DFusion) &&
      !nnie::CheckPrimitiveType(cnode, prim::kPrimConv2dTransposeFusion)) {
    MS_LOG(ERROR) << "cnode is not a member of convolution's family.";
    return RET_ERROR;
  }
  bool is_const_weight = true;
  auto weight_node = cnode->input(nnie::kInputIndexTwo);
  if (utils::isa<CNode>(weight_node)) {
    is_const_weight = false;
  } else if (utils::isa<Parameter>(weight_node)) {
    auto weight_param_node = weight_node->cast<ParameterPtr>();
    if (!weight_param_node->has_default()) {
      is_const_weight = false;
    }
  }
  int status;
  if (is_const_weight) {
    status = UnifyConstConvWeight(graph, weight_node, src_format, dst_format, has_visited);
  } else {
    status = UnifyVariableConvWeight(graph, weight_node, src_format, dst_format, has_visited);
  }
  if (status != RET_OK) {
    MS_LOG(ERROR) << "unfiy conv weight failed, cnode name is " << cnode->fullname_with_scope();
  }
  return status;
}
}  // namespace mindspore::lite
