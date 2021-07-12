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
#include <memory>
#include <set>
#include "parser/inputs_adjust.h"
#include "common/utils.h"
#include "ops/transpose.h"

namespace mindspore::lite {
namespace {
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

int TransposeInsertForWeightConst(const FuncGraphPtr &graph, const CNodePtr &conv_node, const CNodePtr &weight_node,
                                  std::vector<int> perm) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(weight_node != nullptr);
  auto manager = Manage(graph);
  auto perm_node = nnie::BuildIntVecParameterNode(graph, perm, weight_node->fullname_with_scope() + "_const_perm");
  auto prim = std::make_shared<ops::Transpose>();
  auto transpose_node = graph->NewCNode(prim, {weight_node, perm_node});
  transpose_node->set_fullname_with_scope(weight_node->fullname_with_scope() + "_const_post");
  conv_node->set_input(2, transpose_node);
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

int TransposeInsertForWeightSharing(const FuncGraphPtr &graph, int64_t format, const ParameterPtr &weight_node,
                                    const std::vector<int> &perm) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(weight_node != nullptr);
  auto node_list = TopoSort(graph->get_return());
  std::vector<CNodePtr> adjust_nodes;
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    auto inputs = cnode->inputs();
    if (std::any_of(inputs.begin(), inputs.end(),
                    [&](const AnfNodePtr &anf_node) { return weight_node == anf_node; })) {
      if (nnie::CheckPrimitiveType(node, prim::kPrimConv2DFusion) ||
          nnie::CheckPrimitiveType(node, prim::kPrimConv2dTransposeFusion)) {
        auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
        prim->AddAttr(ops::kFormat, MakeValue<int64_t>(format));
        continue;
      }
      adjust_nodes.push_back(cnode);
    }
  }
  if (adjust_nodes.empty()) {
    MS_LOG(DEBUG) << "do not need to adjust nodes.";
    return lite::RET_OK;
  }
  auto perm_node = nnie::BuildIntVecParameterNode(graph, perm, weight_node->fullname_with_scope() + "_sharing_perm");
  auto prim = std::make_shared<ops::Transpose>();
  auto transpose_node = graph->NewCNode(prim, {weight_node, perm_node});
  if (!weight_node->has_default()) {
    MS_LOG(DEBUG) << "Weight parameter should has default parameter.";
    return lite::RET_ERROR;
  }
  auto weight_tensor = weight_node->default_param()->cast<tensor::TensorPtr>();
  if (weight_tensor == nullptr) {
    MS_LOG(DEBUG) << "Default parameter of weight parameter should be a tensor.";
    return lite::RET_ERROR;
  }
  auto abstract = nnie::CreateTensorAbstract(weight_tensor->shape_c(), weight_tensor->data_type());
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "Create tensor abstarct failed";
    return RET_ERROR;
  }
  transpose_node->set_abstract(abstract);
  transpose_node->set_fullname_with_scope(weight_node->fullname_with_scope() + "_sharing_post");
  for (auto &adjust_node : adjust_nodes) {
    auto inputs = adjust_node->inputs();
    std::replace_if(
      inputs.begin(), inputs.end(), [&weight_node](const AnfNodePtr &anf_node) { return weight_node == anf_node; },
      transpose_node);
    adjust_node->set_inputs(inputs);
  }
  return lite::RET_OK;
}
}  // namespace

void GetAllFuncGraph(const FuncGraphPtr &func_graph, std::set<FuncGraphPtr> *all_func_graphs) {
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

int HandleWeightConst(const FuncGraphPtr &graph, const CNodePtr &conv_node, const CNodePtr &weight_node,
                      mindspore::Format src_format, mindspore::Format dst_format) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(weight_node != nullptr);
  if (src_format == dst_format) {
    return lite::RET_OK;
  }
  std::vector<int> perm;
  auto status = GetTransposePerm(src_format, dst_format, &perm);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "get perm failed.";
    return status;
  }
  status = TransposeInsertForWeightConst(graph, conv_node, weight_node, perm);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "transpose insert failed.";
  }
  return status;
}

int HandleWeightSharing(const FuncGraphPtr &graph, int64_t format, const ParameterPtr &weight_node,
                        mindspore::Format src_format, mindspore::Format dst_format) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(weight_node != nullptr);
  if (src_format == dst_format) {
    return lite::RET_OK;
  }
  std::vector<int> perm;
  auto status = GetTransposePermSharing(src_format, dst_format, &perm);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "get perm failed.";
    return status;
  }
  status = TransposeInsertForWeightSharing(graph, format, weight_node, perm);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "transpose insert failed.";
  }
  return status;
}
}  // namespace mindspore::lite
