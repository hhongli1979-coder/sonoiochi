/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ir_fusion/inference_matmul_split_fusion.h"
#include <vector>
#include <set>
#include "plugin/device/ascend/optimizer/common/gllo_utils.h"
#include "mindspore/core/ops/nn_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "include/backend/optimizer/helper.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "utils/ms_context.h"
#include "utils/trace_base.h"

namespace mindspore {
namespace opt {

bool InferenceMatmulSplitFusion::Run(const FuncGraphPtr &graph) {
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  bool changed = false;
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->IsEnableInferBoost()) {
    return false;
  }

  constexpr auto kInferenceMatmulSplitName = "InferenceMatmulSplit";
  constexpr auto kInferenceMatmulSplitSiluName = "InferenceMatmulSplitSilu";
  auto enable_op_list = ms_context->ms_internal_enable_custom_kernel_list();
  bool enable_opt =
    (std::find(enable_op_list.begin(), enable_op_list.end(), kInferenceMatmulSplitName) != enable_op_list.end());
  if (!enable_opt) {
    return false;
  }

  _enable_fusion_silu =
    (std::find(enable_op_list.begin(), enable_op_list.end(), kInferenceMatmulSplitSiluName) != enable_op_list.end());

  std::string pattern_name = "";
  auto node_list = TopoSort(graph->output());
  for (const auto &node : node_list) {
    if (node == nullptr || !node->isa<CNode>()) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    auto node_name = common::AnfAlgo::GetCNodeName(cnode);
    if (node_name != prim::kPrimSplitWithSize->name() && node_name != prim::kPrimSiLU->name()) {
      MS_LOG(DEBUG) << "node name is: " << node_name;
      continue;
    }
    pattern_name = GetFusionPatternName(cnode);
    if (!pattern_name.empty()) {
      auto new_node = Process(pattern_name, graph, node);
      changed |= new_node != nullptr ? true : false;
    }
  }
  return changed;
}

std::string InferenceMatmulSplitFusion::GetSplitFusionPatternName(const CNodePtr &cnode) const {
  std::string pattern_name = "";
  auto reshape_node = common::AnfAlgo::GetInputNode(cnode, kIndex0);
  if (reshape_node == nullptr || !reshape_node->isa<CNode>()) {
    return "";
  }
  auto reshape_node_name = common::AnfAlgo::GetCNodeName(reshape_node);
  if (reshape_node_name != prim::kPrimReshape->name()) {
    return "";
  }
  auto reshape_cnode = reshape_node->cast<CNodePtr>();
  auto reshape_input_node = common::AnfAlgo::GetInputNode(reshape_cnode, kIndex0);
  if (reshape_input_node != nullptr && reshape_input_node->isa<CNode>()) {
    auto reshape_input_name = common::AnfAlgo::GetCNodeName(reshape_input_node);
    if (reshape_input_name == prim::kPrimMatMul->name()) {
      MS_LOG(DEBUG) << "process matmul split";
      pattern_name = kPatternNameMatMulSplit;
    } else if (reshape_input_name == prim::kPrimQuantBatchMatmul->name()) {
      MS_LOG(DEBUG) << "process matmul qbmm split";
      pattern_name = kPatternNameQuantBatchMatmulSplit;
    } else if (reshape_input_name == prim::kPrimAdd->name()) {
      auto bias_add_cnode = reshape_input_node->cast<CNodePtr>();
      auto bias_input_node = common::AnfAlgo::GetInputNode(bias_add_cnode, kIndex0);
      if (bias_input_node->isa<CNode>() && common::AnfAlgo::GetCNodeName(bias_input_node) == prim::kPrimMatMul->name()) {
        MS_LOG(DEBUG) << "process matmul biasadd split";
        pattern_name = kPatternNameMatMulBiasAddSplit;
      }
    }
  }
  return pattern_name;
}

std::string InferenceMatmulSplitFusion::GetFusionPatternName(const CNodePtr &cnode) const {
  std::string pattern_name = "";
  auto cnode_name = common::AnfAlgo::GetCNodeName(cnode);
  if (cnode_name == prim::kPrimSiLU->name()) {
    if (!_enable_fusion_silu) {
      return "";
    }
    auto silu_input_node = common::AnfAlgo::GetInputNode(cnode, kIndex0);
    auto silu_input_name = common::AnfAlgo::GetCNodeName(silu_input_node);
    if (silu_input_name == prim::kPrimTupleGetItem->name()) {
      auto silu_input_cnode = silu_input_node->cast<CNodePtr>();
      auto item_input_node = common::AnfAlgo::GetInputNode(silu_input_cnode, kIndex0);
      auto item_input_name = common::AnfAlgo::GetCNodeName(item_input_node);
      if (item_input_name == prim::kPrimSplitWithSize->name()) {
        auto item_input_cnode = item_input_node->cast<CNodePtr>();
        auto split_pattern_name = GetSplitFusionPatternName(item_input_cnode);
        if (!split_pattern_name.empty()) {
          pattern_name = split_pattern_name + "Silu";
        }
      }
    }
  } else if (cnode_name == prim::kPrimSplitWithSize->name()) {
    pattern_name = GetSplitFusionPatternName(cnode);
  }
  return pattern_name;
}

int64_t InferenceMatmulSplitFusion::GetSplitSizeLen(const CNodePtr &split_cnode) const {
  auto split_size = split_cnode->input(kIndex2)->cast<ValueNodePtr>();
  auto split_size_shape = GetValue<std::vector<int64_t>>(split_size->value());
  int64_t split_size_len = split_size_shape.size();
  return split_size_len;
}

PrimitivePtr InferenceMatmulSplitFusion::CreateMatmulSplitPrim(const CNodePtr &split_cnode,
                                                int64_t split_size_len, const std::string &pattern_name) const {
  PrimitivePtr matmul_split_prim = nullptr;
  std::string kPrimName = "";
  auto iter = PatternPrimMap.find(split_size_len);
  if (iter != PatternPrimMap.end()) {
    auto iter_n = iter->second.find(pattern_name);
    if (iter_n != iter->second.end()) {
      kPrimName = iter_n->second;
    }
  }
  matmul_split_prim = std::make_shared<Primitive>(kPrimName);
  MS_CHECK_TRUE_RET(matmul_split_prim, {});
  auto split_size = split_cnode->input(kIndex2)->cast<ValueNodePtr>();
  matmul_split_prim->AddAttr("n_lens", split_size->value());
  return matmul_split_prim;
}

CNodePtr InferenceMatmulSplitFusion::CreateMatmulSplitNode(const FuncGraphPtr &func_graph,
                                          const AnfNodePtr &node, const std::string &pattern_name) const {
  MS_LOG(DEBUG) << "start create MatmulSplit node";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto split_cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_cnode != nullptr, nullptr);

  auto reshape_cnode = split_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(reshape_cnode != nullptr, nullptr);
  auto reshape_tuple = reshape_cnode->input(kIndex2);
  MS_CHECK_TRUE_RET(reshape_tuple != nullptr, nullptr);

  auto matmul_cnode = reshape_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_cnode != nullptr, nullptr);
  MS_CHECK_TRUE_RET(matmul_cnode->func_graph() == split_cnode->func_graph(), nullptr);

  auto input_x = matmul_cnode->input(kIndex1);
  MS_CHECK_TRUE_RET(input_x != nullptr, nullptr);
  auto input_w = matmul_cnode->input(kIndex2);
  MS_CHECK_TRUE_RET(input_w != nullptr, nullptr);
  const std::set<TypeId> support_dtype = {kNumberTypeFloat16, kNumberTypeBFloat16};
  if (!CheckSupportDataType(input_x, support_dtype)) {
    return nullptr;
  }

  int64_t split_size_len = GetSplitSizeLen(split_cnode);
  auto matmul_split_prim = CreateMatmulSplitPrim(split_cnode, split_size_len, pattern_name);
  std::vector<AnfNodePtr> matmul_split_inputs = {input_x, input_w, reshape_tuple};
  auto matmul_split_cnode = func_graph->NewCNode(matmul_split_prim, matmul_split_inputs);
  MS_EXCEPTION_IF_NULL(matmul_split_cnode);

  matmul_split_cnode->set_fullname_with_scope(split_cnode->fullname_with_scope() + "_matmul_split");
  if (node->abstract() != nullptr) {
    matmul_split_cnode->set_abstract(split_cnode->abstract()->Clone());
  }
  MS_LOG(DEBUG) << "create MatmulSplit node success.";
  return matmul_split_cnode;
}

CNodePtr InferenceMatmulSplitFusion::CreateMatmulBiasAddSplitNode(const FuncGraphPtr &func_graph,
                                          const AnfNodePtr &node, const std::string &pattern_name) const {
  MS_LOG(DEBUG) << "start create MatmulBiasAddSplit node";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto split_cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_cnode != nullptr, nullptr);

  auto reshape_cnode = split_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(reshape_cnode != nullptr, nullptr);
  auto reshape_tuple = reshape_cnode->input(kIndex2);
  MS_CHECK_TRUE_RET(reshape_tuple != nullptr, nullptr);

  auto biasAdd_cnode = reshape_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(biasAdd_cnode != nullptr, nullptr);

  auto matmul_cnode = biasAdd_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_cnode != nullptr, nullptr);
  MS_CHECK_TRUE_RET(matmul_cnode->func_graph() == split_cnode->func_graph(), {});

  auto input_x = matmul_cnode->input(kIndex1);
  MS_EXCEPTION_IF_NULL(input_x);
  auto input_w = matmul_cnode->input(kIndex2);
  MS_EXCEPTION_IF_NULL(input_w);
  auto input_bias = biasAdd_cnode->input(kIndex2);
  MS_EXCEPTION_IF_NULL(input_bias);
  const std::set<TypeId> support_dtype = {kNumberTypeFloat16};
  if (!CheckSupportDataType(input_x, support_dtype)) {
    return nullptr;
  }
  int64_t split_size_len = GetSplitSizeLen(split_cnode);
  auto matmul_split_prim = CreateMatmulSplitPrim(split_cnode, split_size_len, pattern_name);
  matmul_split_prim->AddAttr("with_bias", MakeValue<bool>(true));
  std::vector<AnfNodePtr> matmul_split_inputs = {input_x, input_w, reshape_tuple, input_bias};
  auto matmul_split_cnode = func_graph->NewCNode(matmul_split_prim, matmul_split_inputs);
  MS_EXCEPTION_IF_NULL(matmul_split_cnode);

  matmul_split_cnode->set_fullname_with_scope(split_cnode->fullname_with_scope() + "_matmul_biasAdd_split");
  if (node->abstract() != nullptr) {
    matmul_split_cnode->set_abstract(split_cnode->abstract()->Clone());
  }
  MS_LOG(DEBUG) << "create MatmulBiasAddSplit node success.";
  return matmul_split_cnode;
}

CNodePtr InferenceMatmulSplitFusion::CreateQuantBatchMatMulSplitNode(const FuncGraphPtr &func_graph,
                                          const AnfNodePtr &node, const std::string &pattern_name) const {
  MS_LOG(DEBUG) << "start create QuantBatchMatMulSplit node";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto split_cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_cnode != nullptr, nullptr);

  auto reshape_cnode = split_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(reshape_cnode != nullptr, nullptr);
  auto reshape_tuple = reshape_cnode->input(kIndex2);
  MS_CHECK_TRUE_RET(reshape_tuple != nullptr, nullptr);

  auto qbmm_cnode = reshape_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(qbmm_cnode != nullptr, nullptr);
  MS_CHECK_TRUE_RET(qbmm_cnode->func_graph() == split_cnode->func_graph(), nullptr);

  auto input_x = qbmm_cnode->input(kIndex1);
  MS_EXCEPTION_IF_NULL(input_x);
  auto input_w = qbmm_cnode->input(kIndex2);
  MS_EXCEPTION_IF_NULL(input_w);
  auto input_bias = qbmm_cnode->input(kIndex5);
  MS_EXCEPTION_IF_NULL(input_bias);
  auto input_scale = qbmm_cnode->input(kIndex3);
  MS_EXCEPTION_IF_NULL(input_scale);
  const std::set<TypeId> support_dtype = {kNumberTypeInt8};
  if (!CheckSupportDataType(input_x, support_dtype)) {
    return nullptr;
  }

  int64_t split_size_len = GetSplitSizeLen(split_cnode);
  auto qbmm_split_prim = CreateMatmulSplitPrim(split_cnode, split_size_len, pattern_name);
  std::vector<AnfNodePtr> qbmm_split_inputs = {input_x, input_w, reshape_tuple, input_bias, input_scale};
  auto qbmm_split_cnode = func_graph->NewCNode(qbmm_split_prim, qbmm_split_inputs);
  MS_EXCEPTION_IF_NULL(qbmm_split_cnode);

  qbmm_split_cnode->set_fullname_with_scope(split_cnode->fullname_with_scope() + "_qbmm_split");
  if (node->abstract() != nullptr) {
    qbmm_split_cnode->set_abstract(split_cnode->abstract()->Clone());
  }
  MS_LOG(DEBUG) << "create QuantBatchMatMulSplit node success.";
  return qbmm_split_cnode;
}

CNodePtr InferenceMatmulSplitFusion::CreateMatmulSplitSiluNode(const FuncGraphPtr &func_graph,
                                          const AnfNodePtr &node, const std::string &pattern_name) const {
  MS_LOG(DEBUG) << "start create MatmulSplitSilu node";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto silu_cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(silu_cnode != nullptr, nullptr);
  auto item_cnode = silu_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(item_cnode != nullptr, nullptr);
  auto split_cnode = item_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_cnode != nullptr, nullptr);

  auto reshape_cnode = split_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(reshape_cnode != nullptr, nullptr);
  auto reshape_tuple = reshape_cnode->input(kIndex2);
  MS_CHECK_TRUE_RET(reshape_tuple != nullptr, nullptr);

  auto matmul_cnode = reshape_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_cnode != nullptr, nullptr);
  MS_CHECK_TRUE_RET(matmul_cnode->func_graph() == split_cnode->func_graph(), nullptr);

  auto input_x = matmul_cnode->input(kIndex1);
  MS_EXCEPTION_IF_NULL(input_x);
  auto input_w = matmul_cnode->input(kIndex2);
  MS_EXCEPTION_IF_NULL(input_w);
  const std::set<TypeId> support_dtype = {kNumberTypeFloat16, kNumberTypeBFloat16};
  if (!CheckSupportDataType(input_x, support_dtype)) {
    return nullptr;
  }
  int64_t split_size_len = GetSplitSizeLen(split_cnode);
  auto matmul_split_prim = CreateMatmulSplitPrim(split_cnode, split_size_len, pattern_name);
  size_t output_index = common::AnfAlgo::GetTupleGetItemOutIndex(item_cnode);
  matmul_split_prim->AddAttr("silu_position", MakeValue<int32_t>(output_index));
  std::vector<AnfNodePtr> matmul_split_inputs = {input_x, input_w, reshape_tuple};
  auto matmul_split_cnode = func_graph->NewCNode(matmul_split_prim, matmul_split_inputs);
  MS_EXCEPTION_IF_NULL(matmul_split_cnode);

  matmul_split_cnode->set_fullname_with_scope(split_cnode->fullname_with_scope() + "_matmul_split_silu");
  if (node->abstract() != nullptr) {
    matmul_split_cnode->set_abstract(split_cnode->abstract()->Clone());
  }
  MS_LOG(DEBUG) << "create MatmulSplitSilu node success.";
  return matmul_split_cnode;
}

CNodePtr InferenceMatmulSplitFusion::CreateMatmulBiasAddSplitSiluNode(const FuncGraphPtr &func_graph,
                                            const AnfNodePtr &node, const std::string &pattern_name) const {
  MS_LOG(DEBUG) << "start create MatmulBiasAddSplitSilu node";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto silu_cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(silu_cnode != nullptr, nullptr);
  auto item_cnode = silu_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(item_cnode != nullptr, nullptr);
  auto split_cnode = item_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_cnode != nullptr, nullptr);

  auto reshape_cnode = split_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(reshape_cnode != nullptr, nullptr);
  auto reshape_tuple = reshape_cnode->input(kIndex2);
  MS_CHECK_TRUE_RET(reshape_tuple != nullptr, nullptr);

  auto biasAdd_cnode = reshape_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(biasAdd_cnode != nullptr, nullptr);

  auto matmul_cnode = biasAdd_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_cnode != nullptr, nullptr);
  MS_CHECK_TRUE_RET(matmul_cnode->func_graph() == split_cnode->func_graph(), {});

  auto input_x = matmul_cnode->input(kIndex1);
  MS_EXCEPTION_IF_NULL(input_x);
  auto input_w = matmul_cnode->input(kIndex2);
  MS_EXCEPTION_IF_NULL(input_w);
  auto input_bias = biasAdd_cnode->input(kIndex2);
  MS_EXCEPTION_IF_NULL(input_bias);
  const std::set<TypeId> support_dtype = {kNumberTypeFloat16};
  if (!CheckSupportDataType(input_x, support_dtype)) {
    return nullptr;
  }

  int64_t split_size_len = GetSplitSizeLen(split_cnode);
  auto matmul_split_prim = CreateMatmulSplitPrim(split_cnode, split_size_len, pattern_name);
  size_t output_index = common::AnfAlgo::GetTupleGetItemOutIndex(item_cnode);
  matmul_split_prim->AddAttr("silu_position", MakeValue<int32_t>(output_index));
  matmul_split_prim->AddAttr("with_bias", MakeValue<bool>(true));
  std::vector<AnfNodePtr> matmul_split_inputs = {input_x, input_w, reshape_tuple, input_bias};
  auto matmul_split_cnode = func_graph->NewCNode(matmul_split_prim, matmul_split_inputs);
  MS_EXCEPTION_IF_NULL(matmul_split_cnode);

  matmul_split_cnode->set_fullname_with_scope(split_cnode->fullname_with_scope() + "_matmul_biasAdd_split_silu");
  if (node->abstract() != nullptr) {
    matmul_split_cnode->set_abstract(split_cnode->abstract()->Clone());
  }
  MS_LOG(DEBUG) << "create MatmulBiasAddSplitSilu node success.";
  return matmul_split_cnode;
}

CNodePtr InferenceMatmulSplitFusion::CreateQuantBatchMatMulSplitSiluNode(const FuncGraphPtr &func_graph,
                                            const AnfNodePtr &node, const std::string &pattern_name) const {
  MS_LOG(DEBUG) << "start create QuantBatchMatMulSplitSilu node";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto silu_cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(silu_cnode != nullptr, nullptr);
  auto item_cnode = silu_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(item_cnode != nullptr, nullptr);
  auto split_cnode = item_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_cnode != nullptr, nullptr);

  auto reshape_cnode = split_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(reshape_cnode != nullptr, nullptr);
  auto reshape_tuple = reshape_cnode->input(kIndex2);
  MS_CHECK_TRUE_RET(reshape_tuple != nullptr, nullptr);

  auto qbmm_cnode = reshape_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(qbmm_cnode != nullptr, nullptr);
  MS_CHECK_TRUE_RET(qbmm_cnode->func_graph() == split_cnode->func_graph(), nullptr);

  auto input_x = qbmm_cnode->input(kIndex1);
  MS_EXCEPTION_IF_NULL(input_x);
  auto input_w = qbmm_cnode->input(kIndex2);
  MS_EXCEPTION_IF_NULL(input_w);
  auto input_bias = qbmm_cnode->input(kIndex5);
  MS_EXCEPTION_IF_NULL(input_bias);
  auto input_scale = qbmm_cnode->input(kIndex3);
  MS_EXCEPTION_IF_NULL(input_scale);
  const std::set<TypeId> support_dtype = {kNumberTypeInt8};
  if (!CheckSupportDataType(input_x, support_dtype)) {
    return nullptr;
  }

  int64_t split_size_len = GetSplitSizeLen(split_cnode);
  auto qbmm_split_prim = CreateMatmulSplitPrim(split_cnode, split_size_len, pattern_name);
  size_t output_index = common::AnfAlgo::GetTupleGetItemOutIndex(item_cnode);
  qbmm_split_prim->AddAttr("silu_position", MakeValue<int32_t>(output_index));
  std::vector<AnfNodePtr> qbmm_split_inputs = {input_x, input_w, reshape_tuple, input_bias, input_scale};
  auto qbmm_split_cnode = func_graph->NewCNode(qbmm_split_prim, qbmm_split_inputs);
  MS_EXCEPTION_IF_NULL(qbmm_split_cnode);

  qbmm_split_cnode->set_fullname_with_scope(split_cnode->fullname_with_scope() + "_qbmm_split_silu");
  if (node->abstract() != nullptr) {
    qbmm_split_cnode->set_abstract(split_cnode->abstract()->Clone());
  }
  MS_LOG(DEBUG) << "create QuantBatchMatMulSplitSilu node success.";
  return qbmm_split_cnode;
}

AnfNodePtr InferenceMatmulSplitFusion::Process(const std::string &pattern_name,
                              const FuncGraphPtr &func_graph, const AnfNodePtr &node) const {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  auto split_cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_cnode != nullptr, nullptr);
  CNodePtr matmul_split_cnode = nullptr;

  if (pattern_name == kPatternNameMatMulSplit) {
    matmul_split_cnode = CreateMatmulSplitNode(func_graph, node, pattern_name);
  }
  if (pattern_name == kPatternNameMatMulBiasAddSplit) {
    matmul_split_cnode = CreateMatmulBiasAddSplitNode(func_graph, node, pattern_name);
  }
  if (pattern_name == kPatternNameQuantBatchMatmulSplit) {
    matmul_split_cnode = CreateQuantBatchMatMulSplitNode(func_graph, node, pattern_name);
  }

  if (pattern_name == kPatternNameMatMulSplitSilu) {
    matmul_split_cnode = CreateMatmulSplitSiluNode(func_graph, node, pattern_name);
  }
  if (pattern_name == kPatternNameMatMulBiasAddSplitSilu) {
    matmul_split_cnode = CreateMatmulBiasAddSplitSiluNode(func_graph, node, pattern_name);
  }
  if (pattern_name == kPatternNameQuantBatchMatmulSplitSilu) {
    matmul_split_cnode = CreateQuantBatchMatMulSplitSiluNode(func_graph, node, pattern_name);
  }
  MS_CHECK_TRUE_RET(matmul_split_cnode != nullptr, nullptr);

  (void)manager->Replace(split_cnode, matmul_split_cnode);
  MS_LOG(DEBUG) << "MatmulSplit replace success";
  return matmul_split_cnode;
}
}  // namespace opt
}  // namespace mindspore
