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
#include "tools/optimizer/fusion/tf_rel_pos_multi_head_attention_fusion.h"
#include <functional>
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quant_param_holder.h"
#include "mindspore/core/ops/transpose.h"

namespace mindspore::opt {
namespace {
const auto &p1 = std::placeholders::_1;
}  // namespace
TfRelPosMultiHeadAttentionFusion::TfRelPosMultiHeadAttentionFusion(const string &name, bool multigraph)
    : TfMultiHeadAttentionFusion(name, multigraph) {
  query_u_ = std::make_shared<Var>();
  query_v_ = std::make_shared<Var>();
  input_p_ = std::make_shared<Var>();
  key_cache_ = std::make_shared<Var>();
  value_cache_ = std::make_shared<Var>();
}
const BaseRef TfRelPosMultiHeadAttentionFusion::DefinePattern() const {
  auto query = DefineProcessInputPattern(input_q_, weight_q_, true);
  auto query_with_bias_u =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimAddFusion)), query, query_u_});
  auto key = DefineProcessInputPattern(input_k_, weight_k_, false);
  auto key_cache = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimExpandDims)), key_cache_,
                              std::make_shared<SeqVar>()});
  key = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimConcat)), key_cache, key});
  key = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimTranspose)), key,
                   std::make_shared<CondVar>(IsParamNode)});

  auto logits_with_u =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimMatMul)), query_with_bias_u, key});

  auto query_with_bias_v =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimAddFusion)), query, query_v_});

  auto logits_with_v =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimMatMul)), query_with_bias_v, input_p_});
  logits_with_v = DefineRelativeShiftPattern(logits_with_v);

  auto logits =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimAddFusion)), logits_with_u, logits_with_v});
  auto logits_div = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimMulFusion)), logits,
                               std::make_shared<CondVar>(IsParamNode)});
  logits_div = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimSubFusion)), logits_div, std::make_shared<SeqVar>()});
  auto logits_softmax = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimSoftmax)), logits_div});
  auto value = DefineProcessInputPattern(input_v_, weight_v_, false);
  auto value_cache = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimExpandDims)), value_cache_,
                                std::make_shared<SeqVar>()});
  value = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimConcat)), value_cache, value});
  value = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimTranspose)), value,
                     std::make_shared<CondVar>(IsParamNode)});
  auto output =
    VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimMatMul)), logits_softmax, value});
  output = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimTranspose)), output,
                      std::make_shared<CondVar>(IsParamNode)});
  return DefineProcessInputPattern(output, weight_o_);
}

const VectorRef TfRelPosMultiHeadAttentionFusion::DefineProcessInputPattern(const BaseRef &input, const BaseRef &weight,
                                                                            bool transpose) const {
  auto reshape = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimReshape)), input, std::make_shared<SeqVar>()});
  auto result = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimMatMul)), reshape, weight});

  result = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimReshape)), result, std::make_shared<SeqVar>()});
  if (transpose) {
    result = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimTranspose)), result,
                        std::make_shared<CondVar>(IsParamNode)});
  }
  return result;
}

const VectorRef TfRelPosMultiHeadAttentionFusion::DefineRelativeShiftPattern(const BaseRef &input) const {
  auto reshape1 = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimReshape)), input, std::make_shared<SeqVar>()});
  auto stride_slice1 = VectorRef(
    {std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimSliceFusion)), reshape1, std::make_shared<SeqVar>()});
  auto reshape2 = VectorRef({std::make_shared<CondVar>(std::bind(IsOpType, p1, prim::kPrimReshape)), stride_slice1,
                             std::make_shared<SeqVar>()});
  return reshape2;
}

CNodePtr TfRelPosMultiHeadAttentionFusion::CreateRelPosMultiHeadAttentionNode(const FuncGraphPtr &func_graph,
                                                                              const EquivPtr &equiv,
                                                                              const std::string &base_name) const {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(equiv != nullptr);
  auto attention_prim = std::make_shared<ops::Attention>();
  if (attention_prim == nullptr) {
    MS_LOG(ERROR) << "Build attention primitive failed.";
    return nullptr;
  }
  auto value_node = NewValueNode(attention_prim);
  auto input_q = utils::cast<AnfNodePtr>((*equiv)[input_q_]);
  auto input_k = utils::cast<AnfNodePtr>((*equiv)[input_k_]);
  auto input_v = utils::cast<AnfNodePtr>((*equiv)[input_v_]);
  auto input_p = utils::cast<AnfNodePtr>((*equiv)[input_p_]);

  auto weight_q = utils::cast<AnfNodePtr>((*equiv)[weight_q_]);
  auto weight_k = utils::cast<AnfNodePtr>((*equiv)[weight_k_]);
  auto weight_v = utils::cast<AnfNodePtr>((*equiv)[weight_v_]);
  auto weight_o = utils::cast<AnfNodePtr>((*equiv)[weight_o_]);

  auto query_u = utils::cast<AnfNodePtr>((*equiv)[query_u_]);
  auto query_v = utils::cast<AnfNodePtr>((*equiv)[query_v_]);

  auto key_cache = utils::cast<AnfNodePtr>((*equiv)[key_cache_]);
  auto value_cache = utils::cast<AnfNodePtr>((*equiv)[value_cache_]);

  std::vector<AnfNodePtr> new_node_inputs = {value_node, input_q,  input_k,  key_cache, input_v, value_cache, input_p,
                                             weight_q,   weight_k, weight_v, query_u,   query_v, weight_o};
  auto new_node = func_graph->NewCNode(new_node_inputs);
  new_node->set_fullname_with_scope(base_name);
  return new_node;
}

const AnfNodePtr TfRelPosMultiHeadAttentionFusion::Process(const mindspore::FuncGraphPtr &func_graph,
                                                           const mindspore::AnfNodePtr &node,
                                                           const mindspore::EquivPtr &equiv) const {
  return CreateRelPosMultiHeadAttentionNode(func_graph, equiv, node->fullname_with_scope());
}
}  // namespace mindspore::opt