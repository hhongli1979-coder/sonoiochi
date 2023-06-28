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

#define USE_DEPRECATED_API
#include "tools/optimizer/fusion/attention_score_fusion.h"
#include <memory>
#include <vector>
#include "schema/inner/model_generated.h"
#include "ops/affine.h"
#include "src/common/log_adapter.h"
#include "ops/splice.h"
#include "ops/mat_mul.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "nnacl/op_base.h"
#include "ops/op_utils.h"
#include "ops/fusion/attention_score_fusion.h"

namespace mindspore::opt {
const BaseRef AttentionScoreFusion::DefinePattern() const {
  if (!InitVar()) {
    MS_LOG(ERROR) << "initial member failed.";
    return {};
  }
  auto is_softmax = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimSoftmax>);
  MS_CHECK_TRUE_RET(is_softmax != nullptr, {});
  VectorRef softmax_ref({is_softmax, input_0_softmax_});

  auto is_cast = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimCast>);
  MS_CHECK_TRUE_RET(is_cast != nullptr, {});
  auto cast_var = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(cast_var != nullptr, false);
  VectorRef cast_ref({is_cast, softmax_ref, cast_var});

  auto is_reshape = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimReshape>);
  MS_CHECK_TRUE_RET(is_reshape != nullptr, {});
  auto reshape_var = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(reshape_var != nullptr, false);
  VectorRef reshape_ref({is_reshape, cast_ref, reshape_var});

  auto is_batch_matmul = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimBatchMatMul>);
  MS_CHECK_TRUE_RET(is_batch_matmul != nullptr, {});
  VectorRef batch_matmul_ref({is_batch_matmul, reshape_ref, input_1_batch_matmul_});

  auto is_transpose = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimTranspose>);
  MS_CHECK_TRUE_RET(is_transpose != nullptr, {});
  auto transpose_var = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(transpose_var != nullptr, false);
  VectorRef transpose_ref({is_transpose, batch_matmul_ref, transpose_var});

  auto is_reshape_1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimReshape>);
  MS_CHECK_TRUE_RET(is_reshape_1 != nullptr, {});
  auto reshape_var_1 = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(reshape_var_1 != nullptr, false);
  VectorRef reshape_1_ref({is_reshape_1, transpose_ref, reshape_var_1});

  auto is_matmul = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimMatMul>);
  MS_CHECK_TRUE_RET(is_matmul != nullptr, {});
  VectorRef matmul_ref({is_matmul, reshape_1_ref, input_3_matmul_});

  return matmul_ref;
}

CNodePtr AttentionScoreFusion::CreateAttentionScoreFusionNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                              const EquivPtr &equiv) const {
  MS_ASSERT(func_graph != nullptr && node != nullptr && equiv != nullptr);
  auto attention_score_prim = std::make_shared<ops::AttentionScoreFusion>();
  MS_CHECK_TRUE_RET(attention_score_prim != nullptr, nullptr);
  auto attention_score_prim_c = attention_score_prim->GetPrim();
  MS_CHECK_TRUE_RET(attention_score_prim_c != nullptr, nullptr);
  auto input_0_softmax_node = utils::cast<AnfNodePtr>((*equiv)[input_0_softmax_]);
  MS_ASSERT(input_0_softmax_node != nullptr);
  auto input_1_batch_matmul_node = utils::cast<AnfNodePtr>((*equiv)[input_1_batch_matmul_]);
  MS_ASSERT(input_1_batch_matmul_node != nullptr);
  auto input_3_matmul_node = utils::cast<AnfNodePtr>((*equiv)[input_3_matmul_]);
  MS_ASSERT(input_3_matmul_node != nullptr);
  auto attention_score_cnode = func_graph->NewCNode(
    attention_score_prim_c, {input_0_softmax_node, input_1_batch_matmul_node, input_3_matmul_node});
  MS_CHECK_TRUE_RET(attention_score_cnode != nullptr, nullptr);
  attention_score_cnode->set_fullname_with_scope(node->fullname_with_scope() + "_attention_score_fusion");
  if (node->abstract() != nullptr) {
    attention_score_cnode->set_abstract(node->abstract()->Clone());
  }
  return attention_score_cnode;
}

bool AttentionScoreFusion::InitVar() const {
  input_0_softmax_ = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_0_softmax_ != nullptr, false);
  input_1_batch_matmul_ = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_1_batch_matmul_ != nullptr, false);
  input_3_matmul_ = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_3_matmul_ != nullptr, false);
  return true;
}

const AnfNodePtr AttentionScoreFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                               const EquivPtr &equiv) const {
  if (func_graph == nullptr || node == nullptr || equiv == nullptr) {
    return nullptr;
  }
  MS_LOG(DEBUG) << "AttentionScoreFusion pass";
  if (!utils::isa<CNodePtr>(node)) {
    return nullptr;
  }
  if (IsMarkedTrainOp(utils::cast<CNodePtr>(node))) {
    return nullptr;
  }
  auto cnode = CreateAttentionScoreFusionNode(func_graph, node, equiv);
  if (cnode == nullptr) {
    MS_LOG(DEBUG) << "new attention_score_fusion node failed.";
    return nullptr;
  }

  return cnode;
}
}  // namespace mindspore::opt