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
#include "tools/optimizer/fusion/attention_qkv_fusion.h"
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
#include "ops/fusion/attention_qkv_fusion.h"
#include "ops/transpose.h"
#include "ops/reshape.h"
#include "ops/mat_mul.h"
#include "mindspore/core/utils/check_convert_utils.h"

namespace mindspore::opt {
const BaseRef AttentionQKVFusion::DefinePattern() const {
  if (!InitVar()) {
    MS_LOG(ERROR) << "initial member failed.";
    return {};
  }
  auto is_matmul = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimMatMul>);
  MS_CHECK_TRUE_RET(is_matmul != nullptr, {});
  VectorRef matmul_ref({is_matmul, input_0_matmul_, input_1_matmul_});

  auto is_add = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimAdd>);
  MS_CHECK_TRUE_RET(is_add != nullptr, {});
  VectorRef add_ref({is_add, matmul_ref, input_2_add_});

  auto is_reshape = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimReshape>);
  MS_CHECK_TRUE_RET(is_reshape != nullptr, {});
  auto reshape_var = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(reshape_var != nullptr, false);
  VectorRef reshape_ref({is_reshape, add_ref, reshape_var});

  auto is_transpose = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimTranspose>);
  MS_CHECK_TRUE_RET(is_transpose != nullptr, {});
  auto transpose_var = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(transpose_var != nullptr, false);
  VectorRef transpose_ref({is_transpose, reshape_ref, transpose_var});

  return transpose_ref;
}

CNodePtr AttentionQKVFusion::CreateAttentionQKVFusionNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                          const EquivPtr &equiv, const bool &transpose_a,
                                                          const bool &transpose_b) const {
  MS_ASSERT(func_graph != nullptr && node != nullptr && equiv != nullptr);
  auto qkv_prim = std::make_shared<ops::AttentionQKVFusion>();
  MS_CHECK_TRUE_RET(qkv_prim != nullptr, nullptr);
  qkv_prim->set_transpose_a(transpose_a);
  qkv_prim->set_transpose_b(transpose_b);
  auto qkv_prim_c = qkv_prim->GetPrim();
  MS_CHECK_TRUE_RET(qkv_prim_c != nullptr, nullptr);
  auto input_0_matmul_node = utils::cast<AnfNodePtr>((*equiv)[input_0_matmul_]);
  MS_ASSERT(input_0_matmul_node != nullptr);
  auto input_1_matmul_node = utils::cast<AnfNodePtr>((*equiv)[input_1_matmul_]);
  MS_ASSERT(input_1_matmul_node != nullptr);
  auto input_2_add_node = utils::cast<AnfNodePtr>((*equiv)[input_2_add_]);
  MS_ASSERT(input_2_add_node != nullptr);
  auto attention_ffn_cnode =
    func_graph->NewCNode(attention_ffn_prim_c, {input_0_matmul_node, input_1_matmul_node, input_2_add_node});
  MS_CHECK_TRUE_RET(attention_ffn_cnode != nullptr, nullptr);
  attention_ffn_cnode->set_fullname_with_scope(node->fullname_with_scope() + "_attention_q_k_v_fusion");
  if (node->abstract() != nullptr) {
    attention_ffn_cnode->set_abstract(node->abstract()->Clone());
  }
  return attention_ffn_cnode;
}

bool AttentionQKVFusion::InitVar() const {
  input_0_matmul_ = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_0_matmul_ != nullptr, false);
  input_1_matmul_ = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_1_matmul_ != nullptr, false);
  input_2_add_ = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_2_add_ != nullptr, false);
  return true;
}

std::vector<int64_t> AttentionQKVFusion::CheckTransposePerm(
  const AnfNodePtr &transpose_node, const std::set<std::vector<int64_t>> support_transpose_perm) const {
  auto transpose_cnode = transpose_node->cast<CNodePtr>();
  if (transpose_cnode == nullptr) {
    MS_LOG(ERROR) << "node is not cnode";
    return {};
  }

  auto transpose_prim = ops::GetOperator<ops::Transpose>(transpose_cnode->input(0));
  if (transpose_prim == nullptr) {
    MS_LOG(ERROR) << "Transpose prim is nullptr or cnode is not Transpose CNode.";
    return {};
  }

  // get perm from the transpose second input
  const int kPermIndex = 2;
  auto perm_input = transpose_cnode->input(kPermIndex)->cast<ValueNodePtr>();
  MS_CHECK_TRUE_RET(perm_input != nullptr, {});
  std::vector<int64_t> perm{};
  if (perm_input->isa<tensor::Tensor>()) {
    perm = CheckAndConvertUtils::CheckTensorIntValue("transpose_perm", perm_input->value(), transpose_prim->name());
  } else {
    perm = CheckAndConvertUtils::CheckIntOrTupleInt("transpose_perm", perm_input->value(), transpose_prim->name());
  }

  if (support_transpose_perm.find(perm) == support_transpose_perm.end()) {
    std::ostringstream buffer;
    buffer << "This parttern only support Transpose with perm: {";
    for (auto item : support_transpose_perm) {
      buffer << item << ", ";
    }
    buffer << "}, but get perm: " << perm << ", which is not supported.";
    MS_LOG(WARNING) << buffer.str();
    return {};
  }

  return perm;
}

bool AttentionQKVFusion::CheckReshapeInputShape(const CNodePtr &reshape_cnode) const {
  auto reshape_prim = ops::GetOperator<ops::Reshape>(reshape_cnode->input(0));
  MS_CHECK_FALSE_MSG(reshape_prim == nullptr, false, "Reshape prim is nullptr or cnode is not Reshape CNode.");

  // get new shape from the reshape second input
  const int kPermIndex = 2;
  auto shape_input = reshape_cnode->input(kPermIndex)->cast<ValueNodePtr>();
  MS_CHECK_TRUE_RET(shape_input != nullptr, {});
  std::vector<int64_t> new_shape{};
  if (shape_input->isa<tensor::Tensor>()) {
    new_shape = CheckAndConvertUtils::CheckTensorIntValue("shape_input", shape_input->value(), reshape_prim->name());
  } else {
    new_shape = CheckAndConvertUtils::CheckIntOrTupleInt("shape_input", shape_input->value(), reshape_prim->name());
  }

  const int kNewShapeRank = 4;
  if (new_shape.size() != kNewShapeRank) {
    MS_LOG(ERROR) << "only support shape rank is 4";
    return false;
  }

  const int kSupportDim = 1;
  if (new_shape[0] != kSupportDim || new_shape[1] != kSupportDim) {
    MS_LOG(ERROR) << "only support shape (1, 1, x, x)";
    return false;
  }
  return true;
}

const AnfNodePtr AttentionQKVFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                             const EquivPtr &equiv) const {
  if (func_graph == nullptr || node == nullptr || equiv == nullptr) {
    return nullptr;
  }
  MS_LOG(DEBUG) << "AttentionQKVFusion pass";
  if (!utils::isa<CNodePtr>(node)) {
    return nullptr;
  }
  if (IsMarkedTrainOp(utils::cast<CNodePtr>(node))) {
    return nullptr;
  }

  std::set<std::vector<int64_t>> support_set{{0, 2, 1, 3}, {0, 2, 3, 1}};
  auto perm = CheckTransposePerm(node, support_set);
  if (perm.empty()) {
    return nullptr;
  }

  auto transpose_cnode = node->cast<CNodePtr>();
  MS_CHECK_FALSE_MSG(transpose_cnode == nullptr, nullptr, "node is not cnode.");
  auto reshape_node = transpose_cnode->input(1);
  auto reshape_cnode = reshape_node->cast<CNodePtr>();
  MS_CHECK_FALSE_MSG(reshape_cnode == nullptr, nullptr, "node is not cnode.");
  if (!CheckReshapeInputShape(reshape_cnode)) {
    return nullptr;
  }
  auto add_node = reshape_cnode->input(1);
  auto add_cnode = add_node->cast<CNodePtr>();
  MS_CHECK_FALSE_MSG(add_cnode == nullptr, nullptr, "node is not cnode.");
  auto matmul_node = add_cnode->input(1);
  auto matmul_cnode = matmul_node->cast<CNodePtr>();
  MS_CHECK_FALSE_MSG(matmul_cnode == nullptr, nullptr, "node is not cnode.");
  auto matmul_prim = ops::GetOperator<ops::MatMul>(matmul_cnode->input(0));
  MS_CHECK_FALSE_MSG(matmul_prim == nullptr, nullptr, "MatMul prim is nullptr or cnode is not MatMul CNode.");
  // todo check the input shape of matmul!

  auto cnode = CreateAttentionQKVFusionNode(func_graph, node, equiv, matmul_prim->get_transpose_a(),
                                            matmul_prim->get_transpose_b());
  if (cnode == nullptr) {
    MS_LOG(DEBUG) << "new attenrion_ffn_fusion node failed.";
    return nullptr;
  }

  return cnode;
}
}  // namespace mindspore::opt