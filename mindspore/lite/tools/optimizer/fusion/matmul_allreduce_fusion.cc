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
#include "tools/optimizer/fusion/matmul_allreduce_fusion.h"
#include "ops/fusion/matmul_allreduce.h"
#include <memory>
#include <vector>
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/other_ops.h"
#include "mindspore/core/ops/all_reduce.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "nnacl/op_base.h"
#include "ops/op_utils.h"
#include "mindspore/ccsrc/frontend/parallel/ops_info/ops_utils.h"
#include "mindspore/core/ir/anf.h"

namespace mindspore::opt {
const BaseRef MatMulAllReduceFusion::DefinePattern() const {
  MS_LOG(ERROR) << "MatMulAllReduce DefinePattern";
  auto matmul_input_1 = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(matmul_input_1 != nullptr, {});
  auto matmul_input_2 = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(matmul_input_2 != nullptr, {});
  auto is_matmul = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimMatMul>);
  MS_CHECK_TRUE_RET(is_matmul != nullptr, {});
  VectorRef matmul_ref = VectorRef({is_matmul, matmul_input_1, matmul_input_2});

  auto is_allreduce = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimAllReduce>);
  MS_CHECK_TRUE_RET(is_allreduce != nullptr, {});
  VectorRef pattern_ref = VectorRef({is_allreduce, matmul_ref});
  return pattern_ref;
}

CNodePtr MatMulAllReduceFusion::CreateMatMulAllReduceNode(const FuncGraphPtr &func_graph,
                                                          const AnfNodePtr &node) const {
  MS_LOG(INFO) << "start create MatMulAllReduce";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto matmul_allreduce_prim = std::make_shared<ops::MatMulAllReduce>();
  MS_LOG(INFO) << "start create MatMulAllReduce2";
  MS_CHECK_TRUE_RET(matmul_allreduce_prim != nullptr, nullptr);

  auto allreduce = node->cast<CNodePtr>();
  auto allreduce_prim = GetCNodePrimitive(allreduce);
  auto matmul = allreduce->input(1)->cast<CNodePtr>();
  auto matmul_prim = GetCNodePrimitive(matmul);
  MS_LOG(INFO) << "start create MatMulAllReduce3";
  auto input_x_node = matmul->input(1)->cast<CNodePtr>();
  MS_ASSERT(input_x_node != nullptr);
  auto input_y_node = matmul->input(2)->cast<CNodePtr>();
  MS_ASSERT(input_y_node != nullptr);

  constexpr auto KINSTANCE_NAME = "instance_name";
  // constexpr auto KCOMM_REUSE = "comm_reuse";
  auto instance_name = allreduce_prim->GetAttr(KINSTANCE_NAME);
  // add attr

  // matmul_allreduce_prim->AddAttr(KCOMM_REUSE, allreduce_prim->GetAttr("comm_reuse"));
  // matmul_allreduce_prim->AddAttr("group_hccl_world_group", allreduce->GetAttr("group_hccl_world_group"));
  //  matmul_allreduce_prim->AddAttr("fusion", allreduce->GetAttr("fusion"));
  //  matmul_allreduce_prim->AddAttr("op", allreduce->GetAttr("op"));

  auto matmul_allreduce_prim_c = matmul_allreduce_prim->GetPrim();
  MS_CHECK_TRUE_RET(matmul_allreduce_prim != nullptr, nullptr);
  matmul_allreduce_prim_c->AddAttr(KINSTANCE_NAME, allreduce_prim->GetAttr("instance_name"));
  matmul_allreduce_prim_c->AddAttr("comm_renuse", allreduce_prim->GetAttr("comm_renuse"));
  matmul_allreduce_prim_c->AddAttr("group", allreduce_prim->GetAttr("group"));
  matmul_allreduce_prim_c->AddAttr("fusion", allreduce_prim->GetAttr("fusion"));
  matmul_allreduce_prim_c->AddAttr("op", allreduce_prim->GetAttr("op"));
  matmul_allreduce_prim_c->AddAttr("rank_list", allreduce_prim->GetAttr("rank_list"));
  matmul_allreduce_prim_c->AddAttr("group_ranks", allreduce_prim->GetAttr("group_ranks"));
  matmul_allreduce_prim_c->AddAttr("index", allreduce_prim->GetAttr("index"));
  matmul_allreduce_prim_c->AddAttr("group_rank_ids", allreduce_prim->GetAttr("group_rank_ids"));
  matmul_allreduce_prim_c->AddAttr("is_load", allreduce_prim->GetAttr("is_load"));
  matmul_allreduce_prim_c->AddAttr("no_eliminate", allreduce_prim->GetAttr("no_eliminate"));
  matmul_allreduce_prim_c->AddAttr("transpose_a", matmul_prim->GetAttr("transpose_a"));
  matmul_allreduce_prim_c->AddAttr("transpose_b", matmul_prim->GetAttr("transpose_b"));

  auto matmul_allreduce_cnode = func_graph->NewCNode(matmul_allreduce_prim_c, {input_x_node, input_y_node});
  matmul_allreduce_cnode->set_abstract(allreduce->abstract()->Clone());
  MS_LOG(INFO) << "create MatMulAllReduce success.";
  return matmul_allreduce_cnode;
}

const AnfNodePtr MatMulAllReduceFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                const EquivPtr &equiv) const {
  MS_LOG(DEBUG) << "MatMulAllReduce Process";
  if (func_graph == nullptr || node == nullptr) {
    return nullptr;
  }
  auto allreduce_cnode = node->cast<CNodePtr>();
  if (allreduce_cnode == nullptr || allreduce_cnode->size() != kInputSizeTwo) {
    return nullptr;
  }

  auto matmul_node = allreduce_cnode->input(1);
  auto matmul_cnode = matmul_node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_cnode != nullptr, nullptr);
  if (IsMarkedTrainOp(allreduce_cnode) || IsMarkedTrainOp(matmul_cnode)) {
    return nullptr;
  }
  if (IsMultiOutputTensors(func_graph, matmul_cnode)) {
    return nullptr;
  }

  auto matmul_allreduce_cnode = CreateMatMulAllReduceNode(func_graph, node);
  auto allreduce_primc = ops::GetOperator<ops::AllReduce>(allreduce_cnode->input(0));
  MS_CHECK_TRUE_RET(allreduce_primc != nullptr, nullptr);
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, nullptr);

  MS_LOG(DEBUG) << "MatMulAllReduce replace";
  (void)manager->Replace(allreduce_cnode, matmul_allreduce_cnode);
  return matmul_cnode;
}
}  // namespace mindspore::opt