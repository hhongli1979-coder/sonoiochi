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
  MS_LOG(DEBUG) << "start create MatMulAllReduce";
  MS_ASSERT(func_graph != nullptr && node != nullptr);
  auto matmul_allreduce_prim = std::make_shared<ops::MatMulAllReduce>();
  MS_CHECK_TRUE_RET(matmul_allreduce_prim != nullptr, nullptr);
  auto allreduce = node->cast<CNodePtr>();
  auto allreduce_prim = GetCNodePrimitive(allreduce);
  auto matmul = allreduce->input(kInputIndexOne)->cast<CNodePtr>();
  MS_ASSERT(matmul != nullptr);
  auto matmul_prim = GetCNodePrimitive(matmul);
  auto input_x_node = matmul->input(kInputIndexOne)->cast<CNodePtr>();
  MS_ASSERT(input_x_node != nullptr);
  auto input_y_node = matmul->input(kInputIndexTwo)->cast<CNodePtr>();
  MS_ASSERT(input_y_node != nullptr);

  constexpr auto KINSTANCE_NAME = "instance_name";
  constexpr auto KGROUP = "group";
  constexpr auto KCOMM_RENUSE = "comm_renuse";
  constexpr auto KFUSION = "fusion";
  constexpr auto KOP = "op";
  constexpr auto KTRANSPOSE_A = "transpose_a";
  constexpr auto KTRANSPOSE_B = "transpose_b";

  // add attr
  auto matmul_allreduce_prim_c = matmul_allreduce_prim->GetPrim();
  MS_CHECK_TRUE_RET(matmul_allreduce_prim != nullptr, nullptr);
  matmul_allreduce_prim_c->AddAttr(KINSTANCE_NAME, allreduce_prim->GetAttr(KINSTANCE_NAME));
  matmul_allreduce_prim_c->AddAttr(KCOMM_RENUSE, allreduce_prim->GetAttr(KCOMM_RENUSE));
  matmul_allreduce_prim_c->AddAttr(KGROUP, allreduce_prim->GetAttr(KGROUP));
  matmul_allreduce_prim_c->AddAttr(KFUSION, allreduce_prim->GetAttr(KFUSION));
  matmul_allreduce_prim_c->AddAttr(KOP, allreduce_prim->GetAttr(KOP));
  matmul_allreduce_prim_c->AddAttr(KTRANSPOSE_A, matmul_prim->GetAttr(KTRANSPOSE_A));
  matmul_allreduce_prim_c->AddAttr(KTRANSPOSE_B, matmul_prim->GetAttr(KTRANSPOSE_B));
  std::vector<AnfNodePtr> matmul_allreduce_inputs = {input_x_node, input_y_node};
  if (matmul->size() == kInputSizeFour) {
    auto input_bias_node = matmul->input(kInputIndexThree)->cast<CNodePtr>();
    matmul_allreduce_inputs.push_back(input_bias_node);
  }

  auto matmul_allreduce_cnode = func_graph->NewCNode(matmul_allreduce_prim_c, matmul_allreduce_inputs);
  matmul_allreduce_cnode->set_abstract(allreduce->abstract()->Clone());
  MS_LOG(DEBUG) << "create MatMulAllReduce success.";
  return matmul_allreduce_cnode;
}

const AnfNodePtr MatMulAllReduceFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                const EquivPtr &equiv) const {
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
  auto input_x_node = matmul_cnode->input(kInputIndexOne)->cast<CNodePtr>();
  MS_ASSERT(input_x_node != nullptr);
  auto input_y_node = matmul_cnode->input(kInputIndexTwo)->cast<CNodePtr>();
  MS_ASSERT(input_y_node != nullptr);
  if (matmul_cnode->size() == kInputSizeFour) {
    auto input_bias_node = matmul_cnode->input(kInputIndexThree)->cast<CNodePtr>();
    MS_ASSERT(input_bias_node != nullptr);
  }

  auto mutmul_input_x_tensor = GetTensorInfo(input_x_node);
  MS_LOG(INFO) << "mutmul_input_x_tensor date type: " << mutmul_input_x_tensor->data_type();
  // if (mutmul_input_x_tensor->data_type() != kNumberTypeFloat16 &&
  //     mutmul_input_x_tensor->data_type() != kNumberTypeBFloat16) {
  //   MS_LOG(ERROR) << "only support float16 and bf16 data type";
  //   return nullptr;
  // }
  // auto mutmul_input_y_tensor = GetTensorInfo(input_y_node);
  // if (mutmul_input_y_tensor->data_type() != kNumberTypeFloat16 &&
  //     mutmul_input_y_tensor->data_type() != kNumberTypeBFloat16) {
  //   MS_LOG(ERROR) << "only support float16 and bf16 data type";
  //   return nullptr;
  // }

  auto matmul_allreduce_cnode = CreateMatMulAllReduceNode(func_graph, node);
  auto allreduce_primc = ops::GetOperator<ops::AllReduce>(allreduce_cnode->input(0));
  MS_CHECK_TRUE_RET(allreduce_primc != nullptr, nullptr);
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, nullptr);

  (void)manager->Replace(allreduce_cnode, matmul_allreduce_cnode);
  MS_LOG(DEBUG) << "MatMulAllReduce replace success";
  return matmul_cnode;
}
}  // namespace mindspore::opt