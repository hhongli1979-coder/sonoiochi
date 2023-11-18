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
#include <memory>
#include <vector>
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/other_ops.h"
#include "mindspore/core/ops/all_reduce.h"
#include "ops/fusion/mat_mul_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "nnacl/op_base.h"
#include "ops/op_utils.h"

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

const AnfNodePtr MatMulAllReduceFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                          const EquivPtr &equiv) const {
  MS_LOG(ERROR) << "MatMulAllReduce Process";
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

//   if (matmul_cnode->size() == kInputSizeFour && CalNewCnodeBias(mul_cnode, matmul_cnode) != RET_OK) {
//     MS_LOG(ERROR) << mul_cnode->fullname_with_scope() << " failed to fusion bias with "
//                   << matmul_cnode->fullname_with_scope();
//     return nullptr;
//   }
//   if (CalNewCnodeScale(mul_cnode, matmul_cnode) != RET_OK) {
//     MS_LOG(ERROR) << mul_cnode->fullname_with_scope() << " failed to fusion with "
//                   << matmul_cnode->fullname_with_scope();
//     return nullptr;
//   }

  auto allreduce_primc = ops::GetOperator<ops::AllReduce>(allreduce_cnode->input(0));
  MS_CHECK_TRUE_RET(allreduce_primc != nullptr, nullptr);
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, nullptr);
  MS_LOG(ERROR) << "MatMulAllReduce replace";
  (void)manager->Replace(allreduce_cnode, matmul_cnode);
  return matmul_cnode;
}
}  // namespace mindspore::opt