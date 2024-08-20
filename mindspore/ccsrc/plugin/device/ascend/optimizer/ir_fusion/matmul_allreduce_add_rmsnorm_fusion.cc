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

#include "plugin/device/ascend/optimizer/ir_fusion/matmul_allreduce_add_rmsnorm_fusion.h"

#include <vector>
#include <string>

#include "mindspore/core/utils/ms_context.h"
#include "mindspore/ops/op_def/nn_optimizer_ops.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "ir/primitive.h"
#include "include/common/utils/utils.h"
#include "include/backend/optimizer/helper.h"
#include "include/backend/optimizer/optimizer.h"
#include "mindspore/ops/infer/ops_func_impl/matmul_allreduce_addrmsnorm.h"
#include "plugin/device/ascend/optimizer/common/gllo_utils.h"
#include "ops_utils/op_utils.h"
#include "mindspore/core/ir/anf.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"


namespace mindspore {
namespace opt {

const BaseRef MatMulAllReduceAddRmsNormFusion::DefinePattern() const {
  VectorRef matmul_ref = VectorRef({prim::kPrimMatMul, x1_, x2_});
  VectorRef add_ref1 = VectorRef({prim::kPrimAdd, matmul_ref, bias_});
  VectorRef allreduce_ref = VectorRef({prim::kPrimAllReduce, add_ref1});
  VectorRef add_ref2 = VectorRef({prim::kPrimAdd, allreduce_ref, residual_});
  VectorRef pattern_ref = VectorRef({prim::kPrimRmsNorm, add_ref2, gamma_, eps_});
  return pattern_ref;
}

AnfNodePtr MatMulAllReduceAddRmsNormFusion::CreateMatMulAllReduceAddRmsNormNode(const FuncGraphPtr &func_graph,
                                                                                const AnfNodePtr &node) const {
  MS_LOG(DEBUG) << "start create MatMulAllReduceAddRmsNormNode";
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);

  auto rmsnorm_cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(rmsnorm_cnode);
  auto add_cnode2 = rmsnorm_cnode->input(kIndex1)->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(add_cnode2);
  auto allreduce_cnode = add_cnode2->input(kIndex1)->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(allreduce_cnode);
  auto allreduce_prim = GetCNodePrimitive(allreduce_cnode);
  auto group_ptr = allreduce_prim->GetAttr(kAttrNameGroup);
  auto reduceOp_ptr = allreduce_prim->GetAttr(kAttrNameOp);


  
}

const AnfNodePtr MatMulAllReduceAddRmsNormFusion::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                           const EquivPtr &equiv) const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->IsEnableInferBoost()) {
    return nullptr;
  }

  const std::string fusion_op_name = "MatmulAllReduceAddRmsNorm";
  auto enable_op_list = ms_context->ms_internal_enable_custom_kernel_list();
  bool enable_matmul_allreduce_add_rmsnorm =
    (std::find(enable_op_list.begin(), enable_op_list.end(), fusion_op_name) != enable_op_list.end());
  if (!enable_matmul_allreduce_add_rmsnorm) {
    return nullptr;
  }

  
}
}  // namespace opt
}  // namespace mindspore
