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
#include "plugin/device/ascend/optimizer/ir_fusion/matmul_split_fusion.h"
#include <vector>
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
const BaseRef MatmulSplitFusionBase::DefinePattern() const {
  VectorRef matmul_split = VectorRef({prim::kPrimSplitWithSize, VectorRef({prim::kPrimMatMul, x_, w_, trans_a_, trans_b_}), split_size_, dim_});
  return matmul_split;
}

const AnfNodePtr MatmulSplitFusionBase::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                               const EquivPtr &equiv) const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->IsEnableInferBoost()) {
    return nullptr;
  }

  constexpr auto kMatmulSplitOpName = "InferenceMultiMatmulV2";
  auto enable_op_list = ms_context->ms_internal_enable_custom_kernel_list();
  bool enable_opt =
    (std::find(enable_op_list.begin(), enable_op_list.end(), kMatmulSplitOpName) != enable_op_list.end());
  if (!enable_opt) {
    return nullptr;
  }

  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(equiv);

  auto split_node = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(split_node != nullptr, {});
  auto matmul_cnode = split_node->input(kIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_cnode != nullptr, {});
  MS_CHECK_TRUE_RET(matmul_cnode->func_graph() == split_node->func_graph(), {});

  // create op
  auto split_size = split_node->input(kIndex2)->cast<ValueNodePtr>();
  auto split_size_shape = GetValue<std::vector<int64_t>>(split_size->value());
  uint64_t split_size_len = split_size_shape.size();
  PrimitivePtr matmul_split_prim = nullptr;
  if (split_size_len == kMatmulQkvSplitSizeLen) {
    matmul_split_prim = prim::kPrimMatmulQkv->Clone();
  } else if (split_size_len == kMatmulFfnSplitSizeLen) {
    matmul_split_prim = prim::kPrimMatmulFfn->Clone();
  }
  MS_CHECK_TRUE_RET(matmul_split_prim, {});

  auto input_trans_a = matmul_cnode->input(kIndex3)->cast<ValueNodePtr>();
  auto input_trans_b = matmul_cnode->input(kIndex4)->cast<ValueNodePtr>();
  matmul_split_prim->AddAttr(kAttrIsTransA, input_trans_a->value());
  matmul_split_prim->AddAttr(kAttrIsTransB, input_trans_b->value());
  matmul_split_prim->AddAttr("n_lens", split_size->value());

  auto input_x = matmul_cnode->input(kIndex1);
  auto input_w = matmul_cnode->input(kIndex2);
  auto input_split_size = split_node->input(kIndex2);
  auto input_dim = split_node->input(kIndex3);
  CNodePtr matmul_split_cnode = nullptr;
  matmul_split_cnode = func_graph->NewCNode({NewValueNode(matmul_split_prim), input_x, input_w, input_split_size, input_dim});
  MS_EXCEPTION_IF_NULL(matmul_split_cnode);

  matmul_split_cnode->set_fullname_with_scope(split_node->fullname_with_scope() + "_matmul_split");
  if (node->abstract() != nullptr) {
    matmul_split_cnode->set_abstract(split_node->abstract()->Clone());
  }

  return matmul_split_cnode;
}

}  // namespace opt
}  // namespace mindspore
