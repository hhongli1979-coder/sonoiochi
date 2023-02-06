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
#include "plugin/device/ascend/optimizer/mindir/bn_grad_unify_mindir.h"
#include <vector>
#include <memory>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kAttrUnifyIRPassed = "unifyir_passed";
constexpr auto X1 = "X1";
constexpr auto X2 = "X2";
constexpr auto X3 = "X3";
constexpr auto X4 = "X4";
constexpr auto X5 = "X5";
constexpr auto Xs = "Xs";
constexpr auto m_batchnorm_grad = "m_batchnorm_grad";
constexpr auto r_batchnorm_grad = "r_batchnorm_grad";
}  // namespace

AnfNodePtr BuildBatchNormGrad(const PatternMap &m, const AnfNodePtr &new_node) {
  auto node = m.Get(m_batchnorm_grad);
  MS_EXCEPTION_IF_NULL(node);
  auto bn_grad_node = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(bn_grad_node);
  size_t kBNGradInputNum = 6;
  CheckCNodeInputSize(bn_grad_node, kBNGradInputNum);
  auto new_bn_grad = new_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(new_bn_grad);
  MS_EXCEPTION_IF_NULL(new_bn_grad);
  new_bn_grad->set_scope(bn_grad_node->scope());
  auto types = {common::AnfAlgo::GetOutputInferDataType(bn_grad_node, 0UL),
                common::AnfAlgo::GetOutputInferDataType(bn_grad_node, 1UL),
                common::AnfAlgo::GetOutputInferDataType(bn_grad_node, 2UL),
                common::AnfAlgo::GetPrevNodeOutputInferDataType(bn_grad_node, 3UL),
                common::AnfAlgo::GetPrevNodeOutputInferDataType(bn_grad_node, 4UL)};
  auto shapes = {common::AnfAlgo::GetOutputDetailShape(bn_grad_node, 0UL),
                 common::AnfAlgo::GetOutputDetailShape(bn_grad_node, 1UL),
                 common::AnfAlgo::GetOutputDetailShape(bn_grad_node, 2UL),
                 common::AnfAlgo::GetPrevNodeOutputDetailShape(bn_grad_node, 3UL),
                 common::AnfAlgo::GetPrevNodeOutputDetailShape(bn_grad_node, 4UL)};
  common::AnfAlgo::SetOutputTypeAndDetailShape(types, shapes, new_bn_grad.get());
  common::AnfAlgo::CopyNodeAttrs(bn_grad_node, new_bn_grad);
  common::AnfAlgo::SetNodeAttr(kAttrUnifyIRPassed, MakeValue(true), new_bn_grad);
  return new_bn_grad;
}

bool BatchNormGradUnifyMindIR::CheckMatchedDAG(const PatternMap &, const FuncGraphPtr &func_graph,
                                               const AnfNodePtr &node) const {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (common::AnfAlgo::HasNodeAttr(kAttrUnifyIRPassed, cnode) ||
      (func_graph->has_flag(kAttrMutableKernel) && !GetBoolAttr(cnode, kAttrIsTraining))) {
    return false;
  }
  return true;
}

void BatchNormGradUnifyMindIR::DefineSrcPattern(SrcPattern *src_pattern) {
  (*src_pattern)
    .AddVar(X1)
    .AddVar(X2)
    .AddVar(X3)
    .AddVar(X4)
    .AddVar(X5)
    .AddSeqVar(Xs)
    .AddCNode(m_batchnorm_grad, {std::make_shared<Primitive>(kBatchNormGradOpName), X1, X2, X3, X4, X5, Xs});
}

void BatchNormGradUnifyMindIR::DefineDstPattern(DstPattern *dst_pattern) {
  (*dst_pattern)
    .AddCNode(r_batchnorm_grad, {std::make_shared<Primitive>(kBatchNormGradOpName), X1, X2, X3, X4, X5},
              BuildBatchNormGrad);
}
}  // namespace opt
}  // namespace mindspore
