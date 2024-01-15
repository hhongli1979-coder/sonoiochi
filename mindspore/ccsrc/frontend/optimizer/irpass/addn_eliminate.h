/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ADDN_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ADDN_ELIMINATE_H_

#include <vector>
#include <algorithm>
#include <memory>

#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "include/common/utils/parallel_context.h"

namespace mindspore {
namespace opt {
namespace irpass {

class AddNEliminater : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    auto parallel_mode = parallel::ParallelContext::GetInstance()->parallel_mode();
    if (parallel_mode != parallel::kSemiAutoParallel && parallel_mode != parallel::kAutoParallel) {
      return nullptr;
    }
    AnfVisitor::Match(prim::kPrimAddN, {IsCNode})(node);
    if (node->func_graph() == nullptr || args_.size() <= 2) {
      return nullptr;
    }

    auto input_size = args_.size();
    auto first_node_input = args_[input_size - 1];
    auto second_node_input = args_[input_size - 2];
    auto fg = node->func_graph();

    AnfNodePtrList accumulateN_inputs = {NewValueNode(prim::kPrimAccumulateNV2), first_node_input, second_node_input};
    auto accumulateN_node = fg->NewCNode(accumulateN_inputs);
    accumulateN_node->set_abstract(first_node_input->abstract());
    common::AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(std::vector<int64_t>{2}), accumulateN_node);

    auto preAccumulateN = accumulateN_node;
    for (int i = static_cast<int>(input_size - 3); i >= 0; i--) {
      auto cur_node_input = args_[i];
      AnfNodePtrList depend_inputs = {NewValueNode(prim::kPrimDepend), preAccumulateN, cur_node_input};
      auto depend_node = fg->NewCNode(depend_inputs);
      depend_node->set_abstract(preAccumulateN->abstract());

      AnfNodePtrList cur_accumulateN_inputs = {NewValueNode(prim::kPrimAccumulateNV2), depend_node, cur_node_input};
      preAccumulateN = fg->NewCNode(cur_accumulateN_inputs);
      preAccumulateN->set_abstract(depend_node->abstract());
      common::AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(std::vector<int64_t>{2}), preAccumulateN);
    }
    return preAccumulateN;
  }

  void Visit(const CNodePtr &cnode) override {
    if (!IsPrimitiveCNode(cnode, prim::kPrimMakeTuple)) {
      return;
    }

    auto &inputs = cnode->inputs();
    (void)std::copy(inputs.begin() + 1, inputs.end(), std::back_inserter(args_));
    for (auto cur_node_t : args_) {
      if (IsPrimitiveCNode(cur_node_t, prim::kPrimDepend) ||
          IsPrimitiveCNode(cur_node_t, prim::kPrimStridedSliceGrad) ||
          IsPrimitiveCNode(cur_node_t, prim::kPrimTupleGetItem)) {
        args_.clear();
        MS_LOG(INFO) << "unexpected node find" << cur_node_t->fullname_with_scope();
      }
    }
  }

  void Reset() { args_.clear(); }

 private:
  std::vector<AnfNodePtr> args_{};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ADDN_ELIMINATE_H_
