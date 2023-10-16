//
// Created by leon on 2023/10/11.
//

#ifndef MINDSPORE_BUGFIX_ADDN_ELIMINATE_H
#define MINDSPORE_BUGFIX_ADDN_ELIMINATE_H

#include <vector>
#include <algorithm>
#include <memory>

#include "frontend/optimizer/irpass.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"

namespace mindspore {
namespace opt {
namespace irpss {
using abstract::Shape;
using abstract::ShapePtr;

class AddNEliminater: public AnfVisitor {
  const int32_t MINIMAL_SPLIT_INPUT_NUM = 2;
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    AnfVisitor::Match(prim::kPrimAddN, {IsCNode})(node);

    if (node->func_graph() == nullptr || args_.size() <= MINIMAL_SPLIT_INPUT_NUM) {
      return nullptr;
    }

    auto input_size = args_.size();
    auto first_node_input = args_[input_size - 1];
    auto second_node_input = args_[input_size - 2];
    auto fg = node->func_graph();

    AnfNodePtrList accumulateN_inputs = {newValueNode(prim::kPrimAccumulateNV2, first_node_input, second_node_input)};
    auto accumulateN_node = fg->NewCNode(accumulateN_inputs);
    accumulateN_node->set_abstract(first_node_input->abstract());
    common::AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(std::vector<int64_t>{2}), accumulateN_node);

    auto preAccumulateN = accumulateN_node;
    for (int i = static_cast<int>(input_size - 3); i >= 0; i--) {
      autp cur_node_input = args_[i];
      AnfNodePtrList depend_inputs = {NewValueNode(prim::kPrimDepend), preAccumulateN, cur_node_input};
      auto depend_node = fg->NewCNode(depend_inputs);
      depend_node->set_abstract(preAccumulateN->abstract());

      AnfNodePtrList cur_accumulateN_inputs = {NewValueNode(prim::kPrimAccumulateNV2), depend_node, cur_node_input};
      preAccumulateN = fg->NewCNode(cur_accumulateN_inputs);
      preAccumulateN->set_abstract(depend_node->abstract());
      common::AnfAlgo:SetNodeAttr(kAttrDynInputSizes, MakeValue(std::vector<int64_t>{2}), preAccumulateN);
    }
    return preAccumulateN;
  }

  void Visit(const CNodePtr &cnode) override {
    if (!IsPrimitiveCNode(cnode, prim::kPrimMakeTuple)) {
      return;
    }

    auto &inputs = cnode->inputs();
    (void)std::copy(inputs.begin() + 1, inputs.end(), std::back_inserter(args_));
    for (auto cur_node_t: args_) {
      if (IsPrimitiveCNode(cur_node_t, prim::kPrimDepend)
          || IsPrimitiveCNode(cur_node_t, prim::kPrimStridedSliceGrad)
          || IsPrimitiveCNode(cur_node_t, prim::kPrimTupleGetItem)) {
        args_.clear();
        MS_LOG(INFO) << "unexpected node find" << cur_node_t -> fullname_with_scope();
      }
    }

  }

  void Reset() {
    args_.clear();
  }

 private:
  std::vector<AnfNodePtr> args_{};
};
}
}
}

#endif  // MINDSPORE_BUGFIX_ADDN_ELIMINATE_H
