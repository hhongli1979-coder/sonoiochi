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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ADAM_WEIGHT_DECAY_UNIFY_MINDIR_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ADAM_WEIGHT_DECAY_UNIFY_MINDIR_H_

#include <vector>
#include <memory>
#include <string>
#include "include/backend/optimizer/optimizer.h"
#include "mindspore/core/ops/math_ops.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace opt {
constexpr size_t kAdamWeightDecaySingleOpInputNum = 11;

class AdamWeightDecayUnifyMindIR : public PatternProcessPass {
 public:
  explicit AdamWeightDecayUnifyMindIR(bool multigraph = true)
      : PatternProcessPass("adam_weight_decay_unify_mindir", multigraph) {}
  ~AdamWeightDecayUnifyMindIR() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;
};

class AdamWeightDecaySingleOpUnifyMindIR : public PatternProcessPass {
 public:
  explicit AdamWeightDecaySingleOpUnifyMindIR(bool multigraph = true)
      : PatternProcessPass("adam_weight_decay_single_op_unify_mindir", multigraph) {
    for (size_t i = 0; i < kAdamWeightDecaySingleOpInputNum; ++i) {
      (void)input_vars_.emplace_back(std::make_shared<Var>());
    }
    m_var_ = std::make_shared<Var>(std::make_shared<Primitive>(prim::kPrimAdd->name()));
    v_var_ = std::make_shared<Var>(std::make_shared<Primitive>(prim::kPrimAdd->name()));
    param_var_ = std::make_shared<Var>(std::make_shared<Primitive>(prim::kPrimSub->name()));
  }

  ~AdamWeightDecaySingleOpUnifyMindIR() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 protected:
  std::vector<VarPtr> input_vars_;
  VarPtr m_var_;
  VarPtr v_var_;
  VarPtr param_var_;

 private:
  CNodePtr CreateAdamApplyOneWeightDecayAssign(const FuncGraphPtr &func_graph, const EquivPtr &equiv) const;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ADAM_WEIGHT_DECAY_UNIFY_MINDIR_H_
