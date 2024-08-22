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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_MATMUL_ALLREDUCE_ADD_RMSNORM_FUSION_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_MATMUL_ALLREDUCE_ADD_RMSNORM_FUSION_H_

#include <string>
#include <memory>
#include "include/backend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
class MatMulAllReduceAddRmsNormFusion : public PatternProcessPass {
 public:
  explicit MatMulAllReduceAddRmsNormFusion(bool multigraph = true, const string &pass_name = "matmul_allreduce_add_rmsnorm_fusion")
      : PatternProcessPass(pass_name, multigraph) {
        x1_ = std::make_shared<Var>();
        x2_ = std::make_shared<Var>();
        bias_ = std::make_shared<Var>();
        residual_ = std::make_shared<Var>();
        gamma_ = std::make_shared<Var>();
        eps_ = std::make_shared<Var>();
        // group_ = std::make_shared<Var>();
        // reduceOp_ = std::make_shared<Var>();
        // commTurn_ = std::make_shared<Var>();
        // streamMode_ = std::make_shared<Var>();
      }
  ~MatMulAllReduceAddRmsNormFusion() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &equiv) const override;

 protected:
  VarPtr x1_;
  VarPtr x2_;
  VarPtr bias_;
  VarPtr residual_;
  VarPtr gamma_;
  VarPtr eps_;
  // VarPtr group_;
  // VarPtr reduceOp_;
  // VarPtr commTurn_;
  // VarPtr streamMode_;
  const std::string kAttrNameGroup = "group";
  const std::string kAttrNameOp = "op";

 private:
  virtual CNodePtr CreateMatMulAllReduceAddRmsNormNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, const EquivPtr &equiv) const;  
};

}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_MATMUL_ALLREDUCE_ADD_RMSNORM_FUSION_H_