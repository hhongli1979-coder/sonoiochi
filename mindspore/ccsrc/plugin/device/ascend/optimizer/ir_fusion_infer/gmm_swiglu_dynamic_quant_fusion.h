/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GMM_SWIGLU_DYNAMIC_QUANT_FUSION_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GMM_SWIGLU_DYNAMIC_QUANT_FUSION_H_
#include <vector>
#include <string>
#include <memory>
#include "include/backend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
class GmmSwiGLUDynamicQuantFusion : public PatternProcessPass {
 public:
  explicit GmmSwiGLUDynamicQuantFusion(bool multigraph = true)
      : PatternProcessPass("gmm_swiglu_dynamic_quant_fusion", multigraph) {
    x_ = std::make_shared<Var>();
    w_ = std::make_shared<Var>();
    bias_ = std::make_shared<Var>();
    offset_ = std::make_shared<Var>();
    scale_ = std::make_shared<Var>();
    pertoken_scale_ = std::make_shared<Var>();
    group_list_ = std::make_shared<Var>();
    smooth_scale_ = std::make_shared<Var>();
  }
  ~GmmSwiGLUDynamicQuantFusion() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 private:
  CNodePtr CreateGmmSwiGLUDynamicQuantNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                           const EquivPtr &equiv) const;
  std::vector<std::string> MustExistPrimitiveName() const override;
  VarPtr x_;
  VarPtr w_;
  VarPtr bias_;
  VarPtr offset_;
  VarPtr scale_;
  VarPtr pertoken_scale_;
  VarPtr group_list_;
  VarPtr smooth_scale_;
  mutable VarPtr group_list_type_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GMM_SWIGLU_DYNAMIC_QUANT_FUSION_H_
