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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_MATMUL_SPLIT_FUSION_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_MATMUL_SPLIT_FUSION_H_

#include <memory>
#include <string>
#include "include/backend/optimizer/optimizer.h"
#include "mindspore/core/ops/math_ops.h"

namespace mindspore {
namespace opt {
constexpr auto kMatmulQkvSplitSizeLen = 3;
constexpr auto kMatmulFfnSplitSizeLen = 2;
class MatmulSplitFusionBase : public PatternProcessPass {
 public:
  explicit MatmulSplitFusionBase(bool multigraph = true, const string &pass_name = "")
      : PatternProcessPass(pass_name, multigraph) {
    x_ = std::make_shared<Var>();
    w_ = std::make_shared<Var>();
    trans_a_ = std::make_shared<Var>();
    trans_b_ = std::make_shared<Var>();
    split_size_ = std::make_shared<Var>();
    dim_ = std::make_shared<Var>();
  }
  ~MatmulSplitFusionBase() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &equiv) const override;

 protected:
  virtual const std::string GetElemwiseType() const = 0;
  VarPtr x_;
  VarPtr w_;
  VarPtr trans_a_;
  VarPtr trans_b_;
  VarPtr split_size_;
  VarPtr dim_;
};

class MatmulSplitFusion : public MatmulSplitFusionBase {
 public:
  explicit MatmulSplitFusion(bool multigraph = true)
      : MatmulSplitFusionBase(multigraph, "matmul_split_fusion") {}
  ~MatmulSplitFusion() override = default;

 protected:
  const std::string GetElemwiseType() const override { return "None"; }
};

}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_MATMUL_SPLIT_FUSION_H_
