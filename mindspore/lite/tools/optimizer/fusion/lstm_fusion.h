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
#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_LSTM_FUSION_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_LSTM_FUSION_H_

#include <vector>
#include <memory>
#include <string>
#include "backend/optimizer/common/optimizer.h"
#include "utils/utils.h"
#include "include/errorcode.h"

namespace mindspore {
namespace opt {
class LstmFusion : public PatternProcessPass {
 public:
  explicit LstmFusion(const std::string &name = "lstm_fusion", bool multigraph = true);
  ~LstmFusion() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 private:
  bool CheckReferencedOutputs(const FuncGraphPtr &func_graph, const CNodePtr &while_cnode) const;
  AnfNodePtr GetCondGraphPattern(const PrimitiveVarMapPtr &primitive_vars) const;
  AnfNodePtr GetBodyGraphPattern(const PrimitiveVarMapPtr &primitive_vars) const;
  EquivPtr MatchGraph(const FuncGraphPtr &func_graph, const PrimitiveVarMapPtr &primitive_vars,
                      const AnfNodePtr &pattern) const;
  bool CheckCondGraph(const FuncGraphPtr &func_graph, const CNodePtr &while_cnode) const;
  bool CheckBodyGraph(const FuncGraphPtr &func_graph, const CNodePtr &while_cnode, float *smooth) const;
  lite::STATUS GetConcatedParam(const std::vector<AnfNodePtr> &params, const ParameterPtr &new_param,
                                bool is_bias) const;
  CNodePtr CreateLSTMNode(const FuncGraphPtr &func_graph, const EquivPtr &equiv, const std::string &base_name,
                          const float smooth) const;
  CNodePtr CreateOutputGetItem(const FuncGraphPtr &func_graph, const CNodePtr &lstm) const;
  CNodePtr CreateSqueezeNode(const FuncGraphPtr &func_graph, const CNodePtr &get_item_node,
                             const std::vector<int> &axis) const;
  lite::STATUS SetAbstract(const CNodePtr &lstm_cnode) const;
  lite::STATUS AdjustOtherGetItems(const FuncGraphPtr &func_graph, const CNodePtr &while_cnode,
                                   const CNodePtr &lstm_cnode, const CNodePtr &output_get_item) const;

 private:
  std::vector<VarPtr> while_input_vars_;

  VarPtr cell_smooth_old_;
  VarPtr cell_smooth_new_;
  VarPtr hidden_smooth_old_;
  VarPtr hidden_smooth_new_;
};

}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_LSTM_FUSION_H_
