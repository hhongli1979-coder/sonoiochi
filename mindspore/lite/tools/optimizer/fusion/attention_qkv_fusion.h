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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_ATTENTION_Q_K_V_FUSION_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_ATTENTION_Q_K_V_FUSION_H_

#include <string>
#include "tools/optimizer/common/pattern_process_pass_extends.h"
#include "schema/inner/model_generated.h"

namespace mindspore {
namespace opt {
class AttentionQKVFusion : public LitePatternProcessPass {
 public:
  explicit AttentionQKVFusion(bool multigraph = true, const std::string &name = "AttentionQKVFusion")
      : LitePatternProcessPass(name, multigraph) {}
  ~AttentionQKVFusion() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 private:
  bool InitVar() const;
  CNodePtr CreateAttentionQKVFusionNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, const EquivPtr &equiv,
                                        const bool &transpose_a, const bool &transpose_b) const;

  std::vector<int64_t> CheckTransposePerm(const AnfNodePtr &transpose_cnode,
                                          const std::set<std::vector<int64_t>> support_transpose_perm) const;

  bool CheckReshapeInputShape(const CNodePtr &reshape_cnode) const;

 protected:
  mutable VarPtr input_0_matmul_ = nullptr;
  mutable VarPtr input_1_matmul_ = nullptr;
  mutable VarPtr input_2_add_ = nullptr;
};
}  // namespace opt
}  // namespace mindspore

#endif
