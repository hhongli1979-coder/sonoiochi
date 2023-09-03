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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_PROMPT_FLASH_ATTENTION_FUSION_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_PROMPT_FLASH_ATTENTION_FUSION_H_

#include <string>
#include <memory>
#include <unordered_map>
#include <vector>
#include <map>
#include "tools/optimizer/fusion/flash_attention_base.h"
namespace mindspore {
namespace opt {
class PromptFlashAttentionFusion : public FlashAttentionFusionBase {
 public:
  explicit PromptFlashAttentionFusion(const std::string &name = "PromptFlashAttentionFusion", bool multigraph = true)
      : FlashAttentionFusionBase(name, multigraph) {}

  ~PromptFlashAttentionFusion() override = default;
  std::unordered_map<std::string, VectorRef> DefinePatterns() const override;

  AnfNodePtr Process(const std::string &, const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 private:
  CNodePtr CreatePromptFlashAttentionCnodeForBNSD(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                  const AnfNodePtr &q, const AnfNodePtr &k, const AnfNodePtr &v,
                                                  const AnfNodePtr &atten_mask, int64_t num_heads, int64_t next_token,
                                                  float scale_value) const;
  CNodePtr CreatePromptFlashAttentionNodeForSD(const std::string &pattern_name, const FuncGraphPtr &func_graph,
                                               const AnfNodePtr &node, const EquivPtr &equiv) const;
  CNodePtr CreatePromptFlashAttentionNodeForPg(const std::string &pattern_name, const FuncGraphPtr &func_graph,
                                               const AnfNodePtr &node, const EquivPtr &equiv) const;
  CNodePtr CreatePromptFlashAttentionNodeForLLAMAPatternV1(const std::string &pattern_name,
                                                           const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                           const EquivPtr &equiv) const;
  CNodePtr CreatePromptFlashAttentionNodeForLLAMAPatternV2(const std::string &pattern_name,
                                                           const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                           const EquivPtr &equiv) const;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_PROMPT_FLASH_ATTENTION_FUSION_H_
