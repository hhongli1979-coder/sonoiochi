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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_INCRE_FLASH_ATTENTION_FUSION_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_INCRE_FLASH_ATTENTION_FUSION_H_

#include <string>
#include <memory>
#include <unordered_map>
#include <vector>
#include <map>
#include "tools/optimizer/fusion/flash_attention_base.h"
namespace mindspore {
namespace opt {
class IncreFlashAttentionFusion : public FlashAttentionFusionBase {
 public:
  explicit IncreFlashAttentionFusion(const std::string &name = "IncreFlashAttentionFusion", bool multigraph = true)
      : FlashAttentionFusionBase(name, multigraph) {}

  ~IncreFlashAttentionFusion() override = default;

  std::unordered_map<std::string, VectorRef> DefinePatterns() const override;

  AnfNodePtr Process(const std::string &, const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 private:
  CNodePtr CreateIncreFlashAttentionCnodeForBNSD(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                 const AnfNodePtr &q, const AnfNodePtr &k, const AnfNodePtr &v,
                                                 const AnfNodePtr &atten_mask, int64_t num_heads, int64_t next_token,
                                                 float scale_value) const;

  CNodePtr CreateIncreFlashAttentionNodeForSD(const std::string &pattern_name, const FuncGraphPtr &func_graph,
                                              const AnfNodePtr &node, const EquivPtr &equiv) const;
  CNodePtr CreateIncreFlashAttentionNodeForPg(const std::string &pattern_name, const FuncGraphPtr &func_graph,
                                              const AnfNodePtr &node, const EquivPtr &equiv) const;
  CNodePtr CreateIncreFlashAttentionNodeForLLAMAPatternV1(const std::string &pattern_name,
                                                          const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                          const EquivPtr &equiv) const;
  CNodePtr CreateIncreFlashAttentionNodeForLLAMAPatternV2(const std::string &pattern_name,
                                                          const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                          const EquivPtr &equiv) const;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_INCRE_FLASH_ATTENTION_FUSION_H_
