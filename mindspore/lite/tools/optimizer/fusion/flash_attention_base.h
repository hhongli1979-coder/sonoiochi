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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_FLASH_ATTENTION_BASE_FUSION_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_FLASH_ATTENTION_BASE_FUSION_H_

#include <string>
#include <memory>
#include <vector>
#include <unordered_map>
#include "tools/optimizer/common/multiple_pattern_process_pass.h"
namespace mindspore {
namespace opt {
/*
 *
 * --------------------------------------------------------------------------------------------------------
 *  Pattern 1:                                      |   Pattern 2:
 *    transpose input[0] is input[K] -> transpose   |     transpose input[0] is input[K] -> transpose
 *      matmul  input[0] is input[Q] ->   matmul    |       matmul  input[0] is input[Q] ->   matmul
 *                                         mul      |                                          mul
 *                                        cast      |                                        softMax
 *                                       softMax    |                                         cast
 *                                        cast      |       matmul  input[0] is input[V] ->  matmul
 *      matmul  input[0] is input[V] ->  matmul     |
 * --------------------------------------------------------------------------------------------------------
 *
 */
class FlashAttentionFusionBase : public MultiplePatternProcessPass {
 public:
  explicit FlashAttentionFusionBase(const std::string &name = "FlashAttentionFusionBase", bool multigraph = true)
      : MultiplePatternProcessPass(name, multigraph) {}

  ~FlashAttentionFusionBase() override = default;

  std::unordered_map<std::string, VectorRef> DefinePatterns() const override = 0;

  const VectorRef DefineFlashAttentionPatternForSD() const;
  const VectorRef DefineFlashAttentionPatternForPg() const;
  const VectorRef DefineFlashAttentionPatternForLLAMAPatternV1() const;
  const VectorRef DefineFlashAttentionPatternForLLAMAPatternV2() const;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_FLASH_ATTENTION_BASE_FUSION_H_
