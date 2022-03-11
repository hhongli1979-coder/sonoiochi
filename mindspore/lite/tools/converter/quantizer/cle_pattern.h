/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_CLE_PATTERN_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_CLE_PATTERN_H

#include <vector>
#include <unordered_map>
#include "tools/optimizer/common/multiple_pattern_process_pass.h"

namespace mindspore::lite::quant {
struct CombinationLayer2 {
  CNodePtr layer1;
  CNodePtr layer2;
};

struct CombinationLayer3 {
  CNodePtr layer1;
  CNodePtr layer2;
  CNodePtr layer3;
};

class CLEPattern : public opt::MultiplePatternProcessPass {
 public:
  explicit CLEPattern(const std::string &name = "CLEPattern", bool multigraph = true)
      : MultiplePatternProcessPass(name, multigraph) {}
  ~CLEPattern() override = default;
  AnfNodePtr Process(const std::string &, const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;
  std::unordered_map<std::string, VectorRef> DefinePatterns() const override;

  std::vector<CombinationLayer2> GetCombinationLayer2() { return combination_layer_2_; }
  std::vector<CombinationLayer3> GetCombinationLayer3() { return combination_layer_3_; }

 private:
  VectorRef DefineConvWithConvPattern() const;

  VectorRef DefineConvWithDepthWiseConvPattern() const;

 private:
  const std::string kConvWithConvPatternName = "ConvWithConvPatternName";
  const std::string kConvWithDepthWisePatternName = "ConvWithDepthWisePatternName";

  mutable std::vector<CombinationLayer2> combination_layer_2_;
  mutable std::vector<CombinationLayer3> combination_layer_3_;
};
}  // namespace mindspore::lite::quant
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_CLE_PATTERN_H
