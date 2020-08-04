/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *conv_activation_fusion.h
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_LITE_SRC_PASS_GRAPH_QUANT_REMOVE_PASS_H_
#define MINDSPORE_LITE_SRC_PASS_GRAPH_QUANT_REMOVE_PASS_H_

#include <string>
#include "mindspore/lite/src/gllo/common/optimizer.h"

namespace mindspore {
namespace opt {
class QuantRemovePass : public PatternProcessPass {
 public:
  explicit QuantRemovePass(bool multigraph = true, const std::string &name = "quant_remove_pass")
      : PatternProcessPass(name, multigraph) {}
  ~QuantRemovePass() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_PASS_GRAPH_QUANT_REMOVE_PASS_H_
