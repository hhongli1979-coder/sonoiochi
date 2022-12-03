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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR__NPU_GET_ADAPTATION_H
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR__NPU_GET_ADAPTATION_H

#include "backend/common/optimizer/optimizer.h"
#include "backend/common/optimizer/pattern_to_pattern.h"

namespace mindspore {
namespace opt {
class NPUAllocFloatStatusAdaptation : public PatternProcessPass {
 public:
  explicit NPUAllocFloatStatusAdaptation(bool multi_graph = true)
      : PatternProcessPass("NpuAllocAdaptation", multi_graph) {}
  ~NPUAllocFloatStatusAdaptation() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const override;
};

class NPUClearFloatStatusAdaptation : public PatternProcessPass {
 public:
  explicit NPUClearFloatStatusAdaptation(bool multi_graph = true)
      : PatternProcessPass("NpuGetAdaptation", multi_graph) {}
  ~NPUClearFloatStatusAdaptation() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const override;
};

class NPUGetFloatStatusAdaptation : public PatternProcessPass {
 public:
  explicit NPUGetFloatStatusAdaptation(bool multi_graph = true) : PatternProcessPass("NpuGetAdaptation", multi_graph) {}
  ~NPUGetFloatStatusAdaptation() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const override;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR__NPU_GET_ADAPTATION_H
