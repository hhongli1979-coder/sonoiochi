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
#ifndef MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_CORE_EXPANDER_H_
#define MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_CORE_EXPANDER_H_
#include <memory>
#include "ir/func_graph.h"
#include "include/common/visible.h"

namespace mindspore::graphkernel {
class COMMON_EXPORT Expander {
 public:
  virtual AnfNodePtr Run(const AnfNodePtr &node) = 0;
  virtual ~Expander() = default;
};
using ExpanderPtr = std::shared_ptr<Expander>;

// todo
// class ExpanderDecorator;

COMMON_EXPORT ExpanderPtr GetExpander(const AnfNodePtr &, bool abstract = true);
COMMON_EXPORT ExpanderPtr GetPyExpander(const AnfNodePtr &, bool abstract = true);  // for debug and decouple with lite
COMMON_EXPORT FuncGraphPtr ExpandCNode(const AnfNodePtr &node, bool abstract = true, bool python = false);

COMMON_EXPORT void InlineExpandFuncGraph(const AnfNodePtr &expanding_node, const FuncGraphPtr &expanded_graph);
}  // namespace mindspore::graphkernel
#endif  // MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_CORE_EXPANDER_H_
