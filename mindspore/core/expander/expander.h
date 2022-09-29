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
#ifndef MINDSPORE_CORE_EXPANDER_EXPANDER_H_
#define MINDSPORE_CORE_EXPANDER_EXPANDER_H_
#include <vector>
#include <memory>
#include "ir/anf.h"
#include "ir/func_graph.h"

namespace mindspore {
namespace expander {
/// \brief Expander is the basic class of expanders that expanding a single node to a graph.
class MS_CORE_API Expander {
 public:
  /// \brief Run
  virtual AnfNodePtr Run(const AnfNodePtr &node) = 0;
  virtual ~Expander() = default;
};
using ExpanderPtr = std::shared_ptr<Expander>;

/// \brief ExpanderDecorator
class MS_CORE_API ExpanderDecorator : public Expander {
 public:
  explicit ExpanderDecorator(const ExpanderPtr &decorated) : decorated_(decorated) {}
  AnfNodePtr Run(const AnfNodePtr &node) override { return node != nullptr ? decorated_->Run(node) : nullptr; }

 protected:
  // The expander cannot change original node, this function clone the cnode with original info.
  CNodePtr QuickCloneCNode(const AnfNodePtr &node, bool clone_prim = false) const;

  ExpanderPtr decorated_;
};
}  // namespace expander
}  // namespace mindspore
#endif  // MINDSPORE_CORE_EXPANDER_EXPANDER_H_
