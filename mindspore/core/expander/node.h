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

#ifndef MINDSPORE_CORE_EXPANDER_NODE_H_
#define MINDSPORE_CORE_EXPANDER_NODE_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ir/anf.h"

namespace mindspore {
namespace expander {
class Node;
using NodePtr = std::shared_ptr<Node>;
using NodePtrList = std::vector<NodePtr>;
class IRBuilder;
using DAttr = mindspore::HashMap<std::string, ValuePtr>;

class MS_CORE_API Node : public std::enable_shared_from_this<Node> {
 public:
  Node(const AnfNodePtr &node, const IRBuilder *graph) : anf_node_(node), graph_(graph) {
    MS_EXCEPTION_IF_NULL(node);
    MS_EXCEPTION_IF_NULL(graph);
  }
  ~Node() = default;

  AnfNodePtr get() const { return anf_node_; }

  template <typename T>
  bool isa() const {
    return anf_node_->isa<T>();
  }
  template <typename T>
  T get() const {
    return anf_node_->cast<T>();
  }

  const IRBuilder *graph() const { return graph_; }

 protected:
  AnfNodePtr anf_node_;
  const IRBuilder *graph_;
};
}  // namespace expander
}  // namespace mindspore
#endif  // MINDSPORE_CORE_EXPANDER_NODE_H_
