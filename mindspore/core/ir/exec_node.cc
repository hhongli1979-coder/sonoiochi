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

#include "ir/exec_node.h"
#include "ir/primitive.h"
namespace mindspore {
bool IsPrimitiveSNode(const AnfNodePtr &node, const PrimitivePtr &value) {
  auto snode = dyn_cast_ptr<SNode>(node);
  if (snode == nullptr || snode->size() == 0) {
    return false;
  }
  const PrimitivePtr &prim = snode->primitive();
  if (prim == nullptr) {
    return false;
  }
  return (value == nullptr) || ((prim->Hash() == value->Hash()) && (prim->name() == value->name()));
}
const AnfNodePtr &SNode::input(size_t i) const {
  if (i >= inputs_.size()) {
    MS_LOG(INTERNAL_EXCEPTION) << "i: " << i << " out of range: " << inputs_.size() << ", cnode: ";
  }
  return inputs_.at(i);
}

std::vector<ValuePtr> SNode::operator()(const std::vector<ValuePtr> &inputs) {
  return {};
}
}  // namespace mindspore
