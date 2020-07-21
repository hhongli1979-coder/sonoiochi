/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ir/anf.h"

#include <algorithm>
#include <sstream>
#include <vector>
#include <unordered_map>

namespace mindspore {
// namespace to support intermediate representation definition
// Methods of AnfNode
TypePtr AnfNode::Type() const { return nullptr; }
BaseShapePtr AnfNode::Shape() const { return nullptr; }

std::string AnfNode::ToString() const { return "ToString is not implemented"; }

OperatorInfoPtr CNode::set_operator_info(const OperatorInfoPtr &operator_info) { return nullptr; }

std::string CNode::fullname_with_scope() {
  if (!fullname_with_scope_.empty()) {
    return fullname_with_scope_;
  }
  return "fullname_with_scope is not implemented";
}

void CNode::accept(AnfVisitor *v) {}
void ValueNode::accept(AnfVisitor *v) {}
void Parameter::accept(AnfVisitor *v) {}
}  // namespace mindspore
