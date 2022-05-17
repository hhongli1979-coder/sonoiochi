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
 * See the License for the specific language governing p3199163199116^^^ermissions and
 * limitations under the License.
 */
#include "frontend/optimizer/irpass/convert_builtin_inner_ops.h"
namespace mindspore {
namespace opt {
namespace irpass {
constexpr auto kPrimIndex = 0;
AnfNodePtr AbsInnerConverter::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  if (!IsPrimitiveCNode(node, prim::kPrimAbsInner)) {
    return nullptr;
  }
  auto prim = GetCNodePrimitive(node);
  if (prim == nullptr) {
    return nullptr;
  }

  auto cnode = node->cast<CNodePtr>();
  auto prim_node = cnode->input(kPrimIndex);
  MS_EXCEPTION_IF_NULL(prim_node);
  auto prim_value_node = prim_node->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(prim_value_node);
  prim_value_node->set_value(prim::kPrimAbs);
  return cnode;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
