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

#include "backend/optimizer/pass/convert_attr_int64_to_int.h"
#include "backend/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
const AnfNodePtr ConvertAttrInt64ToInt::Process(const FuncGraphPtr &, const AnfNodePtr &node, const EquivPtr &) const {
  if (node == nullptr || !AnfAlgo::IsRealCNodeKernel(node)) {
    return nullptr;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (cnode->inputs().empty()) {
    MS_LOG(EXCEPTION) << "The inputs of cnode " << cnode->DebugString() << " is empty";
  }
  if (!IsValueNode<Primitive>(cnode->input(0))) {
    return nullptr;
  }
  auto prim = AnfAlgo::GetCNodePrimitive(cnode);
  MS_EXCEPTION_IF_NULL(prim);
  auto attrs = prim->attrs();
  for (const auto &attr : attrs) {
    auto value = attr.second;
    MS_EXCEPTION_IF_NULL(value);
    if (value->isa<Int64Imm>()) {
      auto v = GetValue<int64_t>(value);
      AnfAlgo::SetNodeAttr(attr.first, MakeValue(static_cast<int32_t>(v)), node);
    }
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
