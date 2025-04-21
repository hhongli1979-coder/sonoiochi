/**
 * Copyright 2020-2025 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/irpass/prim_eliminate.h"

#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
PrimEliminater::PrimEliminater(const PrimitivePtr &prim) : prim_(prim) {}
AnfNodePtr PrimEliminater::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  x_ = nullptr;
  AnfVisitor::Match(prim_, {IsNode})(node);
  return x_;
}
void PrimEliminater::Visit(const AnfNodePtr &node) { x_ = node; }
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
