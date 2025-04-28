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

#include "frontend/optimizer/irpass/switch_or_switch_layer_defer_inline.h"

#include <vector>
#include <algorithm>

#include "frontend/optimizer/irpass.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "utils/compile_config.h"

namespace mindspore {
namespace opt {
namespace irpass {
AnfNodePtr PartialDeferInline::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  static const bool enable_pre_lift = (common::GetCompileConfig("PRE_LIFT") == "1");
  if (!enable_pre_lift) {
    return nullptr;
  }
  auto cnode = node->cast<CNodePtr>();
  constexpr auto func_index = 1;
  auto func_abs = cnode->input(func_index)->abstract();
  MS_EXCEPTION_IF_NULL(func_abs);
  auto real_func = dyn_cast<abstract::FuncGraphAbstractClosure>(func_abs);
  if (real_func != nullptr) {
    *(real_func->func_graph()->indirect()) = true;
  }
  return nullptr;
}

AnfNodePtr SwitchDeferInline::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  auto true_abstract = dyn_cast<abstract::FuncGraphAbstractClosure>(cnode->input(2)->abstract());
  if (true_abstract != nullptr) {
    *(true_abstract->func_graph()->indirect()) = true;
  }
  auto false_abstract = dyn_cast<abstract::FuncGraphAbstractClosure>(cnode->input(3)->abstract());
  if (false_abstract != nullptr) {
    *(false_abstract->func_graph()->indirect()) = true;
  }
  return nullptr;
}

AnfNodePtr SwitchLayerDeferInline::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  auto tuple = dyn_cast<abstract::AbstractTuple>(cnode->input(2)->abstract());
  if (tuple == nullptr) {
    return nullptr;
  }
  for (auto elem : tuple->elements()) {
    auto abstract = dyn_cast<abstract::FuncGraphAbstractClosure>(elem);
    if (abstract != nullptr) {
      *(abstract->func_graph()->indirect()) = true;
    }
  }
  return nullptr;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
