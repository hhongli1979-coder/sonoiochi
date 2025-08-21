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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_MUTABLE_ELIMINATE_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_MUTABLE_ELIMINATE_H

#include <algorithm>
#include <memory>
#include <vector>
#include <string>

#include "frontend/optimizer/optimizer_caller.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimMutable, X, Y} => X
class MutableEliminater : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    if (!IsPrimitiveCNode(node, prim::kPrimMutable)) {
      return nullptr;
    }

    auto cnode = node->cast<CNodePtr>();
    constexpr size_t data_index = 1;
    constexpr size_t dynamic_len_index = 2;
    constexpr size_t mutable_cnode_max_size = 3;
    if (cnode->size() < mutable_cnode_max_size) {
      return cnode->input(data_index);
    }

    auto dynamic_len_node = cnode->input(dynamic_len_index);
    auto dynamic_len_node_abs = dynamic_len_node->abstract();
    MS_EXCEPTION_IF_NULL(dynamic_len_node_abs);
    auto dynamic_len_value = dynamic_len_node_abs->BuildValue();
    MS_EXCEPTION_IF_NULL(dynamic_len_value);
    MS_EXCEPTION_IF_CHECK_FAIL(
      dynamic_len_value->isa<BoolImm>(),
      std::string("dynamic_len of cnode ") + cnode->DebugString() + std::string(" must be BoolImm"));

    auto dynamic_len = GetValue<bool>(dynamic_len_value);
    if (!dynamic_len) {
      return cnode->input(data_index);
    }

    auto data_node = cnode->input(data_index);
    auto data_node_abs = data_node->abstract();
    MS_EXCEPTION_IF_NULL(data_node_abs);
    auto new_value_node = NewValueNode(data_node_abs->BuildValue());
    auto cnode_abs = cnode->abstract();
    MS_EXCEPTION_IF_NULL(cnode_abs);
    new_value_node->set_abstract(cnode_abs);
    return new_value_node;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_MUTABLE_ELIMINATE_H
