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

#ifndef MINDSPORE_CCSRC_OPTIMIZER_IRPASS_TILE_ELIMINATE_H_
#define MINDSPORE_CCSRC_OPTIMIZER_IRPASS_TILE_ELIMINATE_H_

#include <algorithm>
#include <vector>

#include "ir/pattern_matcher.h"
#include "optimizer/irpass.h"
#include "optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace irpass {
// check if node is value tuple and all one. e.g. (1, 1, 1)
// {PrimTile, X, MultiOne}
class TileMultiplyByOne : public OptimizerCaller {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    PatternNode<AnfNodePtr> x, y;
    auto TileMultiLambda = [&node, &x, &y]() -> AnfNodePtr {
      auto value = GetValueNode(y.GetNode(node));
      auto elements = GetValue<std::vector<int>>(value);
      if (elements.empty()) {
        return nullptr;
      }

      auto cmp = std::all_of(elements.cbegin(), elements.cend(), [](int i) { return i == 1; });
      if (cmp) {
        return x.GetNode(node);
      }
      return nullptr;
    };

    MATCH_REPLACE_LAMBDA_IF(node, PPrimitive(prim::kPrimTile, x, y), TileMultiLambda, y.CheckFunc(IsVNode, node));

    return nullptr;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_OPTIMIZER_IRPASS_TILE_ELIMINATE_H_
