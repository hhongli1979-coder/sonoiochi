/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "optimizer/composite_op_reuse.h"
#include <vector>
#include <algorithm>
#include "./common.h"
#include "utils/graph_utils.h"

namespace mindspore {
/* namespace to support opt */
namespace opt {

bool CompositeReuse::CompareNode(const AnfNodePtr a, const AnfNodePtr b) {
  if (a->abstract() && b->abstract()) {
    auto a_type = a->abstract()->GetTypeTrack();
    auto b_type = b->abstract()->GetTypeTrack();

    if (a_type != b_type) {
      return false;
    }

    auto a_shape = a->abstract()->GetShapeTrack();
    auto b_shape = b->abstract()->GetShapeTrack();
    if (a_shape != nullptr && a_shape == b_shape) {
      return true;
    }

    if (a_shape != nullptr && b_shape != nullptr && a_shape->isa<abstract::Shape>() &&
        b_shape->isa<abstract::Shape>()) {
      return a_shape->cast<abstract::ShapePtr>()->shape() == b_shape->cast<abstract::ShapePtr>()->shape();
    }
  }
  return false;
}

bool CompositeReuse::DoReplace(const FuncGraphManagerPtr manager) {
  bool changed = false;
  for (FuncGraphPtr fg : manager->func_graphs()) {
    if (!fg->has_flag(FUNC_GRAPH_FLAG_COMPOSITE)) {
      continue;
    }
    std::string key = GetValue<std::string>(fg->get_flag(FUNC_GRAPH_FLAG_COMPOSITE));
    if (composite_ops.find(key) != composite_ops.end()) {
      if (find(composite_ops[key].begin(), composite_ops[key].end(), fg) == composite_ops[key].end()) {
        FuncGraphPtr new_fg = nullptr;
        for (auto &cfg: composite_ops[key]) {
          // If two graphs have different size then continue
          if (TopoSort(fg->get_return()).size() != TopoSort(cfg->get_return()).size()) {
            continue;
          }
          auto fg_input = fg->parameters();
          auto cfg_input = cfg->parameters();
          bool hasSame = fg_input.size() == cfg_input.size();
          // Compare input
          if (hasSame) {
            for (size_t i = 0; i < fg_input.size(); ++i) {
              if (!CompareNode(fg_input[i], cfg_input[i])) {
                hasSame = false;
                break;
              }
            }
          }

          // Compare output
          if (hasSame) {
            auto fg_output = fg->output();
            auto cfg_output = cfg->output();
            hasSame = CompareNode(fg_output, cfg_output);
          }

          // Find reusable fg
          if (hasSame) {
            new_fg = cfg;
            break;
          }
        }

        if (new_fg) {
          // Replace current fg with existing fg
          for (auto &iter : fg->func_graph_user_cnodes()) {
            auto cnode = iter.first->cast<CNodePtr>();
            cnode->set_input(0, NewValueNode(new_fg));
            manager->Replace(iter.first, cnode);
            changed = true;
          }

        } else {
          // Add current fg to map
          composite_ops[key].push_back(fg);
        }
      }
    } else {
      composite_ops[key] = {fg};
    }
  }

  return changed;
}

bool CompositeReuse::ReuseComposite(const FuncGraphPtr root, const FuncGraphManagerPtr manager){
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(root);

  return DoReplace(manager);
}

}
}

