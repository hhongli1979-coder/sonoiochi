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

#include <vector>
#include <algorithm>
#include <memory>
#include "tools/converter/legacy_optimizer/graph/subgraph_node_pass.h"
#include "src/common/log_adapter.h"
#include "src/common/utils.h"
#include "tools/common/graph_util.h"
#include "include/errorcode.h"
#include "schema/inner/model_generated.h"

namespace mindspore {
namespace lite {
STATUS SubgraphNodePass::Run(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);

  std::vector<schema::CNodeT *> new_nodes{};
  std::transform(graph->nodes.begin(), graph->nodes.end(), std::back_inserter(new_nodes),
                 [](std::unique_ptr<CNodeT> &node) { return node.get(); });

  for (auto it = old_nodes_.begin(); it != old_nodes_.end();) {
    if (!IsContain(new_nodes, *it)) {
      size_t node_idx = it - old_nodes_.begin();
      for (auto &subgraph : graph->subGraph) {
        auto node_idx_pos = std::find(subgraph->nodeIndices.begin(), subgraph->nodeIndices.end(), node_idx);
        if (node_idx_pos != subgraph->nodeIndices.end()) {
          node_idx_pos = subgraph->nodeIndices.erase(node_idx_pos);
          std::transform(node_idx_pos, subgraph->nodeIndices.end(), node_idx_pos, [](uint32_t idx) { return --idx; });
          break;
        }
      }
      it = old_nodes_.erase(it);
    } else {
      it++;
    }
  }

  //  // update node when delete node
  //  for (auto &node_idx : need_to_delete_nodes) {
  //    for (auto &subgraph : graph->subGraph) {
  //      for (auto &sub_node_idx : subgraph->nodeIndices) {
  //        if (sub_node_idx > node_idx) {
  //          sub_node_idx--;
  //        }
  //      }
  //    }
  //  }
  //
  //  // delete node
  //  for (auto &node_idx : need_to_delete_nodes) {
  //    for (auto &subgraph : graph->subGraph) {
  //      for (auto it = subgraph->nodeIndices.begin(); it != subgraph->nodeIndices.end();) {
  //        if (*it == node_idx) {
  //          it = subgraph->nodeIndices.erase(it);
  //        } else {
  //          it++;
  //        }
  //      }
  //    }
  //  }

  for (uint32_t i = 0; i < new_nodes.size(); i++) {
    if (!IsContain(old_nodes_, new_nodes[i])) {
      for (auto &subgraph : graph->subGraph) {
        if (IsContain(subgraph->nodeIndices, i - 1) || IsContain(subgraph->nodeIndices, i + 1)) {
          subgraph->nodeIndices.insert(subgraph->nodeIndices.begin() + i, i);
          std::transform(subgraph->nodeIndices.begin() + i + 1, subgraph->nodeIndices.end(),
                         subgraph->nodeIndices.begin() + i + 1, [](uint32_t sub_node_idx) { return ++sub_node_idx; });
        }
      }
    }
  }

  // update node when add node
  //  for (auto &node_idx : need_to_add_nodes) {
  //    for (auto &subgraph : graph->subGraph) {
  //      std::transform(subgraph->nodeIndices.begin(), subgraph->nodeIndices.end(), subgraph->nodeIndices.begin(),
  //                     [&node_idx](uint32_t sub_node_idx) {
  //                       if (sub_node_idx > node_idx) {
  //                         sub_node_idx++;
  //                       }
  //                       return sub_node_idx;
  //                     });
  //    }
  //  }

  // add node
  //  for (auto &node_idx : need_to_add_nodes) {
  //    auto &node = graph->nodes.at(node_idx);
  //    for (auto &subgraph : graph->subGraph) {
  //      if (IsContain(subgraph->nodeIndices, node_idx - 1) || IsContain(subgraph->nodeIndices, node_idx + 1)) {
  //        subgraph->nodeIndices.insert(subgraph->nodeIndices.begin() + node_idx, node_idx);
  //        std::transform(subgraph->nodeIndices.begin() + node_idx + 1, subgraph->nodeIndices.end(),
  //                       subgraph->nodeIndices.begin() + node_idx + 1,
  //                       [](uint32_t sub_node_idx) { return ++sub_node_idx; });
  //      }
  //    }
  //  }

  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
