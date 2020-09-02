/**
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

#include "frontend/optimizer/control_depend.h"

#include <vector>
#include <list>
#include <utility>
#include <memory>

#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
std::vector<AnfNodePtr> DoControlDepend(const FuncGraphPtr &graph, const CNodePtr &return_node,
                                        const std::vector<size_t> &effect_index, const std::vector<CNodePtr> &cnodes,
                                        const std::string &effect_flag) {
  std::vector<AnfNodePtr> make_tuple{};
  size_t effect_size = effect_index.size();
  for (size_t i = 0; i < effect_size; i++) {
    size_t pre_index = 0;
    if (i > 0) {
      pre_index = effect_index[i - 1] + 1;
    }
    size_t this_index = effect_index[i];
    size_t last_index = cnodes.size() - 2;
    if (i < effect_size - 1) {
      last_index = effect_index[i + 1];
    }
    MS_LOG(ERROR) << "pre_index:" << pre_index;
    MS_LOG(ERROR) << "this_index:" << this_index;
    MS_LOG(ERROR) << "last_index:" << last_index;
    if (this_index > pre_index) {
      MS_LOG(ERROR) << "part 1:";
      std::vector<CNodePtr> pre_segment;
      for (size_t k = pre_index; k < this_index; k++) {
        // Skip depend, make_tuple, and tuple_get_item, because these primitives are not real operator in GE.
        if (IsPrimitiveCNode(cnodes[k], prim::kPrimDepend) || IsPrimitiveCNode(cnodes[k], prim::kPrimControlDepend) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimTupleGetItem) || IsPrimitiveCNode(cnodes[k], prim::kPrimMakeTuple) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimAllReduce) || IsPrimitiveCNode(cnodes[k], prim::kPrimBatchNorm) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimCast)) {
          continue;
        }
        pre_segment.push_back(cnodes[k]);
        MS_LOG(ERROR) << "pre_segment:" << cnodes[k]->ToString();
      }
      if (pre_segment.empty() && i > 0) {
        MS_LOG(ERROR) << "pre_segment add:" << cnodes[effect_index[i - 1]]->ToString();
        AnfNodePtr control_depend =
          graph->NewCNode({NewValueNode(prim::kPrimControlDepend), cnodes[effect_index[i - 1]], cnodes[this_index]});
        make_tuple.push_back(control_depend);
      } else {
        auto roots = FindRoots(pre_segment);
        for (auto iter = roots->begin(); iter != roots->end(); (void)iter++) {
          MS_LOG(ERROR) << "roots:" << (*iter)->ToString() << " " << cnodes[this_index]->ToString();
          AnfNodePtr control_depend =
            graph->NewCNode({NewValueNode(prim::kPrimControlDepend), *iter, cnodes[this_index]});
          make_tuple.push_back(control_depend);
        }
      }
    }

    if (effect_flag.compare(kPrimHasMemEffect) == 0) {
      continue;
    }

    if (last_index > this_index) {
      MS_LOG(ERROR) << "part 2:";
      std::vector<CNodePtr> last_segment;
      for (size_t k = this_index + 1; k <= last_index; k++) {
        // Skip depend, make_tuple, and tuple_get_item, because these primitives are not real operator in GE.
        if (IsPrimitiveCNode(cnodes[k], prim::kPrimDepend) || IsPrimitiveCNode(cnodes[k], prim::kPrimControlDepend) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimTupleGetItem) || IsPrimitiveCNode(cnodes[k], prim::kPrimMakeTuple) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimAllReduce) || IsPrimitiveCNode(cnodes[k], prim::kPrimBatchNorm) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimCast)) {
          continue;
        }
        last_segment.push_back(cnodes[k]);
        MS_LOG(ERROR) << "last_segment:" << cnodes[k]->ToString();
      }
      auto leaves = FindLeaves(last_segment);
      for (auto iter = leaves->begin(); iter != leaves->end(); (void)iter++) {
        MS_LOG(ERROR) << "leaves:" << cnodes[this_index]->ToString() << " " << (*iter)->ToString();
        AnfNodePtr control_depend =
          graph->NewCNode({NewValueNode(prim::kPrimControlDepend), cnodes[this_index], *iter});
        make_tuple.push_back(control_depend);
      }
    }
  }
  return make_tuple;
}

std::vector<AnfNodePtr> GetIndexAndAddControlDepend(const FuncGraphPtr &graph, const CNodePtr &return_node,
                                                    const std::vector<CNodePtr> &cnodes,
                                                    const std::string &effect_flag) {
  // get effect index of cnodes
  std::vector<size_t> effect_index{};
  for (size_t i = 0; i < cnodes.size(); i++) {
    MS_LOG(ERROR) << "order[" << i << "]: " << cnodes[i]->ToString();
    if ((graph->HasEffect(cnodes[i], effect_flag) && !graph->HasEffect(cnodes[i], kPrimEffectExpired)) ||
        graph->HasFunctionCall(cnodes[i], effect_flag)) {
      effect_index.push_back(i);
      MS_LOG(ERROR) << "index[" << i << "]: " << cnodes[i]->ToString();
    }
  }
  if (effect_index.empty()) {
    return {};
  }
  return DoControlDepend(graph, return_node, effect_index, cnodes, effect_flag);
}

void AddControlDepend(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  MS_LOG(ERROR) << "order: " << orders.size();
  std::vector<CNodePtr> cnodes(orders.begin(), orders.end());
  AnfNodePtr last_node = cnodes[cnodes.size() - 1];
  CNodePtr return_node;
  if (last_node->isa<CNode>()) {
    return_node = last_node->cast<CNodePtr>();
  }
  MS_EXCEPTION_IF_NULL(return_node);
  if (!IsPrimitiveCNode(return_node, prim::kPrimReturn)) {
    MS_LOG(EXCEPTION) << "The last cnode after sorting, not return cnode.";
  }
  if (return_node->inputs().size() < 2) {
    MS_LOG(EXCEPTION) << "Number of return node inputs should be great than or equal to 2.";
  }

  // Add io effect control nodes
  std::vector<AnfNodePtr> make_tuple{NewValueNode(prim::kPrimMakeTuple)};
  auto io_depend_inputs = GetIndexAndAddControlDepend(graph, return_node, cnodes, kPrimHasIOEffect);
  if (!io_depend_inputs.empty()) {
    // MS_LOG(ERROR) << "IO control depend size:" << io_depend_inputs.size();
    (void)make_tuple.insert(make_tuple.end(), io_depend_inputs.begin(), io_depend_inputs.end());
  }

  // Add mem effect control nodes
  auto mem_depend_inputs = GetIndexAndAddControlDepend(graph, return_node, cnodes, kPrimHasMemEffect);
  if (!mem_depend_inputs.empty()) {
    // MS_LOG(ERROR) << "Mem control depend size:" << mem_depend_inputs.size();
    (void)make_tuple.insert(make_tuple.end(), mem_depend_inputs.begin(), mem_depend_inputs.end());
  }

  // MS_LOG(ERROR) << "Total control depend size:" << make_tuple.size();
  if (make_tuple.size() == 1) {
    return;
  }

  // Eliminate return depend node
  auto output_node = return_node->input(1);
  /* if (output_node->isa<CNode>()) {
    auto output_cnode = output_node->cast<CNodePtr>();
    if (IsPrimitiveCNode(output_cnode, prim::kPrimDepend) && graph->HasEffect(output_cnode, kDependHasIOEffect)) {
      // MS_LOG(ERROR) << "Eliminate depend node.";
      output_node = output_cnode->input(1);
    }
  } */

  std::vector<AnfNodePtr> depend_nodes{NewValueNode(prim::kPrimDepend), output_node, graph->NewCNode(make_tuple)};
  auto depend_cnode = graph->NewCNode(depend_nodes);
  depend_cnode->set_abstract(output_node->abstract());
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  if (!manager->Replace(return_node->input(1), depend_cnode)) {
    MS_LOG(EXCEPTION) << "Depend replace node failed";
  }
}
}  // namespace opt
}  // namespace mindspore
