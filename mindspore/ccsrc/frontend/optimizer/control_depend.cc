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
#include <algorithm>

#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
std::vector<AnfNodePtr> DoControlDepend(const FuncGraphPtr &graph, const CNodePtr &return_node,
                                        const std::vector<size_t> &effect_index, const std::vector<CNodePtr> &cnodes) {
  std::vector<AnfNodePtr> depend_nodes{NewValueNode(prim::kPrimDepend), return_node->input(1)};
  std::vector<AnfNodePtr> make_tuple{NewValueNode(prim::kPrimMakeTuple)};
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

    if (this_index > pre_index) {
      std::vector<CNodePtr> pre_segment;
      for (size_t k = pre_index; k < this_index; k++) {
        // Skip depend, make_tuple, and tuple_get_item, because these primitives are not real operator in GE.
        if (IsPrimitiveCNode(cnodes[k], prim::kPrimDepend) || IsPrimitiveCNode(cnodes[k], prim::kPrimMakeTuple) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimTupleGetItem)) {
          continue;
        }
        pre_segment.push_back(cnodes[k]);
        MS_LOG(ERROR) << "pre_segment add:" << cnodes[k]->ToString();
      }
      MS_LOG(ERROR) << "pre_segment size:" << pre_segment.size();
      auto roots = FindRoots(pre_segment);
      for (auto iter = roots->begin(); iter != roots->end(); (void)iter++) {
        MS_LOG(ERROR) << "root node:" << (*iter)->ToString();
        AnfNodePtr control_depend =
          graph->NewCNode({NewValueNode(prim::kPrimControlDepend), *iter, cnodes[this_index]});
        make_tuple.push_back(control_depend);
      }
    }
    if (last_index > this_index) {
      std::vector<CNodePtr> last_segment;
      for (size_t k = this_index + 1; k <= last_index; k++) {
        // Skip depend, make_tuple, and tuple_get_item, because these primitives are not real operator in GE.
        if (IsPrimitiveCNode(cnodes[k], prim::kPrimDepend) || IsPrimitiveCNode(cnodes[k], prim::kPrimMakeTuple) ||
            IsPrimitiveCNode(cnodes[k], prim::kPrimTupleGetItem)) {
          continue;
        }
        last_segment.push_back(cnodes[k]);
        MS_LOG(ERROR) << "last_segment add:" << cnodes[k]->ToString();
      }
      MS_LOG(ERROR) << "last_segment size:" << last_segment.size();
      auto leaves = FindLeaves(last_segment);
      for (auto iter = leaves->begin(); iter != leaves->end(); (void)iter++) {
        MS_LOG(ERROR) << "leaves node:" << (*iter)->ToString();
        AnfNodePtr control_depend =
          graph->NewCNode({NewValueNode(prim::kPrimControlDepend), cnodes[this_index], *iter});
        make_tuple.push_back(control_depend);
      }
    }
  }
  depend_nodes.push_back(graph->NewCNode(make_tuple));
  return depend_nodes;
}

void AddIOEffectControlDepend(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> cnodes(orders.begin(), orders.end());
  size_t cnodes_size = cnodes.size();

  // get effect index of cnodes
  std::vector<size_t> effect_index{};
  for (size_t i = 0; i < cnodes_size; i++) {
    MS_LOG(ERROR) << "depend cnode[" << i << "]: " << cnodes[i]->ToString();
    if (graph->HasEffect(cnodes[i], kPrimHasIOEffect)) {
      effect_index.push_back(i);
      MS_LOG(ERROR) << "effect_index: " << i;
    }
  }
  if (effect_index.empty()) {
    return;
  }

  AnfNodePtr last_node = cnodes[cnodes_size - 1];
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

 /* auto depend_node = return_node->input(1);
  if (!IsPrimitiveCNode(depend_node, prim::kPrimDepend)) {
    MS_LOG(EXCEPTION) << "The return cnode is not after depend cnode.";
  }

  auto prim = GetValueNode<PrimitivePtr>(depend_node->cast<CNodePtr>()->input(0));
  if (prim->GetAttr(kDependHasIOEffect)) {
    MS_LOG(ERROR) << "The return cnode is after io depend cnode.";
  } else if (prim->GetAttr(kDependHasMemEffect)) {
    auto depend_node1 = depend_node->cast<CNodePtr>()->input(1);
    auto prim1 = GetValueNode<PrimitivePtr>(depend_node1->cast<CNodePtr>()->input(0));
    if (prim1->GetAttr(kDependHasIOEffect)) {
      MS_LOG(ERROR) << "The return cnode is after mem and io depend cnode.";
      return_node = depend_node->cast<CNodePtr>();
    } else {
      MS_LOG(EXCEPTION) << "The io depend cnode is not after mem depend cnode.";
    }
  } else {
    MS_LOG(EXCEPTION) << "The depend cnode has not effect flag.";
  }*/

  auto depend_node_inputs = DoControlDepend(graph, return_node, effect_index, cnodes);
  auto depend_cnode = graph->NewCNode(depend_node_inputs);
  depend_cnode->set_abstract(depend_cnode->input(1)->abstract());
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  if (!manager->Replace(return_node->input(1), depend_cnode)) {
    MS_LOG(EXCEPTION) << "Depend replace node failed";
  }
}
/*
std::vector<AnfNodePtr> DoMemControlDepend(const FuncGraphPtr &graph, const CNodePtr &return_node,
                                           const std::vector<CNodePtr> &cnodes) {
  auto depend_node = return_node->input(1);
  std::vector<AnfNodePtr> depend_nodes{NewValueNode(prim::kPrimDepend), depend_node};
  std::vector<AnfNodePtr> make_tuple{NewValueNode(prim::kPrimMakeTuple)};

  std::vector<int> rw_order;
  auto prim = GetValueNode<PrimitivePtr>(depend_node->cast<CNodePtr>()->input(0));
  auto rw_order_attr = prim->GetAttr(kDependRwOrder);
  if (rw_order_attr && rw_order_attr->isa<ValueTuple>()) {
    //auto effect_bool = GetValue<bool>(effect_val);
    //return effect_bool;
    auto rw_tuple = rw_order_attr->cast<ValueTuplePtr>();
    if (rw_tuple == nullptr) {
      MS_LOG(EXCEPTION) << "Rw_order convert error.";
    }
    auto elements = rw_tuple->value();
    for (auto &element : elements) {
      MS_EXCEPTION_IF_NULL(element);
      if (element->isa<Int32Imm>()) {
        int axis = GetValue<int>(element);
        MS_LOG(ERROR) << "Rw order: " << axis;
        rw_order.emplace_back(axis);
      } else {
        MS_LOG(EXCEPTION) << "Element convert error.";
      }
    }
  }

  auto inputs = return_node->input(1)->cast<CNodePtr>()->inputs();
  size_t node_size = inputs.size();
  if (node_size !=  rw_order.size() + 2) {
    MS_LOG(EXCEPTION) << "Input size: " << node_size << " rw_order size: " << rw_order.size();
  }

  std::vector<CNodePtr> pre_segment;
  std::vector<CNodePtr> post_segment;
  for (size_t pre_index = node_size - 1; pre_index > 1; pre_index--) {
    auto input = inputs[pre_index]->cast<CNodePtr>();
    auto rw_status = rw_order[pre_index - 2];
    MS_LOG(ERROR) << "Input cnode[" << pre_index << "]: " << input->ToString() << " rw: " << rw_status;
    if (rw_status == 0) {
      pre_segment.emplace_back(input);
    } else {
      if (!pre_segment.empty() && post_segment.empty()) {
        MS_LOG(ERROR) << "Add read-write dependcy. pre_segment size: " << pre_segment.size();
        auto roots = FindRoots(pre_segment);
        for (auto iter = roots->begin(); iter != roots->end(); (void)iter++) {
          MS_LOG(ERROR) << "roots node: " << (*iter)->ToString();
          AnfNodePtr control_depend =
              graph->NewCNode({NewValueNode(prim::kPrimControlDepend), input, *iter});
          make_tuple.push_back(control_depend);
        }
        pre_segment.clear();
        post_segment.emplace_back(input);
      } else if (pre_segment.empty() && !post_segment.empty()) {
        MS_LOG(ERROR) << "Add write-write dependcy. post_segment size: " << post_segment.size();
        for (auto iter = post_segment.begin(); iter != post_segment.end(); (void)iter++) {
          MS_LOG(ERROR) << "post_segment node: " << (*iter)->ToString();
          AnfNodePtr control_depend =
              graph->NewCNode({NewValueNode(prim::kPrimControlDepend), input, *iter});
          make_tuple.push_back(control_depend);
        }
        post_segment.clear();
        post_segment.emplace_back(input);
      } else if (!pre_segment.empty() && !post_segment.empty()) {
        MS_LOG(ERROR) << "Add write-read-write dependcy. pre_segment size: " << pre_segment.size()
                      << " post_segment size: " << post_segment.size();
        auto leaves = FindLeaves(pre_segment);
        for (auto iter = leaves->begin(); iter != leaves->end(); (void)iter++) {
          MS_LOG(ERROR) << "leaves node: " << (*iter)->ToString();
          AnfNodePtr control_depend =
              graph->NewCNode({NewValueNode(prim::kPrimControlDepend), *iter, post_segment.back()});
          make_tuple.push_back(control_depend);
        }
        post_segment.clear();
        auto roots = FindRoots(pre_segment);
        for (auto iter = roots->begin(); iter != roots->end(); (void)iter++) {
          MS_LOG(ERROR) << "roots node: " << (*iter)->ToString();
          AnfNodePtr control_depend =
              graph->NewCNode({NewValueNode(prim::kPrimControlDepend), input, *iter});
          make_tuple.push_back(control_depend);
        }
        MS_LOG(ERROR) << "input node: " << input->ToString();
        pre_segment.clear();
        post_segment.emplace_back(input);
      } else if (pre_segment.empty() && post_segment.empty()) {
        MS_LOG(ERROR) << "Add write dependcy. input: " << input->ToString();
        post_segment.emplace_back(input);
      }
    }
  }
  if (!pre_segment.empty() && !post_segment.empty()) {
    MS_LOG(ERROR) << "Add write-read dependcy. pre_segment size: " << pre_segment.size()
                  << " post_segment size: " << post_segment.size() << " " << post_segment.back()->ToString();
    auto leaves = FindLeaves(pre_segment);
    for (auto iter = leaves->begin(); iter != leaves->end(); (void)iter++) {
      MS_LOG(ERROR) << "leaves node:" << (*iter)->ToString();
      AnfNodePtr control_depend =
          graph->NewCNode({NewValueNode(prim::kPrimControlDepend), *iter, post_segment.back()});
      make_tuple.push_back(control_depend);
    }
  }
  depend_nodes.push_back(graph->NewCNode(make_tuple));
  return depend_nodes;
}

void AddMemEffectControlDepend(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> cnodes(orders.begin(), orders.end());
  size_t cnodes_size = cnodes.size();

  AnfNodePtr last_node = cnodes[cnodes_size - 1];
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

  auto depend_node = return_node->input(1);
  if (!IsPrimitiveCNode(depend_node, prim::kPrimDepend)) {
    MS_LOG(EXCEPTION) << "The return cnode is not after depend cnode.";
  }

  auto prim = GetValueNode<PrimitivePtr>(depend_node->cast<CNodePtr>()->input(0));
  if (prim->GetAttr(kDependHasMemEffect)) {
    MS_LOG(ERROR) << "The return cnode is after mem depend cnode.";
  } else if (prim->GetAttr(kDependHasIOEffect)) {
    auto depend_node1 = depend_node->cast<CNodePtr>()->input(1);
    auto prim1 = GetValueNode<PrimitivePtr>(depend_node1->cast<CNodePtr>()->input(0));
    if (prim1->GetAttr(kDependHasMemEffect)) {
      MS_LOG(ERROR) << "The return cnode is after mem and io depend cnode.";
      return_node = depend_node->cast<CNodePtr>();
    } else {
      MS_LOG(EXCEPTION) << "The io depend cnode is not after mem depend cnode.";
    }
  } else {
    MS_LOG(EXCEPTION) << "The depend cnode has not effect flag.";
  }

  auto depend_node_inputs = DoMemControlDepend(graph, return_node, cnodes);
  auto depend_cnode = graph->NewCNode(depend_node_inputs);
  depend_cnode->set_abstract(depend_cnode->input(1)->abstract());
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  if (!manager->Replace(return_node->input(1), depend_cnode)) {
    MS_LOG(EXCEPTION) << "Depend replace node failed";
  }
}
*/

void AddControlDepend(const FuncGraphPtr &graph) {
  AddIOEffectControlDepend(graph);
  //AddMemEffectControlDepend(graph);
}
}  // namespace opt
}  // namespace mindspore
