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

#include "frontend/optimizer/merge_effect_depend.h"

#include <vector>
#include <list>
#include <utility>
#include <memory>
#include <algorithm>

#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
/*
void AddIOEffectControlDepend(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> cnodes(orders.begin(), orders.end());
  size_t cnodes_size = cnodes.size();

  // get effect index of cnodes
  std::vector<size_t> effect_index{};
  for (size_t i = 0; i < cnodes_size; i++) {
    MS_LOG(INFO) << "depend cnode[" << i << "]: " << cnodes[i]->ToString();
    if (graph->HasEffect(cnodes[i])) {
      effect_index.push_back(i);
      MS_LOG(INFO) << "effect_index: " << i;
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

  auto depend_node = return_node->input(1);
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
  }

  auto depend_node_inputs = DoControlDepend(graph, return_node, effect_index, cnodes);
  auto depend_cnode = graph->NewCNode(depend_node_inputs);
  depend_cnode->set_abstract(depend_cnode->input(1)->abstract());
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  if (!manager->Replace(return_node->input(1), depend_cnode)) {
    MS_LOG(EXCEPTION) << "Depend replace node failed";
  }
}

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

void EliminateDependNode(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> cnodes(orders.begin(), orders.end());
  size_t cnodes_size = cnodes.size();
  for (size_t i = 0; i < cnodes_size; i++) {
    auto cnode = cnodes[i];
    MS_LOG(ERROR) << "EliminateDependNode[" << i << "]: " << cnode->ToString();
    if (cnode == graph->output() || cnode == graph->get_return()) {
      MS_LOG(ERROR) << "Output node pass!";
      continue;
    }
    if (cnode->size() != 0) {
      bool find_depend = false;
      std::vector<AnfNodePtr> inputs;
      for (size_t j = 0; j < cnode->size(); j++) {
        auto input = cnode->input(j);
        MS_LOG(ERROR) << "input[" << j << "]: " << input->ToString();
        if (IsPrimitiveCNode(input, prim::kPrimDepend) &&
            graph->HasEffect(input->cast<CNodePtr>(), kDependHasEffect)) {
          find_depend = true;
          inputs.emplace_back(input->cast<CNodePtr>()->input(1));
          MS_LOG(ERROR) << "Input node is depend node pass!";
        } else {
          inputs.emplace_back(input);
        }
      }
      if (find_depend) {
        auto new_input = graph->NewCNode(inputs);
        auto manager = graph->manager();
        MS_EXCEPTION_IF_NULL(manager);
        if (!manager->Replace(cnode, new_input)) {
          MS_LOG(EXCEPTION) << "Depend replace node failed";
        }
      }
    }
  }
}

void DoMergeEffectDepend(const FuncGraphPtr &graph) {
  MS_LOG(ERROR) << "MergeEffectDepend start.";
  MS_EXCEPTION_IF_NULL(graph);
  bool has_depend = false;
  do {
    has_depend = false;
    auto last_node = graph->output();
    if (!IsPrimitiveCNode(last_node, prim::kPrimDepend)) {
      MS_LOG(ERROR) << "No depend node need to be merged!";
      return;
    }
    std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimDepend)};
    auto inputs = last_node->cast<CNodePtr>()->inputs();
    for (size_t i = 1; i < inputs.size(); i++) {
      MS_LOG(ERROR) << "Inputs[" << i << "]: " << inputs[i]->ToString();
      if (!inputs[i]->isa<CNode>() || !IsPrimitiveCNode(inputs[i], prim::kPrimDepend)) {
        MS_LOG(ERROR) << "Add to input: " << inputs[i]->ToString();
        depend_inputs.emplace_back(inputs[i]);
        continue;
      }
      if (!graph->HasEffect(inputs[i]->cast<CNodePtr>(), kDependHasEffect)) {
        MS_LOG(ERROR) << "Depend is not kDependHasIOEffect.";
        continue;
      }
      // Find depend node which need to be merge
      MS_LOG(ERROR) << "Find depend node: " << inputs[i]->ToString();
      has_depend = true;
      auto target_nodes = inputs[i]->cast<CNodePtr>()->inputs();
      if (target_nodes.size() < 2) {
        MS_LOG(EXCEPTION) << "Depend inputs: " << target_nodes.size();
      }
      for (size_t j = 1; j < target_nodes.size(); j++) {
        MS_LOG(ERROR) << "Add to input: " << target_nodes[j];
        depend_inputs.emplace_back(target_nodes[j]);
      }
    }
    if (depend_inputs.size() > 1) {
      auto new_ret = graph->NewCNode(depend_inputs);
      auto manager = graph->manager();
      MS_EXCEPTION_IF_NULL(manager);
      if (!manager->Replace(last_node, new_ret)) {
        MS_LOG(EXCEPTION) << "Depend replace node failed";
      }
      MS_LOG(ERROR) << "Find next depend...";
    }
  } while (has_depend);
  MS_LOG(ERROR) << "MergeEffectDepend end.";
}

void MergeEffectDepend(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  DoMergeEffectDepend(graph);
  EliminateDependNode(graph);
}

}  // namespace opt
}  // namespace mindspore
