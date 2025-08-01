/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "frontend/optimizer/irpass/view_inplace_utils.h"

#include <unordered_set>
#include <memory>
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace irpass {

namespace {
constexpr auto kFlagMarked = "marked";

void MarkChangedAfterFlagInner(const FuncGraphPtr &func_graph, std::unordered_set<std::string> &ref_key_map) {
  MS_EXCEPTION_IF_NULL(func_graph);
  if (func_graph->has_flag(kFlagMarked)) {
    return;
  }
  func_graph->set_flag(kFlagMarked, true);
  auto nodes = TopoSort(func_graph->get_return());
  std::reverse(nodes.begin(), nodes.end());
  for (auto node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    // Process call nodes and switch nodes
    if (IsCNode(node)) {
      auto cnode = node->cast<CNodePtr>();
      auto fg = GetValueNode<FuncGraphPtr>(cnode->input(kIndex0));
      if (fg != nullptr) {
        MarkChangedAfterFlagInner(fg, ref_key_map);
        continue;
      }
      if (IsPrimitiveCNode(node, prim::kPrimSwitch)) {
        auto true_fg = GetValueNode<FuncGraphPtr>(cnode->input(kIndex2));
        auto false_fg = GetValueNode<FuncGraphPtr>(cnode->input(kIndex3));
        MarkChangedAfterFlagInner(true_fg, ref_key_map);
        MarkChangedAfterFlagInner(false_fg, ref_key_map);
        continue;
      }
    }
    bool is_inplace_node = IsInplaceNode(node);
    auto ref_key = GetRefKey(node);
    // Inplace ops or replaceted view ops, means is changed since this node
    if (is_inplace_node || node->has_user_data(kInplaceChanged)) {
      MS_LOG(DEBUG) << "Set has inplace changed flag for node: " << node->DebugString();
      ref_key_map.insert(ref_key);
      if (is_inplace_node) {
        node->set_user_data<bool>(kInplaceChanged, std::make_shared<bool>(true));
      }
      continue;
    }
    if (IsPrimitiveCNode(node, prim::kPrimLoad)) {
      ref_key = GetRefKey(node->cast<CNodePtr>()->input(kIndex1));
    }
    if (ref_key.empty()) {
      continue;
    }
    // Has been changed by inplace ops
    if (ref_key_map.find(ref_key) != ref_key_map.end()) {
      node->set_user_data<bool>(kInplaceChanged, std::make_shared<bool>(true));
      MS_LOG(DEBUG) << "Set has inplace changed flag for node: " << node->DebugString();
    }
  }
}
} // namespace

bool IsViewOutput(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto abs = node->abstract();
  if (abs != nullptr && abs->isa<abstract::AbstractRefTensor>()) {
    const auto ref = abs->cast<abstract::AbstractRefPtr>();
    if (ref->is_view_output()) {
      return true;
    }
  }
  return false;
}

bool IsViewNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  auto prim = GetValueNode<PrimitivePtr>(node->cast<CNodePtr>()->input(0));
  return prim != nullptr && prim->graph_view_prim();
}

bool IsInplaceNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  auto prim = GetValueNode<PrimitivePtr>(node->cast<CNodePtr>()->input(0));
  return prim != nullptr && prim->inplace_prim();
}

std::pair<CNodePtr, bool> IsCreatedByViewOp(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (IsViewNode(node)) {
    auto cnode = node->cast<CNodePtr>();
    return {cnode, true};
  }
  const auto &abs = node->abstract();
  if (abs != nullptr && abs->isa<abstract::AbstractRefTensor>()) {
    auto ref = abs->cast<abstract::AbstractRefPtr>();
    if (ref->is_view_output()) {
      auto view_op = abs->user_data<CNode>(kOriginalViewOp);
      if (view_op != nullptr) {
        return {view_op, true};
      }
    }
  }
  return {nullptr, IsViewOutput(node)};
}

bool IsVirtualViewCNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  return cnode != nullptr && cnode->HasAttr(kIsVirtualViewOp);
}

AnfNodePtr CheckUMonad(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!HasAbstractUMonad(node)) {
    MS_LOG(EXCEPTION) << "Need to be umonad, but got: " << node->DebugString();
  }
  return node;
}

std::string GetRefKey(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  const auto abs = node->abstract();
  if (abs == nullptr || !abs->isa<abstract::AbstractRefTensor>()) {
    return "";
  }
  auto abs_ref = abs->cast<abstract::AbstractRefPtr>();
  auto ref_key_value = abs_ref->ref_key_value()->cast<StringImmPtr>();
  return ref_key_value == nullptr ? "" : ref_key_value->value();
}

void MarkChangedAfterFlag(const FuncGraphPtr &func_graph) {
  std::unordered_set<std::string> ref_key_map;
  MarkChangedAfterFlagInner(func_graph, ref_key_map);
}

}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
