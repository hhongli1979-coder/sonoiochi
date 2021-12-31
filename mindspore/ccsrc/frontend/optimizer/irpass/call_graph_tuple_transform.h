/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CALL_GRAPH_TRANSFORM_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CALL_GRAPH_TRANSFORM_H_

#include <algorithm>
#include <memory>
#include <vector>

#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "ir/func_graph.h"
#include "ir/func_graph_cloner.h"
#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/graph_transform.h"

namespace mindspore {
namespace opt {
namespace irpass {
using GraphTupleParamTransformPtr = std::shared_ptr<GraphTupleParamTransform>;
// {G, Xs}-->transform graph call tuple inputs to flat inputs.
class GraphCallTupleTransform : public AnfVisitor {
 public:
  explicit GraphCallTupleTransform(const GraphTupleParamTransformPtr &transformer) : graph_transform_(transformer) {}
  ~GraphCallTupleTransform() override = default;
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    auto cnode = node->cast<CNodePtr>();
    auto &inputs = cnode->inputs();
    auto fg = GetValueNode<FuncGraphPtr>(inputs[0]);
    if (fg == nullptr) {
      return nullptr;
    }
    if (cache_nodes_.find(node) != cache_nodes_.end()) {
      return nullptr;
    }

    AnfNodePtr new_node = nullptr;
    if (CNodeHasTupleInput(cnode)) {
      FuncGraphPtr transformed_fg = (*graph_transform_)(fg, optimizer->manager());
      new_node = TransformCallGraph(transformed_fg, cnode);
    }
    cache_nodes_.insert(new_node != nullptr ? new_node : node);
    return new_node;
  }

 private:
  GraphTupleParamTransformPtr graph_transform_;
  mindspore::HashSet<AnfNodePtr> cache_nodes_;
};

// {{switch, cond, true_branch, false_branch}, Xs} -->transform switch graph call tuple inputs to flat inputs.
class SwitchCallTupleTransform : public AnfVisitor {
 public:
  explicit SwitchCallTupleTransform(const GraphTupleParamTransformPtr &transformer) : graph_transform_(transformer) {}
  ~SwitchCallTupleTransform() override = default;
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    auto switch_call_cnode = node->cast<CNodePtr>();
    auto call_inputs = switch_call_cnode->inputs();
    if (call_inputs.size() < 1) {
      return nullptr;
    }
    if (!IsPrimitiveCNode(call_inputs[0], prim::kPrimSwitch)) {
      return nullptr;
    }
    auto switch_cnode = call_inputs[0]->cast<CNodePtr>();
    auto switch_inputs = switch_cnode->inputs();
    constexpr size_t switch_input_num = 4;
    if (switch_inputs.size() != switch_input_num) {
      return nullptr;
    }
    if (cache_nodes_.find(node) != cache_nodes_.end() || cache_nodes_.find(switch_cnode) != cache_nodes_.end()) {
      return nullptr;
    }

    AnfNodePtr new_node = nullptr;
    AnfNodePtr new_switch_node = nullptr;
    bool true_br_changed = TransformBranchNode(&switch_inputs[2], optimizer->manager());
    bool false_br_changed = TransformBranchNode(&switch_inputs[3], optimizer->manager());
    if (true_br_changed || false_br_changed) {
      call_inputs[0] = switch_cnode->func_graph()->NewCNode(switch_inputs);
      call_inputs[0]->set_abstract(switch_cnode->abstract());
      new_switch_node = call_inputs[0];
    }
    if (CNodeHasTupleInput(switch_call_cnode)) {
      new_node = TransformSwitchCall(call_inputs[0], switch_call_cnode);
    }
    if (new_node == nullptr && (true_br_changed || false_br_changed)) {
      new_node = switch_call_cnode->func_graph()->NewCNode(call_inputs);
      new_node->set_abstract(switch_call_cnode->abstract());
    }
    cache_nodes_.insert(new_node != nullptr ? new_node : node);
    cache_nodes_.insert(new_switch_node != nullptr ? new_switch_node : switch_cnode);
    return new_node;
  }

  bool TransformBranchNode(AnfNodePtr *trans_node, FuncGraphManagerPtr mng) {
    auto node = *trans_node;
    if (IsValueNode<FuncGraph>(node)) {
      auto fg = GetValueNode<FuncGraphPtr>(node);
      if (FuncGraphHasTupleInput(fg)) {
        FuncGraphPtr transformed_fg = (*graph_transform_)(fg, mng);
        *trans_node = NewValueNode(transformed_fg);
        return true;
      }
      return false;
    }
    if (IsPrimitiveCNode(node, prim::kPrimPartial)) {
      if (cache_nodes_.find(node) != cache_nodes_.end()) {
        return false;
      }

      AnfNodePtr new_node = nullptr;
      auto partial_inputs = node->cast<CNodePtr>()->inputs();
      if (IsValueNode<FuncGraph>(partial_inputs[1])) {
        auto fg = GetValueNode<FuncGraphPtr>(partial_inputs[1]);
        if (FuncGraphHasTupleInput(fg)) {
          fg = (*graph_transform_)(fg, mng);
        }
        if (CNodeHasTupleInput(node->cast<CNodePtr>())) {
          new_node = TransformPartial(fg, node->cast<CNodePtr>());
          *trans_node = new_node;
        }
      }
      cache_nodes_.insert(new_node != nullptr ? new_node : node);
      return new_node != nullptr;
    }

    MS_LOG(WARNING) << "Got unexpected switch branch node " << node->DebugString();
    return false;
  }

 private:
  GraphTupleParamTransformPtr graph_transform_;
  mindspore::HashSet<AnfNodePtr> cache_nodes_;
};

// {{switch_layer, index, {make_tuple, br1, br2,...,}}, Xs} ->
// transform switch layer graph call tuple inputs to flat inputs.
class SwitchLayerCallTupleTransform : public AnfVisitor {
 public:
  explicit SwitchLayerCallTupleTransform(const GraphTupleParamTransformPtr &transformer)
      : graph_transform_(transformer) {}
  ~SwitchLayerCallTupleTransform() override = default;
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    auto switch_layer_call_cnode = node->cast<CNodePtr>();
    auto call_inputs = switch_layer_call_cnode->inputs();
    if (call_inputs.size() < 1) {
      return nullptr;
    }
    if (!IsPrimitiveCNode(call_inputs[0], prim::kPrimSwitchLayer)) {
      return nullptr;
    }

    auto switch_layer_cnode = call_inputs[0]->cast<CNodePtr>();
    auto switch_layer_inputs = switch_layer_cnode->inputs();
    constexpr size_t switch_layer_input_num = 3;
    if (switch_layer_inputs.size() != switch_layer_input_num) {
      return nullptr;
    }
    if (cache_nodes_.find(node) != cache_nodes_.end() || cache_nodes_.find(switch_layer_cnode) != cache_nodes_.end()) {
      return nullptr;
    }

    AnfNodePtr new_node = nullptr;
    AnfNodePtr new_switch_node = nullptr;
    bool layer_changed = TransformLayerNode(&switch_layer_inputs[2], optimizer->manager());
    if (layer_changed) {
      call_inputs[0] = switch_layer_call_cnode->func_graph()->NewCNode(switch_layer_inputs);
      call_inputs[0]->set_abstract(switch_layer_call_cnode->abstract());
      new_switch_node = call_inputs[0];
    }
    if (CNodeHasTupleInput(switch_layer_call_cnode)) {
      new_node = TransformSwitchCall(call_inputs[0], switch_layer_call_cnode);
    }
    if (new_node == nullptr && layer_changed) {
      new_node = switch_layer_call_cnode->func_graph()->NewCNode(call_inputs);
      new_node->set_abstract(switch_layer_call_cnode->abstract());
    }
    cache_nodes_.insert(new_node != nullptr ? new_node : node);
    cache_nodes_.insert(new_switch_node != nullptr ? new_switch_node : switch_layer_cnode);
    return new_node;
  }

  bool TransformLayerNode(AnfNodePtr *trans_node, FuncGraphManagerPtr mng) {
    auto node = *trans_node;
    if (!IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
      MS_LOG(WARNING) << "SwitchLayer input is not MakeTuple";
      return false;
    }
    auto tuple_inputs = node->cast<CNodePtr>()->inputs();
    bool changed = false;
    for (size_t i = 1; i < tuple_inputs.size(); i++) {
      if (!IsValueNode<FuncGraph>(tuple_inputs[i])) {
        MS_LOG(WARNING) << "SwitchLayer input is not FuncGraph";
        return false;
      }
      FuncGraphPtr fg = GetValueNode<FuncGraphPtr>(tuple_inputs[i]);
      if (FuncGraphHasTupleInput(fg)) {
        FuncGraphPtr transformed_fg = (*graph_transform_)(fg, mng);
        tuple_inputs[i] = NewValueNode(transformed_fg);
        changed = true;
      }
    }
    if (changed) {
      auto new_node = node->func_graph()->NewCNode(tuple_inputs);
      new_node->set_abstract(node->abstract());
      cache_nodes_.insert(new_node);
      *trans_node = new_node;
    }
    return changed;
  }

 private:
  GraphTupleParamTransformPtr graph_transform_;
  mindspore::HashSet<AnfNodePtr> cache_nodes_;
};

class CallGraphTupleTransform : public OptimizerCaller {
 public:
  CallGraphTupleTransform()
      : graph_transformer_(std::make_shared<GraphTupleParamTransform>()),
        graph_call_transform_(std::make_shared<GraphCallTupleTransform>(graph_transformer_)),
        switch_call_transform_(std::make_shared<SwitchCallTupleTransform>(graph_transformer_)),
        switch_layer_call_transform_(std::make_shared<SwitchLayerCallTupleTransform>(graph_transformer_)) {
    transformers_.emplace_back(graph_call_transform_);
    transformers_.emplace_back(switch_call_transform_);
    transformers_.emplace_back(switch_layer_call_transform_);
  }
  ~CallGraphTupleTransform() = default;

  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    if (!node->isa<CNode>() || node->func_graph() == nullptr) {
      return nullptr;
    }

    AnfNodePtr new_node = nullptr;
    for (auto &transform : transformers_) {
      new_node = (*transform)(optimizer, node);
      if (new_node != nullptr) {
        return new_node;
      }
    }
    return nullptr;
  }

 private:
  GraphTupleParamTransformPtr graph_transformer_;
  OptimizerCallerPtr graph_call_transform_;
  OptimizerCallerPtr switch_call_transform_;
  OptimizerCallerPtr switch_layer_call_transform_;
  std::vector<OptimizerCallerPtr> transformers_{};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CALL_GRAPH_TRANSFORM_H_
