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

#include "pipeline/jit/parse/auto_monad.h"
#include "utils/flags.h"
#include "base/core_ops.h"

namespace mindspore::parse {

// Forward declare here because they call each other recusively.
static EffectInfo GetEffectInfo(const CNodePtr &cnode);
static EffectInfo GetEffectInfo(const FuncGraphPtr &func_graph);

// Gets primitive from the given cnode, return nullptr if cnode.inputs[0] is not a primitive.
static PrimitivePtr GetPrimitive(const CNodePtr &cnode) {
  PrimitivePtr prim = nullptr;
  if (cnode != nullptr && !cnode->inputs().empty()) {
    prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  }
  if (prim != nullptr && prim->isa<mindspore::prim::DoSignaturePrimitive>()) {
    auto do_sig = prim->cast<mindspore::prim::DoSignaturePrimitivePtr>();
    auto prim_val = do_sig->function();
    if (prim_val != nullptr && prim_val->isa<Primitive>()) {
      return prim_val->cast<PrimitivePtr>();
    }
    return nullptr;
  }
  return prim;
}

// Gets primitive attribute value as a bool flag.
static bool GetPrimitiveFlag(const PrimitivePtr &prim, const std::string &attr) {
  if (prim != nullptr) {
    auto flag = prim->GetAttr(attr);
    if (flag && flag->isa<BoolImm>()) {
      return GetValue<bool>(flag);
    }
  }
  return false;
}

// Gets func_graph from the given cnode, return nullptr if it is not a func graph call.
static FuncGraphPtr GetFuncGraph(const CNodePtr &cnode) {
  if (cnode != nullptr && !cnode->inputs().empty()) {
    auto value = GetValueNode(cnode->input(0));
    if (value && value->isa<FuncGraph>()) {
      return value->cast<FuncGraphPtr>();
    }
  }
  return nullptr;
}

// Detect effect info by DFS search.
static EffectInfo DetectEffectInfo(const CNodePtr &cnode) {
  auto prim = GetPrimitive(cnode);
  if (prim) {
    // For primitive, get effect info from its attribute.
    bool effect_io = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_IO);
    bool effect_mem = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_MEM);
    return {.detected = true, .memory = effect_mem, .io = effect_io};
  }

  auto func_graph = GetFuncGraph(cnode);
  if (func_graph) {
    return GetEffectInfo(func_graph);
  }

  // TODO: other input[0], e.g. CNode, Parameter
  return {true, false, false};
}

// Gets EffectInfo for CNode.
static EffectInfo GetEffectInfo(const CNodePtr &cnode) {
  auto &effect_info = cnode->GetEffectInfo();
  if (effect_info != nullptr) {
    // Effect info already detected, return it.
    return *effect_info;
  }

  // Detect effect for the cnode, recusively if need.
  EffectInfo info = DetectEffectInfo(cnode);
  if (info.detected) {
    // Save detected info into cnode.
    cnode->SetEffectInfo(info);
  }
  return info;
}

// Gets EffectInfo for func graph.
static EffectInfo GetEffectInfo(const FuncGraphPtr &func_graph) {
  auto &effect_info = func_graph->GetEffectInfo();
  if (effect_info != nullptr) {
    // Effect info already set, return it.
    return *effect_info;
  }

  // To handle recusive graph call, we save effect info
  // with 'detected == false' before search.
  EffectInfo info{false, false, false};
  func_graph->SetEffectInfo(info);
  for (auto &cnode : func_graph->order_list()) {
    auto cnode_effect = GetEffectInfo(cnode);
    // Skip nodes with 'detected == false'.
    if (cnode_effect.detected) {
      info.io = info.io || cnode_effect.io;
      info.memory = info.memory || cnode_effect.memory;
    }
  }
  // Update effect into for the func graph.
  info.detected = true;
  func_graph->SetEffectInfo(info);
  return info;
}

// AutoMonadConverter converts side-effect cnodes into monad form.
class AutoMonadConverter {
 public:
  AutoMonadConverter(const FuncGraphPtr &func_graph) : func_graph_(func_graph) {}
  ~AutoMonadConverter() = default;

  void Run() {
    for (auto &node : func_graph_->order_list()) {
      auto effect_info = GetEffectInfo(node);
      if (effect_info.io || effect_info.memory) {
        Convert(node, effect_info);
      }
    }
    // Clean up after conversion finished.
    func_graph_->ClearIsolateNodes();
    func_graph_->ClearOrderList();
  }

 private:
  void Convert(const CNodePtr &cnode, const EffectInfo &effect_info) {
    std::cout << "Convert mem:" << effect_info.memory << " io:" << effect_info.io << " " << cnode->DebugString()
              << std::endl;
  }

  // The func graph to be converted.
  const FuncGraphPtr &func_graph_;
};

// Entry point of the auto-monad pharse,
// the func_graph should be resolved.
bool AutoMonad(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);

  // Execute auto-monad conversion on all graphs.
  AutoMonadConverter converter(func_graph);
  converter.Run();
  // Convert used sub-graphs.
  for (auto fg : func_graph->func_graphs_used_total()) {
    AutoMonadConverter converter(fg);
    converter.Run();
  }

  // Clear isolate nodes after auto-monad finished.
  auto manager = func_graph->manager();
  if (manager) {
    manager->ClearIsolateNodes();
  }
  return true;
}

}  // namespace mindspore::parse
