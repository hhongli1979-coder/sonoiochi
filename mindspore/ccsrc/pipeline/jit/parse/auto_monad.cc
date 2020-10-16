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
#include "frontend/operator/ops.h"
#include "utils/flags.h"
#include "base/core_ops.h"

namespace mindspore::parse {

// Forward declare here because they call each other recusively.
static EffectInfo GetEffectInfo(const CNodePtr &cnode);
static EffectInfo GetEffectInfo(const FuncGraphPtr &func_graph);

// Gets primitive from the given cnode, return nullptr if cnode.inputs[0] is not a primitive.
static PrimitivePtr GetPrimitive(const CNodePtr &cnode) {
  if (cnode == nullptr || cnode->inputs().empty()) {
    return nullptr;
  }
  PrimitivePtr prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  if (prim == nullptr) {
    return nullptr;
  }
  auto do_sig = prim->cast<mindspore::prim::DoSignaturePrimitivePtr>();
  if (do_sig) {
    auto val = do_sig->function();
    if (val == nullptr) {
      return nullptr;
    }
    return val->cast<PrimitivePtr>();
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

// Detect effect info by depth first search.
static EffectInfo DetectEffectInfo(const CNodePtr &cnode) {
  // For primitive, get effect info from its attribute.
  auto prim = GetPrimitive(cnode);
  if (prim) {
    bool effect_io = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_IO);
    bool effect_mem = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_MEM);
    return {EffectInfo::kDetected, .memory = effect_mem, .io = effect_io};
  }

  // For func graph, detect effect info by its children cnodes.
  auto func_graph = GetFuncGraph(cnode);
  if (func_graph) {
    return GetEffectInfo(func_graph);
  }

  // TODO: other input[0], e.g. CNode, Parameter
  return {EffectInfo::kDetected, false, false};
}

// Gets EffectInfo for CNode.
static EffectInfo GetEffectInfo(const CNodePtr &cnode) {
  auto &effect_info = cnode->GetEffectInfo();
  if (effect_info.state != EffectInfo::kUnknown) {
    // Effect info already set, return it.
    return effect_info;
  }

  // Detect effect info for the cnode.
  EffectInfo info = DetectEffectInfo(cnode);
  if (effect_info.state == EffectInfo::kDetected) {
    // Save detected info into cnode.
    cnode->SetEffectInfo(info);
  }
  return info;
}

// Gets EffectInfo for func graph.
static EffectInfo GetEffectInfo(const FuncGraphPtr &func_graph) {
  auto &effect_info = func_graph->GetEffectInfo();
  if (effect_info.state != EffectInfo::kUnknown) {
    // Effect info already set, return it.
    return effect_info;
  }

  // To handle recusive graph call, we set effect info
  // to 'kDetecting' state before search.
  EffectInfo info{EffectInfo::kDetecting, false, false};
  func_graph->SetEffectInfo(info);
  for (auto &cnode : func_graph->order_list()) {
    auto cnode_effect = GetEffectInfo(cnode);
    // Check detected nodes, skip not detected ones.
    if (cnode_effect.state == EffectInfo::kDetected) {
      info.io = info.io || cnode_effect.io;
      info.memory = info.memory || cnode_effect.memory;
    }
  }
  // Update effect into for the func graph.
  info.state = EffectInfo::kDetected;
  func_graph->SetEffectInfo(info);
  return info;
}

// --------------------------------------------------------------------
// AutoMonadConverter converts side-effect cnodes into monad form.
// --------------------------------------------------------------------
class AutoMonadConverter {
 public:
  AutoMonadConverter(const FuncGraphPtr &func_graph, bool top = false) : func_graph_(func_graph), top_(top) {}
  ~AutoMonadConverter() = default;

  void Run() {
    // Check all cnodes from order list, if cnode has side effects,
    // convert it to monad form.
    for (auto &node : func_graph_->order_list()) {
      auto effect_info = GetEffectInfo(node);
      if (effect_info.io || effect_info.memory) {
        Convert(node, effect_info);
      }
    }

    // Insert Depend nodes for states.
    InsertStateDepends();

    // Clean up after conversion finished.
    func_graph_->ClearIsolateNodes();
    func_graph_->ClearOrderList();
  }

 private:
  // Convert single cnode.
  void Convert(const CNodePtr &cnode, const EffectInfo &info) {
    // Convert for memory side effects.
    if (info.memory) {
      auto &u = GetUniverse();
      cnode->add_input(u);
      u_ = UpdateState(u, cnode);
    }

    // Convert for IO side effects.
    if (info.io) {
      auto &io = GetIoState();
      cnode->add_input(io);
      io_ = UpdateState(io, cnode);
    }
  }

  void InsertStateDepends() {
    if (u_) {
      InsertStateDepend(u_, true);
    }
    if (io_) {
      // No gradient need for IO functions.
      InsertStateDepend(io_, false);
    }
  }

  void InsertStateDepend(const AnfNodePtr &state, bool need_gradient) {
    auto return_node = GetReturnValueNode();
    auto depend = NewValueNode(prim::kPrimDepend);
    if (need_gradient) {
      auto output = func_graph_->NewCNode({depend, return_node, state});
      func_graph_->set_output(output, true);
    } else {
      auto stop_gradient = NewValueNode(prim::kPrimStopGradient);
      auto stop_node = func_graph_->NewCNode({stop_gradient, state});
      auto output = func_graph_->NewCNode({depend, return_node, stop_node});
      func_graph_->set_output(output, true);
    }
  }

  AnfNodePtr GetReturnValueNode() {
    auto return_node = func_graph_->get_return();
    if (return_node && return_node->inputs().size() > 1) {
      return return_node->input(1);
    }
    return NewValueNode(kNone);
  }

  AnfNodePtr UpdateState(const AnfNodePtr &state, const CNodePtr &cnode) {
    auto update_state = NewValueNode(prim::kPrimUpdateState);
    return func_graph_->NewCNode({update_state, state, cnode});
  }

  AnfNodePtr &GetUniverse() {
    if (u_ == nullptr) {
      if (top_) {
        u_ = NewValueNode("u");  // TODO: NewStateNode
      } else {
        u_ = AddParameter("u");
      }
    }
    return u_;
  }

  AnfNodePtr &GetIoState() {
    if (io_ == nullptr) {
      if (top_) {
        io_ = NewValueNode("io");  // TODO: NewStateNode
      } else {
        io_ = AddParameter("io");
      }
    }
    return io_;
  }

  ParameterPtr AddParameter(const std::string &name) {
    auto para = std::make_shared<Parameter>(func_graph_);
    MS_EXCEPTION_IF_NULL(para);
    para->set_name(name);
    para->debug_info()->set_name(name);
    func_graph_->add_parameter(para);
    return para;
  }

  // The func graph to be converted.
  const FuncGraphPtr &func_graph_;

  // True if this is the top graph.
  const bool top_;

  AnfNodePtr u_;
  AnfNodePtr io_;
};

// Entry point of the auto-monad pharse,
// the func_graph should be resolved.
bool AutoMonad(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);

  // Execute auto-monad conversion on top graph.
  AutoMonadConverter converter(func_graph, true);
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
