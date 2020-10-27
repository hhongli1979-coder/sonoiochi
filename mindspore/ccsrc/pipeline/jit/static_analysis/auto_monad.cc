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

#include "pipeline/jit/static_analysis/auto_monad.h"
#include "pipeline/jit/parse/resolve.h"
#include "frontend/operator/ops.h"
#include "utils/flags.h"
#include "base/core_ops.h"
#include "abstract/abstract_value.h"

namespace mindspore::pipeline {

namespace {  // namespace anonymous

// Forward declare here because they call each other recusively.
EffectInfo GetEffectInfo(const CNodePtr &cnode);
EffectInfo GetEffectInfo(const FuncGraphPtr &func_graph);
EffectInfo TraceEffectInfo(const AnfNodePtr &node);
EffectInfo TraceEffectInfo(const CNodePtr &cnode);
EffectInfo TraceEffectInfo(const ParameterPtr &para);

// Gets primitive if the node is a primitive value node.
PrimitivePtr GetPrimitive(const AnfNodePtr &node) {
  PrimitivePtr prim = GetValueNode<PrimitivePtr>(node);
  auto do_sig = dyn_cast<mindspore::prim::DoSignaturePrimitive>(prim);
  if (do_sig) {
    auto val = do_sig->function();
    return dyn_cast<Primitive>(val);
  }
  return prim;
}

// Gets primitive from the given cnode, return nullptr if cnode.inputs[0] is not a primitive.
PrimitivePtr GetPrimitive(const CNodePtr &cnode) {
  if (cnode == nullptr || cnode->inputs().empty()) {
    return nullptr;
  }
  return GetPrimitive(cnode->input(0));
}

// Gets primitive attribute value as a bool flag.
bool GetPrimitiveFlag(const PrimitivePtr &prim, const std::string &attr) {
  if (prim != nullptr) {
    auto flag = prim->GetAttr(attr);
    if (flag && flag->isa<BoolImm>()) {
      return GetValue<bool>(flag);
    }
  }
  return false;
}

// Gets effect info from a primitive by its attributes.
EffectInfo GetEffectInfo(const PrimitivePtr &prim) {
  bool mem = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_MEM);
  bool io = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_IO);
  return {EffectInfo::kDetected, mem, io, false};
}

// Gets func_graph from the given cnode, return nullptr if it is not a func graph call.
FuncGraphPtr GetFuncGraph(const CNodePtr &cnode) {
  if (cnode != nullptr && !cnode->inputs().empty()) {
    return GetValueNode<FuncGraphPtr>(cnode->input(0));
  }
  return nullptr;
}

using ClassTypePtr = std::shared_ptr<parse::ClassType>;

// Gets class_type from the given cnode->inputs[0].
ClassTypePtr GetClassType(const CNodePtr &cnode) {
  if (cnode && !cnode->inputs().empty()) {
    auto apply = cnode->input(0);
    auto apply_cnode = dyn_cast<CNode>(apply);
    if (apply_cnode && !apply_cnode->inputs().empty()) {
      return GetValueNode<ClassTypePtr>(apply_cnode->input(0));
    }
  }
  return nullptr;
}

// Gets side effect propagate attribute value from a ClassType object.
int GetSideEffectPropagate(const ClassTypePtr &class_type) {
  if (class_type) {
    auto obj = class_type->obj();
    if (py::hasattr(obj, GRAPH_FLAG_SIDE_EFFECT_PROPAGATE)) {
      auto value = py::getattr(obj, GRAPH_FLAG_SIDE_EFFECT_PROPAGATE);
      return value.cast<int>();
    }
  }
  return 0;
}

// Gets first input as cnode from the given cnode,
// return null if input[0] is not a cnode.
CNodePtr GetFuncCNode(const CNodePtr &cnode) {
  if (cnode != nullptr && !cnode->inputs().empty()) {
    return cnode->input(0)->cast<CNodePtr>();
  }
  return nullptr;
}

// Gets first input as function parameter from the given cnode,
// return null if input[0] is not a parameter.
ParameterPtr GetFuncParameter(const CNodePtr &cnode) {
  if (cnode != nullptr && !cnode->inputs().empty()) {
    return dyn_cast<Parameter>(cnode->input(0));
  }
  return nullptr;
}

// Gets 'side_effect_propagate' attribute value from a primitive.
int GetSideEffectPropagate(const PrimitivePtr &prim) {
  if (prim) {
    auto attr = prim->GetAttr(GRAPH_FLAG_SIDE_EFFECT_PROPAGATE);
    if (attr && (attr->isa<Int32Imm>() || attr->isa<Int64Imm>())) {
      return GetValue<int>(attr);
    }
  }
  return 0;
}

// Trace a cnode for effect info.
EffectInfo TraceEffectInfo(const CNodePtr &cnode) {
  // For high-order pritimive such as Partial,
  // we trace effect info from its argument.
  auto prim = GetPrimitive(cnode);
  int index = GetSideEffectPropagate(prim);
  if (index > 0 && index < static_cast<int>(cnode->size())) {
    return TraceEffectInfo(cnode->input(static_cast<size_t>(index)));
  }

  // For func graph calls, we trace effect info from its output.
  auto called_graph = GetFuncGraph(cnode);
  if (called_graph) {
    return TraceEffectInfo(called_graph->output());
  }

  //
  // For ClassType as the input[0], if it is a primitive class
  // with 'side_effect_propagate' attribute, we trace side effect
  // from its argument indxed by the attribute value.
  //
  // e.g.:
  //     setpara = P.Partial()(P.Assign, self.para)
  //     setpara(x)
  //
  auto class_type = GetClassType(cnode);
  if (class_type) {
    int index = GetSideEffectPropagate(class_type);
    if (index > 0 && index < static_cast<int>(cnode->size())) {
      return TraceEffectInfo(cnode->input(static_cast<size_t>(index)));
    }
  }

  // Otherwise, no side effect found and stop trace.
  return {EffectInfo::kDetected, false, false, false};
}

// Trace an ANFNode for effect info.
EffectInfo TraceEffectInfo(const AnfNodePtr &node) {
  if (node) {
    // Trace cnode.
    auto cnode = node->cast<CNodePtr>();
    if (cnode) {
      return TraceEffectInfo(cnode);
    }

    // Trace parameter.
    auto para = node->cast<ParameterPtr>();
    if (para) {
      return TraceEffectInfo(para);
    }

    // Trace primitive.
    auto prim = GetPrimitive(node);
    if (prim) {
      return GetEffectInfo(prim);
    }

    // Trace func graph.
    auto value_node = node->cast<ValueNodePtr>();
    if (value_node && value_node->value()) {
      auto graph = value_node->value()->cast<FuncGraphPtr>();
      if (graph) {
        return GetEffectInfo(graph);
      }
      // Something is wrong if we reached here.
      MS_LOG(WARNING) << "EffectInfo untraceable: " << value_node->DebugString() << std::endl;
    }
  }

  // Otherwise, no side effects.
  return {EffectInfo::kDetected, false, false, false};
}

int GetParameterIndex(const FuncGraphPtr &func_graph, const ParameterPtr &para) {
  int index = 0;
  for (auto &parameter : func_graph->parameters()) {
    if (para == parameter) {
      return index;
    }
    ++index;
  }
  MS_LOG(EXCEPTION) << "Parameter not found: " << (para ? para->DebugString() : "<null>") << std::endl;
}

// Trace effect info from function parameter.
EffectInfo TraceEffectInfo(const ParameterPtr &para) {
  EffectInfo info{EffectInfo::kDetected, false, false, false};
  auto func_graph = para->func_graph();
  if (func_graph == nullptr) {
    return info;
  }
  // Find index of the parameter, starts from 0.
  const int para_index = GetParameterIndex(func_graph, para);
  const size_t input_index = static_cast<size_t>(para_index) + 1;
  // Search user cnodes of the func graph.
  auto &users = func_graph->func_graph_cnodes_index();
  for (auto &user : users) {
    auto use_index = user.first->second;
    if (use_index != 0) {
      // Skip non-caller usage.
      continue;
    }
    // Caller cnode.
    auto cnode = dyn_cast<CNode>(user.first->first);
    if (cnode && input_index < cnode->size()) {
      // Merge caller input effect info.
      auto input_info = TraceEffectInfo(cnode->input(input_index));
      info.memory = info.memory || input_info.memory;
      info.io = info.io || input_info.io;
    }
  }
  return info;
}

bool IsRefParameter(const AnfNodePtr &node) {
  auto para = dyn_cast<Parameter>(node);
  return para && para->abstract() && para->abstract()->isa<abstract::AbstractRef>();
}

bool HasRefParameter(const CNodePtr &cnode) {
  if (cnode && cnode->size() > 1) {
    auto func_graph = cnode->func_graph();
    for (size_t i = 1; i < cnode->size(); ++i) {
      if (IsRefParameter(cnode->input(i))) {
        return true;
      }
    }
  }
  return false;
}

// Detect effect info by depth first search.
EffectInfo DetectEffectInfo(const CNodePtr &cnode) {
  // For primitive, get effect info from its attribute.
  auto prim = GetPrimitive(cnode);
  if (prim) {
    return GetEffectInfo(prim);
  }

  // For func graph, detect effect info by its children cnodes.
  auto func_graph = GetFuncGraph(cnode);
  if (func_graph) {
    return GetEffectInfo(func_graph);
  }

  // When input[0] is a cnode, it is a function returned from
  // a high-order function call, we trace it by return value.
  auto func_cnode = GetFuncCNode(cnode);
  if (func_cnode) {
    return TraceEffectInfo(func_cnode);
  }

  // When input[0] is a parameter, it is a function parameter for
  // the high-order function, we trace it by caller.
  auto func_para = GetFuncParameter(cnode);
  if (func_para) {
    return TraceEffectInfo(func_para);
  }

  return {EffectInfo::kDetected, false, false, false};
}

// Gets EffectInfo for CNode.
EffectInfo GetEffectInfo(const CNodePtr &cnode) {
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
EffectInfo GetEffectInfo(const FuncGraphPtr &func_graph) {
  auto &effect_info = func_graph->GetEffectInfo();
  if (effect_info.state != EffectInfo::kUnknown) {
    // Effect info already set, return it.
    return effect_info;
  }

  // To handle recusive graph call, we set effect info
  // to 'kDetecting' state before search.
  EffectInfo info{EffectInfo::kDetecting, false, false, false};
  func_graph->SetEffectInfo(info);
  for (auto &cnode : func_graph->order_list()) {
    auto cnode_effect = GetEffectInfo(cnode);
    // Check detected nodes, skip not detected ones.
    if (cnode_effect.state == EffectInfo::kDetected) {
      info.memory = info.memory || cnode_effect.memory || cnode_effect.load;
      info.io = info.io || cnode_effect.io;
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
    constexpr size_t simple_func_cnodes = 2;
    auto &order_list = func_graph_->order_list();
    if (order_list.size() <= simple_func_cnodes) {
      // For simple functions, such as:
      //   def small_func(args):
      //     return call_another_func(args)
      // UpdateState and Depend is not required, we simply add
      // state inputs to cnode if it has side effects.
      for (auto &cnode : func_graph_->order_list()) {
        auto effect_info = GetEffectInfo(cnode);
        InsertLoads(cnode);
        if (effect_info.io || effect_info.memory) {
          SimpleConvert(cnode, effect_info);
        }
      }
    } else {
      // Check all cnodes from order list, if cnode has side effects,
      // convert it to monad form.
      for (auto &cnode : func_graph_->order_list()) {
        auto effect_info = GetEffectInfo(cnode);
        InsertLoads(cnode);
        if (effect_info.io || effect_info.memory) {
          Convert(cnode, effect_info);
        }
      }
      // Insert Depend nodes for states.
      InsertStateDepends();
    }
    // // Clean up after conversion finished.
    func_graph_->ClearIsolateNodes();
    func_graph_->ClearOrderList();
  }

 private:
  // Only add state inputs for side effects nodes.
  void SimpleConvert(const CNodePtr &cnode, const EffectInfo &info) {
    if (info.memory) {
      auto &u = GetUniverse();
      AddMonadInput(cnode, u);
    }
    if (info.io) {
      auto &io = GetIoState();
      AddMonadInput(cnode, io);
    }
  }

  // Convert single side effect cnode,
  // from:
  //    output = func(input)
  // to:
  //    output = func(input, u)
  //    u = UpdateState(u, output)
  void Convert(const CNodePtr &cnode, const EffectInfo &info) {
    // Convert for memory side effects.
    if (info.memory) {
      auto &u = GetUniverse();
      AddMonadInput(cnode, u);
      u_ = UpdateState(u, cnode);
    }
    // Convert for IO side e)ffects.
    if (info.io) {
      auto &io = GetIoState();
      AddMonadInput(cnode, io);
      io_ = UpdateState(io, cnode);
    }
  }

  // Add or replace monad input.
  void AddMonadInput(const CNodePtr &cnode, const AnfNodePtr &monad) {
    constexpr size_t max_monad_inputs = 2;
    auto monad_abs = monad->abstract();
    auto &inputs = cnode->inputs();
    int last = static_cast<int>(inputs.size()) - 1;
    int stop = last - max_monad_inputs;
    auto mng = cnode->func_graph()->manager();
    // Search monad in inputs, replace it if found.
    for (int i = last; i > 0 && i > stop; --i) {
      size_t index = static_cast<size_t>(i);
      auto input_abs = inputs[index]->abstract();
      if (input_abs && *input_abs == *monad_abs) {
        if (mng != nullptr) {
          mng->Replace(inputs[index], monad);
        } else {
          cnode->set_input(index, monad);
        }
        return;
      }
    }
    // If monad not found in inputs, add a monad input.
    if (mng != nullptr) {
      mng->AddEdge(cnode, monad);
    } else {
      cnode->add_input(monad);
    }
  }

  void InsertLoads(const CNodePtr &cnode) {
    if (HasRefParameter(cnode)) {
      for (size_t i = 1; i < cnode->size(); ++i) {
        if (IsRefParameter(cnode->input(i))) {
          auto para = dyn_cast<Parameter>(cnode->input(i));
          return InsertLoad(cnode, para, i);
        }
      }
    }
  }

  void InsertLoad(const CNodePtr &cnode, const ParameterPtr &para, size_t index) {
    // TODO
    // std::cout << "InsertLoad: " << cnode->DebugString() << " para: " << para->ToString() << " index:" << index <<
    // std::endl;
  }

  void InsertStateDepends() {
    if (u_) {
      InsertStateDepend(u_, true);
    }
    if (io_) {
      // No gradient required for IO operations.
      InsertStateDepend(io_, false);
    }
  }

  void InsertStateDepend(const AnfNodePtr &state, bool require_grad) {
    auto return_value = GetReturnValueNode();
    AnfNodePtr dependancy = state;
    if (!require_grad) {
      // Insert a StopGradient node if no gradient required.
      auto stop_grad = NewValueNode(prim::kPrimStopGradient);
      auto stop_grad_cnode = func_graph_->NewCNode({stop_grad, state});
      stop_grad_cnode->set_abstract(state->abstract());
      dependancy = stop_grad_cnode;
    }
    auto depend = NewValueNode(prim::kPrimDepend);
    auto depend_cnode = func_graph_->NewCNode({depend, return_value, dependancy});
    depend_cnode->set_abstract(return_value->abstract());
    func_graph_->set_output(depend_cnode);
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
    auto update_state_cnode = func_graph_->NewCNode({update_state, state, cnode});
    update_state_cnode->set_abstract(state->abstract());
    return update_state_cnode;
  }

  AnfNodePtr &GetUniverse() {
    if (u_ == nullptr) {
      if (top_) {
        u_ = NewValueNode(kUMonad);
      } else {
        u_ = AddParameter("u");
      }
      u_->set_abstract(kUMonad->ToAbstract());
    }
    return u_;
  }

  AnfNodePtr &GetIoState() {
    if (io_ == nullptr) {
      if (top_) {
        io_ = NewValueNode(kIOMonad);
      } else {
        io_ = AddParameter("io");
      }
      io_->set_abstract(kIOMonad->ToAbstract());
    }
    return io_;
  }

  ParameterPtr AddParameter(const std::string &name) {
    auto para = std::make_shared<Parameter>(func_graph_);
    para->set_name(name);
    para->debug_info()->set_name(name);
    func_graph_->add_parameter(para);
    return para;
  }

  // The func graph to be converted.
  const FuncGraphPtr &func_graph_;

  // True if converting top graph.
  const bool top_;

  // Current memory state node, null if no memory side effects.
  AnfNodePtr u_;

  // Current IO state node, null if no IO side effects.
  AnfNodePtr io_;
};  // class AutoMonadConverter

}  // namespace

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

}  // namespace mindspore::pipeline
