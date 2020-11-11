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

// Add or get a monad parameter.
AnfNodePtr AddMonadParameter(const FuncGraphPtr &func_graph, const std::string &name,
                             const abstract::AbstractBasePtr &abs) {
  // Search for existed parameters, return it if found.
  for (auto &node : func_graph->parameters()) {
    auto para = dyn_cast<Parameter>(node);
    if (para == nullptr) {
      continue;
    }
    auto para_abs = para->abstract();
    if (para->name() == name && para_abs && *para_abs == *abs) {
      return para;
    }
  }
  // Create a new parameter if not existed.
  auto para = std::make_shared<Parameter>(func_graph);
  para->set_name(name);
  para->debug_info()->set_name(name);
  para->set_abstract(abs);
  func_graph->add_parameter(para);
  return para;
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

// Gets branch graph from a switch cnode at given input index.
FuncGraphPtr GetSwitchBranch(const CNodePtr &cnode, size_t index) {
  auto branch = GetValueNode<FuncGraphPtr>(cnode->inputs().at(index));
  if (branch == nullptr) {
    MS_LOG(EXCEPTION) << "Invalid switch: " << cnode->DebugString();
  }
  return branch;
}

// Gets branch graphs from a switch cnode.
std::vector<FuncGraphPtr> GetSwitchBranches(const CNodePtr &cnode) {
  constexpr size_t switch_cnode_size = 4;
  constexpr size_t cond_index = 1;
  constexpr size_t true_index = 2;
  constexpr size_t false_index = 3;
  // Check size.
  if (cnode->size() != switch_cnode_size) {
    MS_LOG(EXCEPTION) << "Invalid switch: " << cnode->DebugString();
  }
  // Get condition input.
  auto &cond_node = cnode->inputs().at(cond_index);
  auto cond = GetValueNode<BoolImmPtr>(cond_node);
  if (cond != nullptr) {
    // When the condition is a const bool value,
    // return one of the branches according to the bool value.
    auto branch_index = (cond->value() ? true_index : false_index);
    return {GetSwitchBranch(cnode, branch_index)};
  }
  // Return both branches if condition is not a const bool value.
  return {GetSwitchBranch(cnode, true_index), GetSwitchBranch(cnode, false_index)};
}

// Merge effect info for switch branch graphs.
EffectInfo MergeEffectInfo(const std::vector<FuncGraphPtr> &branches) {
  EffectInfo info = {EffectInfo::kDetected, false, false, false};
  for (auto &branch : branches) {
    EffectInfo branch_info = GetEffectInfo(branch);
    info.memory = (info.memory || branch_info.memory);
    info.io = (info.io || branch_info.io);
    info.load = (info.load || branch_info.load);
  }
  return info;
}

// Add monad parameter to switch branch graphs.
void AddMonadParameter(const std::vector<FuncGraphPtr> &branches, const std::string &name, const AbstractBasePtr &abs) {
  for (auto &branch : branches) {
    (void)AddMonadParameter(branch, name, abs);
  }
}

// Trace effect info for Switch cnode.
EffectInfo TraceSwitchEffectInfo(const CNodePtr &cnode) {
  // Find branches from switch cnode.
  auto branches = GetSwitchBranches(cnode);
  // For some case, only one branch is set.
  if (branches.size() == 1) {
    return GetEffectInfo(branches.front());
  }
  // When both branches are set, merge their effect infos.
  EffectInfo info = MergeEffectInfo(branches);
  // Ensure both branches graph have same monad parameters.
  if (info.memory || info.load) {
    AddMonadParameter(branches, "u", kUMonad->ToAbstract());
  }
  if (info.io) {
    AddMonadParameter(branches, "io", kIOMonad->ToAbstract());
  }
  return info;
}

// Trace a cnode for effect info.
EffectInfo TraceEffectInfo(const CNodePtr &cnode) {
  auto prim = GetPrimitive(cnode);
  if (IsPrimitiveEquals(prim, prim::kPrimSwitch)) {
    // Special handling for Switch primitive.
    return TraceSwitchEffectInfo(cnode);
  }
  // For high-order pritimive such as Partial,
  // we trace effect info from its argument.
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
      info.load = info.load || input_info.load;
    }
  }
  return info;
}

// Return parameter if it is ref type.
ParameterPtr GetRefParameter(const AnfNodePtr &node) {
  auto para = dyn_cast<Parameter>(node);
  if (para == nullptr) {
    return nullptr;
  }
  if (auto abs = para->abstract(); (abs != nullptr) && abs->isa<abstract::AbstractRef>()) {
    return para;
  }
  return nullptr;
}

// Return true if cnode has ref parameter input.
bool HasRefParameter(const CNodePtr &cnode) {
  // keep Ref as Ref for some primitives: RefToEmbed;
  if (IsPrimitiveCNode(cnode, prim::kPrimRefToEmbed)) {
    return false;
  }
  if (cnode && cnode->size() > 1) {
    for (size_t i = 1; i < cnode->size(); ++i) {
      if (GetRefParameter(cnode->input(i)) != nullptr) {
        return true;
      }
    }
  }
  return false;
}

// For call node, returns effect info of the callee graph.
EffectInfo GetCallEffectInfo(const CNodePtr &cnode) {
  constexpr size_t min_call_node_size = 2;
  if (cnode->size() < min_call_node_size) {
    MS_LOG(EXCEPTION) << "Invalid call node: " << cnode->DebugString();
  }
  auto func_graph = GetValueNode<FuncGraphPtr>(cnode->inputs().at(1));
  if (func_graph == nullptr) {
    MS_LOG(EXCEPTION) << "Invalid call node: " << cnode->DebugString();
  }
  return GetEffectInfo(func_graph);
}

// Detect effect info by depth first search.
EffectInfo DetectEffectInfo(const CNodePtr &cnode) {
  // For primitive, get effect info from its attributes and inputs.
  auto prim = GetPrimitive(cnode);
  if (prim) {
    // Skip 'return' cnode.
    if (IsPrimitiveEquals(prim, prim::kPrimReturn)) {
      return {EffectInfo::kDetected, false, false, false};
    }
    // Special handling for 'call' cnode.
    if (IsPrimitiveEquals(prim, prim::kPrimCall)) {
      return GetCallEffectInfo(cnode);
    }
    auto info = GetEffectInfo(prim);
    if (!info.memory) {
      // For primitive calls, if no memory effects but
      // Ref parameter used, we will insert 'load' before them.
      info.load = HasRefParameter(cnode);
    }
    return info;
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
    // Merge effect info from detected nodes, skip not detected ones.
    if (cnode_effect.state == EffectInfo::kDetected) {
      info.memory = info.memory || cnode_effect.memory;
      info.io = info.io || cnode_effect.io;
      info.load = info.load || cnode_effect.load;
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
  AutoMonadConverter(const FuncGraphPtr &func_graph, bool top)
      : func_graph_(func_graph), manager_(func_graph->manager()), top_(top) {}

  ~AutoMonadConverter() = default;

  void Run() {
    // For functions that simply call another function,
    // UpdateState and Depend is not required.
    bool update_state = !IsSimpleCall();

    EffectInfo func_graph_effect_info;
    // Check all cnodes in order list.
    for (auto &cnode : func_graph_->order_list()) {
      auto info = GetEffectInfo(cnode);
      // Handle cnode with memory side effects.
      if (info.memory) {
        HandleMemoryEffects(cnode, update_state);
      } else if (info.load) {
        // If no memory side effects, handle load if need.
        HandleLoad(cnode, update_state);
      }

      // Handle cnode with IO side effects.
      if (info.io) {
        HandleIoEffects(cnode, update_state);
      }
      // Update effect info in FuncGraph from cnode;
      if (info.state == EffectInfo::kDetected) {
        func_graph_effect_info.memory = info.memory || func_graph_effect_info.memory;
        func_graph_effect_info.io = info.io || func_graph_effect_info.io;
        func_graph_effect_info.load = info.load || func_graph_effect_info.load;
      }
    }
    // Update effect into for the func graph.
    func_graph_effect_info.state = EffectInfo::kDetected;
    func_graph_->SetEffectInfo(func_graph_effect_info);
    // Insert Depend nodes for states if required.
    if (update_state) {
      InsertStateDepends();
    }

    // Clean up after conversion finished.
    func_graph_->ClearIsolateNodes();
    func_graph_->ClearOrderList();
  }

 private:
  //
  // Convert cnode with memory side effect to monad form,
  // from:
  //    output = func(input)
  // to:
  //    output = func(input, u)
  //    u = UpdateState(u, output) # if update_state is true
  //
  void HandleMemoryEffects(const CNodePtr &cnode, bool update_state) {
    auto &u = GetUniverse();
    AddMonadInput(cnode, u);
    if (update_state) {
      u_ = UpdateState(u, cnode);
    }
  }

  //
  // Convert cnode with io side effect to monad form,
  // from:
  //    output = func(input)
  // to:
  //    output = func(input, io)
  //    io = UpdateState(io, output) # if update_state is true
  //
  void HandleIoEffects(const CNodePtr &cnode, bool update_state) {
    auto &io = GetIoState();
    AddMonadInput(cnode, io);
    if (update_state) {
      io_ = UpdateState(io, cnode);
    }
  }

  void HandleLoad(const CNodePtr &cnode, bool update_state) {
    auto value = GetValueNode(cnode->input(0));
    // For primitives like J(f) or Partial(f, x) which propagate side effect, load is used inside
    // the func_graph f.
    if (value && value->isa<Primitive>() && !GetSideEffectPropagate(value->cast<PrimitivePtr>())) {
      // For primitive calls that used Ref[Parameter] as input,
      // insert loads for them.
      InsertLoads(cnode, update_state);
    } else {
      // For non-primitive calls, load is used inside the callee,
      // We do not insert load for it but handle it as a side
      // effects cnode.
      HandleMemoryEffects(cnode, update_state);
    }
  }

  void InsertLoads(const CNodePtr &cnode, bool update_state) {
    // Search parameters to insert loads, combine repeated parameters.
    std::map<ParameterPtr, std::vector<size_t>> loads;
    for (size_t i = 1; i < cnode->size(); ++i) {
      auto para = GetRefParameter(cnode->input(i));
      if (para) {
        loads[para].push_back(i);
      }
    }
    // Insert loads if required.
    for (auto &load : loads) {
      InsertLoad(cnode, load.first, load.second, update_state);
    }
  }

  //
  // Insert load for primitive calls that read Parameter,
  // from:
  //    output = Prim(input, self.para)
  // to:
  //    p = Load(self.para, u)
  //    output = Prim(input, p)
  //    u = UpdateState(u, output) # if update_state is true
  //
  void InsertLoad(const CNodePtr &cnode, const ParameterPtr &para, const std::vector<size_t> &indexes,
                  bool update_state) {
    // Create Load cnode.
    auto u = GetUniverse();
    auto load = NewValueNode(prim::kPrimLoad);
    auto load_cnode = func_graph_->NewCNode({load, para, u});
    // Load from Ref[Tensor] to Tensor.
    auto ref_abs = dyn_cast<abstract::AbstractRef>(para->abstract());
    MS_EXCEPTION_IF_NULL(ref_abs);
    load_cnode->set_abstract(ref_abs->CloneAsTensor());
    // Replace inputs with the load cnode.
    for (auto index : indexes) {
      manager_->SetEdge(cnode, index, load_cnode);
    }
    if (update_state) {
      // Update state if required.
      u_ = UpdateState(u, load_cnode);
    }
  }

  // Add or replace monad input.
  void AddMonadInput(const CNodePtr &cnode, const AnfNodePtr &monad) {
    constexpr size_t max_monad_inputs = 2;
    auto monad_abs = monad->abstract();
    auto &inputs = cnode->inputs();
    int last = static_cast<int>(inputs.size()) - 1;
    int stop = last - max_monad_inputs;
    // Search monad in inputs, replace it if found.
    for (int i = last; i > 0 && i > stop; --i) {
      size_t index = static_cast<size_t>(i);
      auto input_abs = inputs[index]->abstract();
      if (input_abs && *input_abs == *monad_abs) {
        manager_->SetEdge(cnode, i, monad);
        return;
      }
    }
    // If monad not found in inputs, add a monad input.
    manager_->AddEdge(cnode, monad);
  }

  void InsertStateDepends() {
    if (u_) {
      // Insert Depend node for UMonad,
      // Gradient is required for memory side effects.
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
    // Insert Depend node and set it as output.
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
        u_->set_abstract(kUMonad->ToAbstract());
      } else {
        u_ = AddMonadParameter(func_graph_, "u", kUMonad->ToAbstract());
      }
    }
    return u_;
  }

  AnfNodePtr &GetIoState() {
    if (io_ == nullptr) {
      if (top_) {
        io_ = NewValueNode(kIOMonad);
        io_->set_abstract(kIOMonad->ToAbstract());
      } else {
        io_ = AddMonadParameter(func_graph_, "io", kIOMonad->ToAbstract());
      }
    }
    return io_;
  }

  // Retrun true if this func graph simply call another function, such as:
  //   def simple_func(args):
  //       return another_func(args)
  bool IsSimpleCall() {
    constexpr size_t simple_call_size = 2;
    auto &order_list = func_graph_->order_list();
    return (order_list.size() == simple_call_size) && (func_graph_->output() == *order_list.begin());
  }

  // The func graph to be converted.
  const FuncGraphPtr &func_graph_;

  // The func graph manager, used for graph edge update.
  FuncGraphManagerPtr manager_;

  // True if converting top graph.
  const bool top_;

  // Current memory state node, null if no memory side effects.
  AnfNodePtr u_;

  // Current IO state node, null if no IO side effects.
  AnfNodePtr io_;
};  // class AutoMonadConverter

}  // namespace

// Entry point of the auto-monad phase,
// the func_graph should be resolved and infer is done.
bool AutoMonad(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(func_graph->manager());

  // Execute auto-monad conversion on top graph.
  AutoMonadConverter converter(func_graph, true);
  converter.Run();
  // Convert used sub-graphs.
  for (auto &fg : func_graph->func_graphs_used_total()) {
    AutoMonadConverter converter(fg, false);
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
