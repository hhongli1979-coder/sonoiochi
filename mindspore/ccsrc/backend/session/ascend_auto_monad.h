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
#ifndef MINDSPORE_CCSRC_BACKEND_SESSION_ASCEND_AUTO_MONAD_H
#define MINDSPORE_CCSRC_BACKEND_SESSION_ASCEND_AUTO_MONAD_H

#include "backend/session/kernel_graph.h"

namespace mindspore {
namespace session {

struct CallBranch {
  KernelGraphPtr graph;
  std::vector<AnfNodePtr> args;
};

struct CallSite {
  // Call/Switch/SwitchLayer
  CNodePtr cnode;
  // CNode after transferring to LabelGoto/LabelSwitch/LabelSet.
  CNodePtr conversion_cnode;
  // The last monad before call.
  AnfNodePtr last_monad = nullptr;
  // Branch graph called.
  std::vector<CallBranch> callees;
  // Parameter for return value.
  AnfNodePtr out_param = nullptr;
  // Label id for return.
  uint32_t return_label = kNoLabel;
  // Label param to index map.
  std::map<AnfNodePtr, uint32_t> label_indexes;
  // True if this is a recursive call.
  bool recursive = false;
  // True if this is a tail call.
  bool tail = false;
  // True if this call is a disable tail-opt call.
  bool disable_tail = false;
};

struct ReturnPoint {
  CallSite *call_site = nullptr;
};

struct CallInfo {
  // Call sites in current graph.
  std::vector<CallSite> call_sites;
  // Return points of current graph.
  std::vector<ReturnPoint> return_points;
  // Parameter to store label index, if there are
  // multi return points, this should be set.
  AnfNodePtr label_param = nullptr;
  // Return monad.
  AnfNodePtr return_monad_ = nullptr;
  // True if current graph is involved with recursive calls.
  bool recursive = false;
};

//
// ParameterPool cache parameters by its abstract, so that we can reuse
// parameter with same abstract to store return values.
//
class ParameterPool {
 public:
  explicit ParameterPool(const KernelGraphPtr &top_graph) : top_graph_(top_graph) {}
  ~ParameterPool() = default;

  // Create or get a parameter from pool with the given abstract.
  AnfNodePtr GetParameter(const abstract::AbstractBasePtr &abs);

 private:
  // The top graph.
  const KernelGraphPtr &top_graph_;
  // Cached parameters.
  std::vector<AnfNodePtr> paras_;
};

//
// Base class for context.
//
class BaseContext {
 public:
  void MarkVisited(const KernelGraphPtr &kg) { visited_graphs_.insert(kg); }
  bool IsVisited(const KernelGraphPtr &kg) const { return visited_graphs_.find(kg) != visited_graphs_.end(); }
  const std::set<KernelGraphPtr> &visited_graphs() const { return visited_graphs_; }
  void ClearVisited() { visited_graphs_.clear(); }
  virtual ~BaseContext() {}

 private:
  std::set<KernelGraphPtr> visited_graphs_;
};

//
// AscendAutoMonadContext holds some shared states during auto-monad.
//
class AscendAutoMonadContext : public BaseContext {
 public:
  explicit AscendAutoMonadContext(const KernelGraphPtr &kg) : top_graph_(kg), param_pool_(kg) {}
  ~AscendAutoMonadContext() = default;

  // Label id start from 1, and increased by 1 for each new id.
  uint32_t NewLabel() { return label_id_++; }
  // Current label id, also the number of label ids we currently used.
  uint32_t CurrentLabel() const { return label_id_; }
  // Create a new parameter.
  // Output parameters are all created on top graph.
  AnfNodePtr CreateParameter(const AbstractBasePtr &abs);
  // Get or create a temporary parameter for the given abstract.
  AnfNodePtr GetTempParameter(const AbstractBasePtr &abs) { return param_pool_.GetParameter(abs); }
  const KernelGraphPtr &TopGraph() const { return top_graph_; }
  // Has already created an stack.
  const bool HasInitedStack() const { return inited_stack_; }
  // Set flag to indicate whether has already created an stack or not.
  void SetInitedStack(bool flag) { inited_stack_ = flag; }
  // The graphs has recursion.
  bool HasRecursiveCall() const { return has_recursive_call_; }
  // The graphs has subgraph multi-call.
  bool HasSubgraphMultiCall() const { return has_subgraph_multicall_; }
  // set flag to indicate whether has recursion.
  void SetRecursiveCall(bool flag) { has_recursive_call_ = flag; }
  // set flag to indicate whether has multi-call.
  void SetSubGraphMultiCall(bool flag) { has_subgraph_multicall_ = flag; }

  // Map kernel_graph to its call info.
  OrderedMap<KernelGraphPtr, CallInfo> call_info_map;

 private:
  // The top graph.
  const KernelGraphPtr &top_graph_;
  // The parameter pool that cache parameters for return value.
  ParameterPool param_pool_;
  // Current label id.
  uint32_t label_id_ = 0;
  // Create an stack for multi-call and non-tail recursion.
  bool inited_stack_ = false;
  // The graphs has recursion or not.
  bool has_recursive_call_ = false;
  // The graphs has subgraph multi-call or not.
  bool has_subgraph_multicall_ = false;
};

//
// Call info finder finds graph call information.
//
class CallInfoFinder {
 public:
  static void Run(AscendAutoMonadContext *context) {
    CallInfoFinder finder(context->TopGraph(), context);
    finder.Run();
  }

 private:
  CallInfoFinder(const KernelGraphPtr &kg, AscendAutoMonadContext *context) : kernel_graph_(kg), context_(*context) {}
  ~CallInfoFinder() = default;

  void Run();
  // Find all call sites.
  void FindCallSites();
  // Find recursive non-tail calls.
  void FindRecursiveCalls();
  // Disable tail call optimization for recursive call graphs.
  void DisableTailCalls();
  // Find call-return pairs.
  void FindCallReturns();
  // Create entry label for the given graph if not set.
  void MakeGraphLabel(const KernelGraphPtr &kg);
  // Search return points for all non-tail calls.
  void SearchCallReturns(const KernelGraphPtr &caller, CallSite *call_site);
  // Search recursive call from a call-site.
  void SearchRecursiveCall(const KernelGraphPtr &start_caller, CallSite *start_site);
  void DoSearchRecursiveCall(const KernelGraphPtr &graph, const CallSite &call_site, SearchRecursiveContext *ctx);
  // Handle a call-return relation.
  void HandleCallReturn(CallSite *call_site, const KernelGraphPtr &callee);
  // Create a CallInfo for current kernel graph, return null if it is already existed.
  CallInfo *CreateCallInfo();
  // Create CallSite for Call node.
  void MakeCallSite(const CNodePtr &cnode, const AnfNodePtr &last_monad, CallInfo *call_info);
  // Create CallSite for Switch/SwitchLayer node.
  void MakeSwitchCallSite(const CNodePtr &cnode, const AnfNodePtr &last_monad, CallInfo *call_info);
  CallBranch GetCallBranch(const CNodePtr &cnode);
  std::vector<CallBranch> GetSwitchBranches(const CNodePtr &cnode);
  CallBranch GetSwitchBranch(const CNodePtr &cnode, size_t index);
  static AnfNodePtr GetRealNode(const AnfNodePtr &node);

  struct SearchRecursiveContext {
    const KernelGraphPtr &start_caller;
    CallSite *start_site;
    std::set<KernelGraphPtr> visited;
    std::vector<KernelGraphPtr> call_path;
  };
  const KernelGraphPtr &kernel_graph_;
  AscendAutoMonadContext &context_;
};

//
// AscendAutoMonadConverter convert control flow to monad form
// for a kernel graph and its children graphs recursively.
//
class AscendAutoMonadConverter {
 public:
  static void Run(AscendAutoMonadContext *context) {
    for (auto &entry : context->call_info_map) {
      AscendAutoMonadConverter converter(entry.first, context, &entry.second);
      converter.Run();
    }
    const auto &top_graph = context->TopGraph();
    SetIterEndAttrForTopGraph(context, top_graph);
  }

 private:
  AscendAutoMonadConverter(const KernelGraphPtr &kg, AscendAutoMonadContext *context, CallInfo *call_info)
      : kernel_graph_(kg),
        context_(*context),
        call_info_(*call_info),
        name_index_(0),
        need_stackops_(call_info->recursive) {}
  ~AscendAutoMonadConverter() = default;

  void Run() {
    // Create an stack
    InitStack();
    // Setup entry label if found.
    SetupEntryLabel();

    // Handle call sites.
    for (auto &call_site : call_info_.call_sites) {
      HandleCallSite(&call_site);
    }
    // Handle return points.
    HandleReturnPoints();
    // Let output depend on monad.
    if (monad_) {
      MakeMonadDepend();
    }
    // Handle recursive call.
    kernel_graph_->SetExecOrderByDefault();
    if (call_info_.recursive) {
      const auto &nodes = kernel_graph_->execution_order();
      AnfAlgo::SetNodeAttr(kAttrRecursiveStart, prim::kValueOne, *nodes.begin());
      AnfAlgo::SetNodeAttr(kAttrRecursiveEnd, prim::kValueOne, *nodes.rbegin());
    }
    for (auto &call_site : call_info_.call_sites) {
      if (need_stackops_ && call_site.recursive) {
        MS_LOG(INFO) << "graph:" << kernel_graph_->ToString() << ", loop call_site:" << call_site.cnode->DebugString();
        InsertStackOps(call_site);
      }
    }
  }

  // Set iteration end points for Profiling.
  static void SetIterEndAttrForTopGraph(AscendAutoMonadContext *context, const KernelGraphPtr &kg);
  // Set Attr to the iter-end points.
  static void SetIterEndAttr(AscendAutoMonadContext *context, const KernelGraphPtr &kg, bool has_call_site);
  // Find all iteration end points recursively.
  static void FindProfilingEndPoints(AscendAutoMonadContext *context, const KernelGraphPtr &kg,
                                     std::set<KernelGraphPtr> *memo);

  // Create a Stack for StackOps if needed.
  void InitStack();
  // Insert StackOps for call_site in the recursive graph.
  void InsertStackOps(const CallSite &call_site);
  // Find nodes which need StackOps, and insert StackOps for node.
  void FindInputNode(const std::vector<AnfNodePtr> &before_nodes, const CNodePtr &node,
                     std::vector<CNodePtr> *stack_pushs);
  // Create StackOps for node_input.
  CNodePtr InsertStackPop(const AnfNodePtr &node_input, std::vector<CNodePtr> *stack_pushs);
  // Arrange StackPushs according to the rules of the last pop-up StackPush first,
  // while ensuring that the last StackPush node is next to the jump_node.
  void InsertStackPush(const KernelGraphPtr &kg, const CNodePtr &jump_node, const std::vector<CNodePtr> &stack_pushs);
  // Ensure StackPop is next to the jump_node.
  void KeepOrderForStackPop(const KernelGraphPtr &kg, const CNodePtr &pop, const CNodePtr &jump_node);

  void HandleCallSite(CallSite *call_site);
  // Assign label indexes to label parameters for a call site.
  void AssignLabelIndexes(const CallSite *call_site);
  // Create or reuse ValueNode for the index.
  ValueNodePtr GetIndexValueNode(uint32_t index);
  // Replace a node with new node in current kernel graph.
  // We also replace the arguments used for sub-graph calls.
  void ReplaceNode(const AnfNodePtr &old_node, const AnfNodePtr &new_node);
  // Make a label_goto or label_switch for a Call/Switch/SwitchLayer node.
  CNodePtr MakeLabelGotoSwitch(const CNodePtr &cnode, const std::vector<KernelGraphPtr> &graphes,
                               const std::vector<uint32_t> &labels);
  // Handle return points.
  // use label_goto for single return point;
  // use label_switch for multi return points.
  void HandleReturnPoints();
  // Assign graph output to the output parameter.
  void AssignOutput(const std::vector<ReturnPoint> &return_points);
  // Link actual arguments to graph's formal arguments.
  // 1. for multi-args:
  //   r = Call(fg, arg1, arg2, u)
  // linked arguments:
  //   r1 = Assign(para1, arg1, c)
  //   r2 = Assign(para2, arg2, c)
  //   tuple = MakeTuple(r1, r2, u)
  // 2. for single-arg:
  //   r = Call(fg, arg)
  // linked arguments:
  //   r = Assign(para1, arg1, c)
  // 3. for empty-arg:
  //   r = Call(fg)
  // linked arguments return null.
  AnfNodePtr LinkArguments(const std::vector<AnfNodePtr> &args, const KernelGraphPtr &graph);
  // Return true if the graph is involved with recursive calls.
  bool IsRecursive(const KernelGraphPtr &kg) { return context_.call_info_map[kg].recursive; }
  // For some cnode, attributes may set to primitive instance, so we create a new prim instance for each cnode.
  AnfNodePtr NewPrimitive(const PrimitivePtr &prim) { return NewValueNode(std::make_shared<Primitive>(prim->name())); }
  AnfNodePtr GetLinkMonad();
  // Make a assign cnode.
  CNodePtr Assign(const AnfNodePtr &target, const AnfNodePtr &source, bool link, bool keep, bool output);
  // AissgnAll support tuple to tuple assign.
  AnfNodePtr AssignAll(const AnfNodePtr &target, const AnfNodePtr &source, bool link, bool keep, bool output);
  // Insert UpdateState after input node.
  AnfNodePtr UpdateState(const AnfNodePtr &state, const AnfNodePtr &input);
  // Make entry label for current graph.
  // from:
  //   def sub_graph(x, y):
  //     return add(x, y)
  // to:
  //   def sub_graph(x, y, c):
  //     c = LabelSet(c) : entry_label
  //     return add(x, y)
  void SetupEntryLabel();
  // Make a Depend cnode.
  CNodePtr MakeDepend(const AnfNodePtr &origin, const AnfNodePtr &input);
  // Let output depend on monad.
  void MakeMonadDepend();
  // Gets the last monad node, we use a separated UMonad for control flow.
  AnfNodePtr &GetMonad();
  // Gets the monad const value node.
  AnfNodePtr &GetMonadValue();

  // Make a LabelGoto node.
  CNodePtr LabelGoto(uint32_t label_id);
  // Make a LabelSet node.
  CNodePtr LabelSet(uint32_t label_id);
  // Make a LabelSwitch node.
  CNodePtr LabelSwitch(const AnfNodePtr &cond, const std::vector<uint32_t> &labels);

  // Make a StackInit node.
  CNodePtr StackInit(const KernelGraphPtr &kg);
  // Make a StackDestroy node.
  CNodePtr StackDestroy(const KernelGraphPtr &kg);
  // Make a StackPush node.
  CNodePtr StackPush(const AnfNodePtr &input);
  // Make a StackPop node.
  CNodePtr StackPop();

  const KernelGraphPtr &kernel_graph_;
  AscendAutoMonadContext &context_;

  // Call info for current kernel graph.
  CallInfo &call_info_;
  // The last monad for Call/Switch node.
  AnfNodePtr last_monad_;
  // The current control flow monad.
  AnfNodePtr monad_;
  // The control flow monad const value node.
  AnfNodePtr monad_value_;
  // Index value node cache for reuse.
  std::map<uint32_t, ValueNodePtr> index_nodes_;
  // The index of stackops name.
  uint32_t name_index_;
  // The flag which indicates to insert stackops.
  bool need_stackops_;
};

class ExecuteOrderGenerator {
 public:
  class Context : public BaseContext {};
  ExecuteOrderGenerator(Context &context, const KernelGraphPtr &graph) : context_(context), graph_(graph) {}
  ~ExecuteOrderGenerator() = default;

  void Run() {
    GenerateExecuteOrder();
    EraseParameter();
    EraseLabel();
    UnfoldRepeatedLabels();
  }

 private:
  void GenerateGraphOrder(const KernelGraphPtr &graph) {
    ExecuteOrderGenerator generator(context_, graph);
    generator.GenerateExecuteOrder();
  }
  uint32_t FindMaxLabelId(const std::vector<CNodePtr> &nodes);
  void HandleLabelSwitch(const AnfNodePtr &node, std::vector<uint32_t> *labels, std::vector<uint32_t> *switch_labels,
                         std::multimap<uint32_t, uint32_t> *labels_multimap);
  void HandleLabelGoto(const AnfNodePtr &node, std::vector<uint32_t> *labels, std::vector<uint32_t> *switch_labels,
                       std::multimap<uint32_t, uint32_t> *labels_multimap);
  // Unfold Repeated Labels, avoid same label in labelswitches.
  void UnfoldRepeatedLabels();
  void InsertLabelSet(std::vector<CNodePtr> *nodes, const std::multimap<uint32_t, uint32_t> &labels_multimap);
  void AppendGraphOrder(std::vector<CNodePtr> *execution_order, const KernelGraphPtr &graph);
  bool HasSubGraphs(const CNodePtr &cnode) { return (cnode && AnfAlgo::HasNodeAttr(kAttrChildGraph, cnode)); }
  std::vector<KernelGraphPtr> GetSubGraphs(const CNodePtr &cnode);
  void EraseNodeFromExecOrder(const AnfNodePtr &node, const NotNull<std::vector<CNodePtr> *> exec_order);
  void GenerateExecuteOrder();
  std::set<CNodePtr> GetAllNodes(std::map<CNodePtr, const size_t> *search_list);
  static const AnfNodePtr &GetRealNode(const AnfNodePtr &input);
  void RemoveSameInputsAssigns(std::vector<CNodePtr> *exec_order) const;
  // Erase redundant parameters and assign nodes.
  void EraseParameter();
  // Count parameter write times by check all assign nodes.
  std::map<AnfNodePtr, std::pair<int, size_t>> CountParameterAssigns(
    const std::map<CNodePtr, const size_t> &search_list, const std::vector<CNodePtr> &exec_order);
  // Check if a node is an assign for argument link and can be optimized.
  bool IsOptimizableAssign(const AnfNodePtr &node);
  // Erase LabelGoto and LabelSet
  void EraseLabel();
  Context &context_;
  const KernelGraphPtr graph_;
  uint32_t max_label_ = 0;
};

//
// AscendAutoMonad handle control flow with auto-monad for Ascend backend.
//
class AscendAutoMonad {
 public:
  explicit AscendAutoMonad(NotNull<KernelGraphPtr> kg) : kernel_graph_(kg) {}
  ~AscendAutoMonad() = default;

  // Handle control flow calls by auto-monad.
  void Run();
  // Generate execute order by join sub graphs.
  void GenerateExecuteOrder();

 private:
  NotNull<KernelGraphPtr> kernel_graph_;
};
}  // namespace session
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_SESSION_ASCEND_AUTO_MONAD_H
