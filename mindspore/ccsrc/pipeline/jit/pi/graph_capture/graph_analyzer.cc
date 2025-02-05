/**
 * Copyright 2023-2025 Huawei Technologies Co., Ltd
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
#include "pipeline/jit/pi/graph_capture/graph_analyzer.h"
#include <algorithm>
#include <list>
#include <utility>
#include <string>
#include <vector>
#include "pipeline/jit/pi/pi_jit_config.h"
#include "pipeline/jit/pi/graph_guard/infer.h"
#include "pipeline/jit/pi/graph_capture/graph.h"
#include "pipeline/jit/pi/graph_capture/graph_build.h"
#include "pipeline/jit/pi/graph_capture/side_effect.h"
#include "pipeline/jit/pi/graph_build/build_graph_utils.h"

#define ADD_NODE(container, node)                                                   \
  do {                                                                              \
    auto _tmp_node = (node);                                                        \
    (container).push_back(_tmp_node);                                               \
    MS_LOG(INFO) << "Add node to " #container " [" << _tmp_node->ToString() << "]"; \
  } while (0)

namespace mindspore {
namespace pijit {

void GraphAnalyzer::OptimizeSideEffectRecord() const {
  if (graph_->GetSideEffect()->IsEmpty()) {
    return;
  }
  auto alive = graph_->CollectAliveNode(graph_->GetStopTraceBci());
  auto side_effect_required_size = graph_->GetSideEffect()->GetRequiredNodes().size();
  auto size = alive.size() - side_effect_required_size;  // fixme, out of boundary
  graph_->GetSideEffect()->Optimize({alive.begin(), alive.begin() + size});
}

// void GraphAnalyzer::ResetSideEffectRecord() const {
//   // side-effect rollback, adapter later
//   // sub-graph side-effect rollback, adapter later
//   int break_bci = graph_->GetStopTraceBci();
//   if (break_bci == -1 || graph_->GetSideEffect()->IsEmpty()) {
//     return;
//   }
//   const auto &side_effect_nodes = graph_->GetSideEffect()->nodes();
//   for (const auto &pair : side_effect_nodes) {
//     Graph *g = pair.first->GetGraph();
//     if (g != nullptr && g != graph_) {
//       MS_LOG(ERROR) << "function " << PyCodeWrapper(g->GetCodeObj()).Name()
//                     << " has side-effect but not implement side-effect rollback";
//       return;
//     }
//   }
//
//   // if break point is changed, rollback graph nodes(only reset break bci) and side-effect record
//   const auto &nodes = graph_->GetTracedNodes();
//   auto iter = std::find_if(nodes.begin(), nodes.end(), [&break_bci](ValueNode *i) { return i->bci() > break_bci; });
//   graph_->GetSideEffect()->ResetRecord({nodes.begin(), iter});
//   OptimizeSideEffectRecord();  // after reset record, rollback side-effect record status
// }

std::vector<ValueNode *> GraphAnalyzer::GetAliveLocals(Graph *g) {
  int bci = g->GetStopTraceBci();
  if (this->graph_->Config().GetBoolConfig(GraphJitConfig::kLogGraphBreak)) {
    GRAPH_JIT_LOG_F("UD analyze: enter GetAliveLocals bci %d", bci);
  }
  std::vector<ValueNode *> outputs = g->CollectAliveNode(bci);
  mindspore::CompactSet<ValueNode *> uniques;
  for (auto output : outputs) {
    uniques.insert(output);
  }
  outputs.assign(uniques.begin(), uniques.end());

  if (this->graph_->Config().GetBoolConfig(GraphJitConfig::kLogGraphBreak)) {
    GRAPH_JIT_LOG_F("UD analyze: alive node size : %ld", outputs.size());
    for (auto node : outputs) {
      if (node) {
        GRAPH_JIT_LOG_F("UD analyze: alive node: %s", node->ToString().c_str());
      }
    }
  }
  return outputs;
}

void GraphAnalyzer::CapturedInfo::Info::clear() {
  values.clear();
  inputs.clear();
  operations.clear();
  outputs.clear();
}

void GraphAnalyzer::CapturedInfo::GraphInputs::clear() {
  args.clear();
  globals.clear();
  vargs = nullptr;
  kwargs = nullptr;
}

void GraphAnalyzer::CapturedInfo::clear() {
  captured_.clear();
  interpret_.clear();
  outputs_optimize_.clear();
  graph_inputs_.clear();
}

std::string GraphAnalyzer::CapturedInfo::Info::ToString() {
  std::stringstream s;
  s << "inputs: {" << std::endl;
  for (auto i : inputs) {
    s << "  " << i->ToString() << std::endl;
  }
  s << "}" << std::endl;
  s << "operations: {" << std::endl;
  for (auto i : operations) {
    s << "  " << i->ToString() << std::endl;
  }
  s << "}" << std::endl;
  s << "outputs: {" << std::endl;
  for (auto i : outputs) {
    s << "  " << i->ToString() << std::endl;
  }
  s << "}" << std::endl;
  return s.str();
}

std::string GraphAnalyzer::CapturedInfo::GraphInputs::ToString() {
  std::stringstream s;
  s << "globals: ";
  for (auto i : globals) {
    s << i->ToString() << "\n";
  }
  s << "args: \n";
  for (auto i : args) {
    s << i->ToString() << "\n";
  }
  s << "vargs: ";
  if (vargs != nullptr) {
    s << vargs->ToString();
  }
  s << "\n";
  s << "kwargs: ";
  if (kwargs != nullptr) {
    s << kwargs->ToString();
  }
  s << "\n";
  return s.str();
}

std::string GraphAnalyzer::CapturedInfo::ToString() {
  std::stringstream s;
  s << "1. captured_ info: \n";
  s << captured_.ToString();
  s << "2. outputs_optimize_ info: \n";
  s << outputs_optimize_.ToString();
  s << "3. interpret_ info: \n";
  s << interpret_.ToString();
  s << "4. graph_inputs_: \n";
  s << graph_inputs_.ToString();
  s << "5. has_grad_: " << has_grad_ << "\n";
  return s.str();
}

void GraphAnalyzer::Analyze() {
  auto collect_trace_nodes = [this]() {
    const auto &nodes = graph_->GetTracedNodes();
    if (graph_->GetStopTraceBci() == -1) {
      return nodes;
    }
    std::vector<ValueNode *> result;
    for (const auto &node : nodes) {
      if (node->bci() >= graph_->GetStopTraceBci()) {
        break;
      }
      result.push_back(node);
    }
    return result;
  };

  CollectClosureSideEffect();
  //  OptimizeSideEffectRecord();  // fixme
  graph_->GetSideEffect()->Optimize({});  // todo

  auto origin_stop_bci = graph_->GetStopTraceBci();
  // assume all values is captured to func_graph
  GetCaptureInfo().captured_.operations = collect_trace_nodes();
  UseDefAnalyze();

  auto func_graph_builder = graph_builder_->FGBuilder();
  if (func_graph_builder->graph() == nullptr) {
    // Graph build failed, add all nodes to ordered_escaped_locals.
    PyCodeWrapper co(graph_->GetCodeObj());
    if (origin_stop_bci == -1) {
      MS_LOG(INFO) << "no graph in " << py::str(reinterpret_cast<PyObject *>(co.ptr()));
    } else {
      MS_LOG(INFO) << "no graph captured, trace break at " << co.FileName() << ", line "
                   << PyCode_Addr2Line(co.ptr(), origin_stop_bci);
    }
    if (!graphs_list_.empty()) {
      MS_LOG(DEBUG) << "No graph captured, but graphs_list not empty, has " << graphs_list_.size() << " graphs";
      GetCaptureInfo().captured_.clear();
    } else {
      graph_->StopTraceAt(origin_stop_bci, StopTraceReason::kStopTraceDataDependsOnGraphOut);
      need_interpret_ = true;
      GetCaptureInfo().clear();

      GetCaptureInfo().interpret_.inputs = graph_->GetFrame(0).GetLocals();
      GetCaptureInfo().interpret_.operations = collect_trace_nodes();
      GetCaptureInfo().interpret_.outputs = graph_->CollectAliveNode(origin_stop_bci, &alive_locals_);  // fixme
      // remove side-effect node
      auto is_remove = [this](ValueNode *node) {
        const auto &rec = this->graph_->GetSideEffect();
        return rec->IsRecord(node) && !rec->NeedTrack(node);
      };
      auto *ops = &GetCaptureInfo().interpret_.operations;
      ops->erase(std::remove_if(ops->begin(), ops->end(), is_remove), ops->end());
      return;
    }
  }

  ResetSideEffectRecord();
  CollectCapturedAndInterpret();

  need_interpret_ = true;
  if (graph_->GetStopTraceBci() != -1 || !GetCaptureInfo().interpret_.operations.empty()) {
    return;
  }
  bool support_ret = graph_->GetRetVal()->GetVobj() && graph_->GetRetVal()->GetVobj()->IsMindSporeSupportedType();
  if (!support_ret) {
    return;
  }
  int param_index = 0;
  for (const auto &node : GetCaptureInfo().captured_.inputs) {
    if (node->GetType() != ValueNode::Param /* LOAD_DEREF, LOAD_GLOBAL, LOAD_ATTR, BINARY_SUBSCR */
        || node->GetOparg() != param_index /* missing arguments */) {
      return;
    }
    param_index++;
  }
  need_interpret_ = !graph_->GetSideEffect()->IsEmpty() || !GetCaptureInfo().outputs_optimize_.operations.empty();
}

void GraphAnalyzer::CollectClosureSideEffect() {
  if (graph_->GetFrame(0).GetClosures().empty()) {
    return;
  }
  const std::vector<CellVarNode *> &closures = graph_->GetFrame(0).GetClosures();
  std::vector<CellVarNode *> nodes;
  if (graph_->GetStopTraceBci() == -1) {
    // If no graph break, we only need to restore free-variables. Because cell-variables are equivalent to
    // local-variables and do not need to be restored.
    int cellvar_size = PyCodeWrapper(graph_->GetCodeObj()).CellVarsSize();
    nodes.insert(nodes.begin(), closures.begin() + cellvar_size, closures.end());
  } else {
    nodes.insert(nodes.begin(), closures.begin(), closures.end());
  }

  for (const CellVarNode *cell_node : nodes) {
    if (cell_node == &ValueNode::kUnboundLocal || cell_node->GetCellOper().empty()) {
      continue;
    }
    const std::vector<ValueNode *> &cell_ops = cell_node->GetCellOper();
    auto it = std::find_if(cell_ops.rbegin(), cell_ops.rend(), [](ValueNode *node) {
      return node->GetOpcode() == STORE_DEREF || node->GetOpcode() == DELETE_DEREF;
    });
    if (it == cell_ops.rend() || (*it)->GetOpcode() == DELETE_DEREF) {
      // Currently, the recovery of DELETE_DEREF is not supported.
      continue;
    }
    graph_->GetSideEffect()->Record(*it);
  }
}

namespace {
// check whether the node can be added to the output of the graph
// or can be added to the output of the graph through transformation
// support : none, scalar, tensor, tuple, list, dict, and combination during them
inline bool IsValidGraphOutput(const AbstractBasePtr &abstract) {
  if (abstract == nullptr) {
    return false;
  }
  if (abstract->isa<abstract::AbstractSequence>()) {
    const auto elements = abstract->cast<abstract::AbstractSequencePtr>()->elements();
    return std::all_of(elements.begin(), elements.end(), IsValidGraphOutput);
  }
  if (abstract->isa<abstract::AbstractDictionary>()) {
    const auto elements = abstract->cast<abstract::AbstractDictionaryPtr>()->elements();
    return std::all_of(elements.begin(), elements.end(), [](const abstract::AbstractElementPair &elem) {
      return IsValidGraphOutput(elem.first) && IsValidGraphOutput(elem.second);
    });
  }
  return IsValidOutputAbstractScalar(abstract) || IsValidOutputAbstractTensor(abstract) ||
         abstract->isa<abstract::AbstractNone>();
}

inline bool IsValidOutput(const ValueNode *node) {
  return node != nullptr && node->abstract_wrapper() != nullptr &&
         IsValidGraphOutput(node->abstract_wrapper()->abstract());
}

std::vector<ValueNode *> CollectInputs(const std::vector<ValueNode *> &nodes) {
  std::set<ValueNode *> inputs;
  for (const auto &node : nodes) {
    inputs.insert(node->getInputs().begin(), node->getInputs().end());
  }
  for (const auto &node : nodes) {
    inputs.erase(node);
  }
  return std::vector<ValueNode *>(inputs.begin(), inputs.end());
}

void ReplaceSequenceNoneElementWithConst(ValueNode *node, Graph *graph) {
  auto opcode = node->GetOpcode();
  if (opcode != BUILD_LIST && opcode != BUILD_TUPLE) {
    return;
  }
  for (auto iter = node->getInputs().begin(); iter != node->getInputs().end(); iter++) {
    auto abstract_wrapper = (*iter)->abstract_wrapper();
    MS_EXCEPTION_IF_NULL(abstract_wrapper);
    auto abstract = abstract_wrapper->abstract();
    MS_EXCEPTION_IF_NULL(abstract);
    if (abstract->isa<abstract::AbstractNone>()) {
      *iter = graph->NewValueNode(AObject::Convert(Py_None), LOAD_CONST, 0, {});
      (*iter)->set_abstract_wrapper(abstract_wrapper);
    }
  }
}

void UpdateUseDefOrder(std::vector<ValueNode *> *nodes) {
  MS_EXCEPTION_IF_NULL(nodes);
  std::list<ValueNode *> node_list(nodes->begin(), nodes->end());
  nodes->clear();
  while (!node_list.empty()) {
    auto front = node_list.front();
    node_list.pop_front();
    auto inputs = front->getInputs();
    auto independent = std::all_of(inputs.begin(), inputs.end(), [&node_list](const auto &input) {
      return std::find(node_list.begin(), node_list.end(), input) == node_list.end();
    });
    if (inputs.empty() || independent) {
      nodes->push_back(front);
    } else {
      node_list.push_back(front);
    }
  }
}
}  // namespace

ValueNode *GraphAnalyzer::MutateSequenceNode(ValueNode *node) {
  MS_EXCEPTION_IF_NULL(node);
  auto abstract_wrapper = node->abstract_wrapper();
  MS_EXCEPTION_IF_NULL(abstract_wrapper);
  auto abstract = abstract_wrapper->abstract();
  MS_EXCEPTION_IF_NULL(abstract);
  if (!abstract->isa<abstract::AbstractSequence>()) {
    return node;
  }
  auto &captured = GetCaptureInfo().captured_;
  auto sequence = abstract->cast<abstract::AbstractSequencePtr>();
  auto func_graph_builder = graph_builder_->FGBuilder();
  auto graph_node = func_graph_builder->FindOrCreateNodeByWrapper(abstract_wrapper);
  auto func_graph = func_graph_builder->graph(true);
  bool is_tuple = abstract->isa<abstract::AbstractTuple>();

  auto mutated_node = graph_->NewValueNode(node->GetVobj(), is_tuple ? BUILD_TUPLE : BUILD_LIST, sequence->size(), {});
  mutated_node->set_abstract_wrapper(std::make_shared<AbstractWrapper>(abstract));  // used to remove duplicate data
  auto prim = is_tuple ? prim::kPrimTupleGetItem : prim::kPrimListGetItem;
  for (size_t index = 0; index < sequence->size(); index++) {
    auto graph_index = NewValueNode(SizeToLong(index));
    graph_index->set_abstract(GetValueNode(graph_index)->ToAbstract());
    auto graph_item = func_graph->NewCNodeInOrder(prim, {graph_node, graph_index});
    graph_item->set_abstract(sequence->elements()[index]);
    auto item_abstract_wrapper = std::make_shared<AbstractWrapper>(sequence->elements()[index]);
    auto index_abstract_wrapper = std::make_shared<AbstractWrapper>(graph_index->abstract());
    func_graph_builder->AddLocalVariableNode(item_abstract_wrapper, graph_item);
    func_graph_builder->AddLocalVariableNode(index_abstract_wrapper, graph_index);

    auto bc_index = graph_->NewValueNode(AObject::Convert(py::int_(index)), LOAD_CONST, -1, {});
    bc_index->set_abstract_wrapper(index_abstract_wrapper);
    auto bc_item = graph_->NewValueNode(AObject::Convert(item_abstract_wrapper), BINARY_SUBSCR, 0, {node, bc_index});
    bc_item->set_abstract_wrapper(item_abstract_wrapper);

    ADD_NODE(captured.operations, bc_index);
    ADD_NODE(captured.operations, bc_item);
    mutated_node->AddInput(bc_item);
  }
  ReplaceSequenceNoneElementWithConst(mutated_node, graph_);
  GetCaptureInfo().replaced_nodes_[node] = mutated_node;
  return mutated_node;
}

ValueNode *GraphAnalyzer::MutateNamedtupleNode(ValueNode *tuple_node, ValueNode *namedtuple_node) {
  MS_LOG(DEBUG) << "Start mutate namedtuple node, origin namedtuple node: " << namedtuple_node->ToString()
                << ", tuple node: " << tuple_node->ToString();
  MS_EXCEPTION_IF_NULL(namedtuple_node->GetVobj());
  // Delete the abstract wrapper, then it will be executed in pynative.
  tuple_node->set_abstract_wrapper(nullptr);
  auto namedtuple_type = reinterpret_cast<PyObject *>(namedtuple_node->GetVobj()->GetTypeObject());
  MS_EXCEPTION_IF_NULL(namedtuple_type);
  auto method_node = graph_->NewValueNode(AObject::Convert(namedtuple_type), LOAD_CONST, -1, {});

  // Create namedtuple, it will be executed in pynative. eval 'namedtuple(*tuple)' expression.
  ValueNode *mutated_node = graph_->NewCallNode(CALL_FUNCTION_EX, 0, {method_node, tuple_node});
  mutated_node->SetVobj(namedtuple_node->GetVobj());  // used to remove duplicate data
  GetCaptureInfo().replaced_nodes_[namedtuple_node] = mutated_node;
  // add to interpret
  return mutated_node;
}

// return keys and values
std::pair<ValueNode *, ValueNode *> GraphAnalyzer::MutateDictNode(ValueNode *node) {
  MS_EXCEPTION_IF_NULL(node);
  auto abstract_wrapper = node->abstract_wrapper();
  MS_EXCEPTION_IF_NULL(abstract_wrapper);
  auto abstract = abstract_wrapper->abstract();
  MS_EXCEPTION_IF_NULL(abstract);
  if (!abstract->isa<abstract::AbstractDictionary>()) {
    return std::make_pair(node, nullptr);
  }
  auto &captured = GetCaptureInfo().captured_;
  auto &interpret = GetCaptureInfo().interpret_;
  auto &outputs_optimize = GetCaptureInfo().outputs_optimize_;

  auto dict = abstract->cast<abstract::AbstractDictionaryPtr>();
  AbstractBasePtrList key_abstracts;
  AbstractBasePtrList value_abstracts;
  std::for_each(dict->elements().begin(), dict->elements().end(),
                [&key_abstracts, &value_abstracts](const abstract::AbstractElementPair &ele) {
                  key_abstracts.push_back(ele.first);
                  value_abstracts.push_back(ele.second);
                });
  auto keys_wrapper = std::make_shared<AbstractWrapper>(std::make_shared<abstract::AbstractTuple>(key_abstracts));
  auto values_wrapper = std::make_shared<AbstractWrapper>(std::make_shared<abstract::AbstractTuple>(value_abstracts));
  auto func_graph_builder = graph_builder_->FGBuilder();
  auto graph_node = func_graph_builder->FindOrCreateNodeByWrapper(abstract_wrapper);
  MS_EXCEPTION_IF_NULL(graph_node);
  auto func_graph = func_graph_builder->graph(true);
  auto keys = func_graph->NewCNodeInOrder(prim::kPrimDictGetKeys, {graph_node});
  auto values = func_graph->NewCNodeInOrder(prim::kPrimDictGetValues, {graph_node});
  keys->set_abstract(keys_wrapper->abstract());
  values->set_abstract(values_wrapper->abstract());
  func_graph_builder->AddLocalVariableNode(keys_wrapper, keys);
  func_graph_builder->AddLocalVariableNode(values_wrapper, values);

  // find unique node for builtin method
  ValueNode *dict_keys_method = GetBuiltinMethodNode(&captured.operations, "keys", "dict");
  ValueNode *dict_values_method = GetBuiltinMethodNode(&captured.operations, "values", "dict");
  ValueNode *zip_method = GetBuiltinMethodNode(&interpret.operations, "zip");    // always interpret
  ValueNode *dict_method = GetBuiltinMethodNode(&interpret.operations, "dict");  // always interpret
  // use 'dict(zip(dict.keys(obj), dict.value(obj)))' to restore dict
  // consider use expression 'dict(dict.items(obj))'
  auto bc_keys = graph_->NewCallNode(CALL_FUNCTION, 1, {dict_keys_method, node});
  bc_keys->set_abstract_wrapper(keys_wrapper);
  bc_keys->SetVobj(AObject::Convert(keys_wrapper));
  auto bc_values = graph_->NewCallNode(CALL_FUNCTION, 1, {dict_values_method, node});
  bc_values->set_abstract_wrapper(values_wrapper);
  bc_values->SetVobj(AObject::Convert(values_wrapper));
  auto call_zip = graph_->NewCallNode(CALL_FUNCTION, 2, {zip_method, bc_keys, bc_values});
  auto make_dict = graph_->NewCallNode(CALL_FUNCTION, 1, {dict_method, call_zip});
  make_dict->set_abstract_wrapper(std::make_shared<AbstractWrapper>(abstract));
  make_dict->SetVobj(node->GetVobj());

  // keys and values is graph values
  ADD_NODE(captured.operations, bc_keys);
  ADD_NODE(captured.operations, bc_values);
  // call zip and call dict is interpret operations
  ADD_NODE(outputs_optimize.operations, make_dict);
  ADD_NODE(outputs_optimize.operations, call_zip);

  GetCaptureInfo().replaced_nodes_[node] = make_dict;
  return std::make_pair(bc_keys, bc_values);
}

namespace {
constexpr auto kPiJitOutputDepthKey = "pi_jit_output_depth";

bool IsNeedExpand(const ValueNode *node) {
  auto wrapper = node->abstract_wrapper();
  MS_EXCEPTION_IF_NULL(wrapper);
  auto abs = wrapper->abstract();
  MS_EXCEPTION_IF_NULL(abs);
  constexpr int allow_tuple_max_depth = 3;
  return abs->has_user_data(kPiJitOutputDepthKey) && *abs->user_data<int>(kPiJitOutputDepthKey) > allow_tuple_max_depth;
}
}  // namespace

void GraphAnalyzer::ExpandGraphOutput() {
  if (!graph_->Config().GetBoolConfig(GraphJitConfig::kExpandGraphOutput)) {
    return;
  }
  std::function<int(const abstract::AbstractBasePtr &)> depth_marker =
    [&depth_marker](const abstract::AbstractBasePtr &abstract) {
      MS_EXCEPTION_IF_NULL(abstract);
      if (!abstract->isa<abstract::AbstractSequence>()) {
        return 0;
      }
      std::vector<int> depths;
      const auto &elements = abstract->cast<abstract::AbstractSequencePtr>()->elements();
      std::transform(elements.begin(), elements.end(), std::back_inserter(depths),
                     [&depth_marker](const auto &element) { return depth_marker(element); });
      auto depth = (depths.empty() ? 0 : *std::max_element(depths.begin(), depths.end())) + 1;
      abstract->set_user_data<int>(kPiJitOutputDepthKey, std::make_shared<int>(depth));
      return depth;
    };
  auto func_graph_builder = graph_builder_->FGBuilder();
  MS_EXCEPTION_IF_NULL(func_graph_builder);
  func_graph_builder->ClearOutputNodes();
  auto &captured = GetCaptureInfo().captured_;
  auto &outputs_optimize = GetCaptureInfo().outputs_optimize_;
  mindspore::CompactSet<ValueNode *> nodes;
  nodes.insert(captured.outputs.begin(), captured.outputs.end());
  captured.outputs.clear();
  for (const auto &node : nodes) {
    auto wrapper = node->abstract_wrapper();
    MS_EXCEPTION_IF_NULL(wrapper);
    auto abs = wrapper->abstract();
    MS_EXCEPTION_IF_NULL(abs);
    (void)depth_marker(abs);
  }
  while (!nodes.empty()) {
    auto node = nodes.pop();
    MS_LOG(DEBUG) << "Start process : " << node->ToString();
    if (!IsNeedExpand(node)) {
      MS_LOG(DEBUG) << "Add to output : " << node->ToString();
      captured.outputs.push_back(node);
      auto succ = func_graph_builder->AddOutput(node->abstract_wrapper(), true);
      MS_EXCEPTION_IF_CHECK_FAIL(succ, "Add " + node->ToString() + " to graph outputs failed.");
      continue;
    }
    MS_LOG(DEBUG) << "Start expand : " << node->ToString();
    auto opcode = node->GetOpcode();
    if (opcode != BUILD_LIST && opcode != BUILD_TUPLE) {
      MS_LOG(DEBUG) << "Start mutate : " << node->ToString();
      node = MutateSequenceNode(node);  // transform to build_list or build_tuple
      MS_LOG(DEBUG) << "After mutate : " << node->ToString();
    }
    ADD_NODE(outputs_optimize.operations, node);
    nodes.insert(node->getInputs().begin(), node->getInputs().end());
  }
}

bool GraphAnalyzer::AnalyzeAliveLocals(std::vector<ValueNode *> aliveNodes) {
  auto func_graph_builder = graph_builder_->FGBuilder();
  MS_EXCEPTION_IF_NULL(func_graph_builder);
  func_graph_builder->ClearOutputNodes();
  auto &captured = GetCaptureInfo().captured_;
  captured.outputs.clear();
  auto &outputs_optimize = GetCaptureInfo().outputs_optimize_;

  // use order set as work list
  mindspore::CompactSet<ValueNode *> nodes;
  nodes.insert(aliveNodes.begin(), aliveNodes.end());
  while (!nodes.empty()) {
    auto node = *nodes.begin();
    nodes.erase(nodes.begin());
    MS_LOG(INFO) << "Start analyze : " << node->ToString() << " abs : "
                 << (node->abstract_wrapper() == nullptr ? "nullptr"
                                                         : node->abstract_wrapper()->abstract()->ToString());
    if (NeedSkipAddGraphOutput(node)) {
      continue;
    }
    // add output for func_graph
    if (func_graph_builder->AddOutput(node->abstract_wrapper(), true)) {
      MS_LOG(INFO) << "Add graph output : " << node->ToString();
      ADD_NODE(captured.outputs, node);  // must be equal as FuncGraph outputs
      continue;
    }

    // Every node that appears here should have a corresponding anf node in top func graph.
    // Unfortunately, due to some defectuve side-effect node processing, they do not have
    // This issue must be fixed, just pass-by and reminder here
    // This code will be redundant after the issue fixed.
    bool is_not_in_top_graph = (func_graph_builder->FindNodeByWrapper(node->abstract_wrapper()) == nullptr);
    // it is top graph node but not find in top func_graph

    // Contains data whose type is not supported by the graph, analyze its inputs
    if (!IsValidOutput(node) || is_not_in_top_graph) {
      auto msg = (is_not_in_top_graph ? "Not in top graph node : " : "Invalid output : ");
      MS_LOG(INFO) << msg << node->ToString();
      if (graph_->Config().GetBoolConfig(GraphJitConfig::kLogGraphBreak) && Opcode(node->GetOpcode()).IsCall()) {
        GRAPH_JIT_LOG_F("This call node will executed in pynative : [%s]", node->ToString().c_str());
      }
      ADD_NODE(outputs_optimize.operations, node);
      nodes.insert(node->getInputs().begin(), node->getInputs().end());
      continue;
    }
    MS_EXCEPTION_IF_CHECK_FAIL(node->abstract_wrapper() && node->abstract_wrapper()->abstract(),
                               "Error check at IsValidOutput");
    if (node->abstract_wrapper()->abstract()->isa<abstract::AbstractDictionary>()) {
      // try to add keys and value to graph outputs, here is sequence, continue to handle sequence
      auto pair = MutateDictNode(node);
      nodes.insert(pair.first);
      nodes.insert(pair.second);
    } else if (node->abstract_wrapper()->abstract()->isa<abstract::AbstractSequence>()) {
      auto sequence = MutateSequenceNode(node);  // transform to build_list or build_tuple
      if (node->abstract_wrapper()->abstract()->isa<abstract::AbstractNamedTuple>()) {
        // specialize for named tuple, 1: graph output tuple, 2: python reconstruct namedtuple
        ADD_NODE(outputs_optimize.operations, MutateNamedtupleNode(sequence, node));
      }
      ADD_NODE(outputs_optimize.operations, sequence);
      nodes.insert(sequence->getInputs().begin(), sequence->getInputs().end());
    } else {
      MS_LOG(INTERNAL_EXCEPTION) << "the node can't add graph out and not handle by output optimize, it's missing ["
                                 << node->ToString();
    }
  }
  //  ExpandGraphOutput();
  //  std::reverse(outputs_optimize.operations.begin(), outputs_optimize.operations.end());
  //  // avoid missing value, update use-def at last, update all inputs use new node
  //  UpdateUseDefNode();
  return true;
}

void GraphAnalyzer::UpdateCapturedOrder() {
  const auto &locals = graph_->GetFrame(0).GetLocals();
  GetCaptureInfo().interpret_.inputs = locals;
  GetCaptureInfo().interpret_.values.clear();
  GetCaptureInfo().interpret_.values.insert(locals.begin(), locals.end());
  GetCaptureInfo().interpret_.values.insert(graph_->prepare().inputs_.begin(), graph_->prepare().inputs_.end());
  GetCaptureInfo().interpret_.values.insert(graph_->prepare().operations_.begin(), graph_->prepare().operations_.end());
}

void GraphAnalyzer::CollectCapturedAndInterpret() {
  GetCaptureInfo().captured_.inputs = graph_->prepare().inputs_;
  // check inputs is valid if break point is rollback

  GetCaptureInfo().outputs_optimize_.inputs = CollectInputs(GetCaptureInfo().outputs_optimize_.operations);
  GetCaptureInfo().interpret_.inputs = graph_->GetFrame(0).GetLocals();
  // GetCaptureInfo().interpret_.outputs = graph_->CollectAliveNode(graph_->GetStopTraceBci(), &alive_locals_);
  const auto &prepare = graph_->prepare().operations_;
  auto &interpret = GetCaptureInfo().interpret_.operations;
  interpret.insert(interpret.begin(), prepare.begin(), prepare.end());

  if (!graphs_list_.empty()) {
    alive_locals_ = graphs_list_.front()->break_info().alive_locals_;
    for (Graph *graph : graphs_list_) {
      const std::vector<ValueNode *> &alive_nodes = graph->break_info().alive_nodes_;
      std::copy(alive_nodes.begin(), alive_nodes.end(), std::back_inserter(GetCaptureInfo().interpret_.outputs));
    }
    auto &side_effect_nodes = graph_->GetSideEffect()->GetRequiredNodes();
    std::copy(side_effect_nodes.begin(), side_effect_nodes.end(), std::back_inserter(info_.interpret_.outputs));
    //    std::unordered_set<ValueNode *> side_effect_nodes;
    //    for (Graph *graph : graphs_list_) {
    //      const auto &nodes = graph->CollectSideEffectAliveNodes(graph->GetStopTraceBci());
    //      side_effect_nodes.insert(nodes.begin(), nodes.end());
    //    }
    //    std::copy(side_effect_nodes.begin(), side_effect_nodes.end(), std::back_inserter(info_.interpret_.outputs));
  } else {
    int break_bci = graph_->GetStopTraceBci();
    std::vector<ValueNode *> alive_nodes = graph_->CollectAliveNode(break_bci, &alive_locals_);
    GetCaptureInfo().interpret_.outputs = std::move(alive_nodes);
  }

  // remove side-effect node
  auto is_remove = [this](ValueNode *node) {
    const auto &rec = this->graph_->GetSideEffect();
    return rec->IsRecord(node) && !rec->NeedTrack(node);
  };
  auto *ops = &GetCaptureInfo().captured_.operations;
  ops->erase(std::remove_if(ops->begin(), ops->end(), is_remove), ops->end());
  ops = &GetCaptureInfo().interpret_.operations;
  ops->erase(std::remove_if(ops->begin(), ops->end(), is_remove), ops->end());

  // graph inputs is ordered by MindGraphBuilder, here do nothing
  // not care variable args, variable key words
  GetCaptureInfo().graph_inputs_.args = GetCaptureInfo().captured_.inputs;
}

void GraphAnalyzer::UseDefAnalyze() {
  (void)AnalyzeRecursive(graph_, true);

  ExpandGraphOutput();
  auto &outputs_optimize = GetCaptureInfo().outputs_optimize_;
  std::reverse(outputs_optimize.operations.begin(), outputs_optimize.operations.end());
  // avoid missing value, update use-def at last, update all inputs use new node
  UpdateUseDefNode();
}

static CallNode *FindBreakAtCall(Graph *graph) {
  const int break_bci = graph->GetStopTraceBci();
  const auto &traced_nodes = graph->GetTracedNodes();
  auto it = std::find_if(traced_nodes.rbegin(), traced_nodes.rend(), [break_bci](ValueNode *node) {
    return node->bci() == break_bci && node->GetType() == AbstractNode::Call &&
           (static_cast<CallNode *>(node))->GetSubGraph() != nullptr;
  });
  return it != traced_nodes.rend() ? static_cast<CallNode *>(*it) : nullptr;
  //  auto it = std::find_if(graph->GetTracedNodes().rbegin(), graph->GetTracedNodes().rend(),
  //                         [break_bci](ValueNode *node) { return node->bci() == break_bci; });
  //  if (it != graph->GetTracedNodes().rend() && (*it)->GetType() == AbstractNode::Call) {
  //    auto *call_node = static_cast<CallNode *>(*it);
  //    MS_EXCEPTION_IF_NULL(call_node);
  //    if (call_node->GetSubGraph() != nullptr) {
  //      return call_node;
  //    }
  //  }
  //  return nullptr;
}

static bool TryAddSubGraphOutput(const std::vector<ValueNode *> &subgraph_outputs, CallNode *call_node,
                                 Graph *parent_graph, Graph *sub_graph) {
  const FuncGraphBuilderPtr &sub_fg_builder = sub_graph->func_graph_builder();
  if (sub_fg_builder->graph() == nullptr) {
    MS_LOG(INFO) << "Failed to build sub-graph: " << sub_graph->GetCodeName();
    return false;
  }
  const FuncGraphBuilderPtr &fg_builder = parent_graph->func_graph_builder();
  const AbstractWrapperPtr &res = fg_builder->AddNode(sub_fg_builder->graph(), call_node->sub_graph_args());

  if (res == nullptr) {
    MS_LOG(INFO) << "Failed to add sub-graph node to parent-graph";
    return false;
  } else {
    call_node->SetVobj(AObject::Convert(res));
    call_node->set_abstract_wrapper(res);
    bool succ = false;
    if (subgraph_outputs.size() == 1) {
      MS_EXCEPTION_IF_CHECK_FAIL(sub_fg_builder->GetOutputSize() == 1, "Graph output num should be 1");
      MS_LOG(INFO) << "Subgraph return single output";
      succ = fg_builder->AddOutput(res, true);
      if (succ) {
        AnfNodePtr node = fg_builder->ReadLocalVariable(res);
        MS_EXCEPTION_IF_NULL(node);
        fg_builder->UpdateNodesMap(subgraph_outputs[0]->abstract_wrapper(), node);
      }
    } else {
      MS_LOG(INFO) << "Subgraph with multiple outputs";
      auto res_abs = res->abstract();
      MS_EXCEPTION_IF_NULL(res_abs);
      auto res_abs_tuple = res_abs->cast<abstract::AbstractTuplePtr>();
      MS_EXCEPTION_IF_NULL(res_abs_tuple);
      const auto &elements = res_abs_tuple->elements();
      MS_EXCEPTION_IF_CHECK_FAIL(elements.size() == subgraph_outputs.size(), "Graph output num not equal");
      for (size_t i = 0; i < elements.size(); ++i) {
        AbstractWrapperPtr index = fg_builder->AddLocalVariable(py::int_(i));
        auto cur_ret = fg_builder->AddNode(prim::kPrimTupleGetItem, {res, index});
        succ = fg_builder->AddOutput(cur_ret, true);
        if (!succ) {
          MS_LOG(WARNING) << "Failed to flatten subgraph output at index " << i;
          break;
        } else {
          AnfNodePtr node = fg_builder->ReadLocalVariable(cur_ret);
          fg_builder->UpdateNodesMap(subgraph_outputs[i]->abstract_wrapper(), node);
        }
      }
    }
    if (!succ) {
      MS_LOG(INFO) << "Failed to add subgraph output: " << res->ToString();
      return false;
    }
  }
  return true;
}

std::pair<bool, std::vector<ValueNode *>> GraphAnalyzer::AnalyzeRecursive(Graph *graph, bool is_top_graph) {
  if (!is_top_graph) {
    if (graph->ShouldNeverCompile() || graph->GetStopTraceBci() == -1) {
      return {false, {}};
    }
    Instr *break_point = graph->GetCFG()->instr_pool()[graph->GetStopTraceBci()].get();
    if (break_point->op() == FOR_ITER) {
      MS_LOG(INFO) << "Is break at FOR_ITER, do not inline it: " << graph << " " << graph->GetCodeName();
      return {false, {}};
    }
    PyCodeWrapper co(graph->GetCodeObj());
    if (co.CellVarsSize() > 0) {
      MS_LOG(INFO) << "Subgraph has cellvar, do not inline it: " << graph << " " << graph->GetCodeName();
      return {false, {}};
    }
  }
  // 1.UD analyze: alive nodes analysis for current graph
  const int origin_break_bci = graph->GetStopTraceBci();
  std::vector<ValueNode *> aliveLocals = GetAliveLocals(graph);
  std::vector<ValueNode *> graph_outputs;
  if (!aliveLocals.empty()) {
    bool stop_analyze = false;
    while (!stop_analyze) {
      if (is_top_graph) {
        UpdateCapturedOrder();
        // Add graph output according to leaf nodes.
        stop_analyze = AnalyzeAliveLocals(aliveLocals);
      } else {
        stop_analyze = AnalyzeSubGraphAliveLocals(graph, aliveLocals, &graph_outputs);
      }
      if (!stop_analyze) {
        aliveLocals = GetAliveLocals(graph);
        graph_outputs.clear();
      }
    }
  }
  if (!is_top_graph && graph->GetStopTraceBci() <= 0) {
    MS_LOG(INFO) << "Do not inline this subgraph: " << graph << " " << graph->GetCodeName();
    return {false, {}};
  }
  // 2.update BreakInfo
  Graph::BreakInfo info;
  int bci = graph->GetStopTraceBci();
  info.bci_ = bci;
  info.reason_ = graph->GetStopTraceReason();
  info.alive_nodes_ = graph->CollectAliveNode(graph->GetStopTraceBci(), &info.alive_locals_, false);
  if (info.bci_ != -1) {
    MS_EXCEPTION_IF_CHECK_FAIL(bci >= 0 && bci < SizeToInt(graph->GetCFG()->instr_pool().size()),
                               "bci error: " + std::to_string(bci));
    info.break_point_ = graph->GetCFG()->instr_pool()[bci].get();
    auto &nodes = graph->GetTracedNodes();
    auto it = std::find_if(nodes.begin(), nodes.end(), [bci](auto *node) { return node->bci() == bci; });
    info.break_point_node_ = it == nodes.end() ? nullptr : *it;
  }
  graph->set_break_info(info);

  // 3.if break in sub-graph, then analyze sub-graph recursively
  if (graph->GetStopTraceBci() != -1 && graph->GetStopTraceBci() == origin_break_bci) {
    CallNode *call_node = FindBreakAtCall(graph);
    if (call_node != nullptr) {
      auto fname = Utils::GetPyName(call_node->GetGraph()->GetCodeObj()->co_filename);
      MS_LOG(INFO) << "Found graph break at calling sub-graph: " << call_node->ToString() << ", file: \"" << fname
                   << ":" << call_node->GetLineNo() << "\"";
      if (!graph->Config().GetBoolConfig(GraphJitConfig::kSubgraphBreakOpt)) {
        MS_LOG(INFO) << "Subgraph break optimization is disabled";
        return {true, graph_outputs};
      }
      Graph *sub_graph = call_node->GetSubGraph();

      auto [has_graph, sub_graph_outputs] = AnalyzeRecursive(sub_graph, false);

      if (has_graph) {
        if (sub_graph_outputs.empty()) {
          MS_LOG(INFO) << "Subgraph is empty: " << sub_graph << " " << sub_graph->GetCodeName();
        } else {
          has_graph = TryAddSubGraphOutput(sub_graph_outputs, call_node, graph, sub_graph);
        }
      }
      if (has_graph) {
        graph_outputs.insert(graph_outputs.end(), sub_graph_outputs.begin(), sub_graph_outputs.end());
        graphs_list_.push_front(sub_graph);
        if (is_top_graph) {
          graphs_list_.push_front(graph);
          auto &captured = info_.captured_;
          captured.outputs.insert(captured.outputs.end(), sub_graph_outputs.begin(), sub_graph_outputs.end());
          captured.operations.insert(captured.operations.end(), sub_graph_outputs.begin(), sub_graph_outputs.end());
        }
      } else {
        graphs_list_.clear();
      }
    }
  }
  return {true, graph_outputs};
}

namespace {
bool IsLoadDeref(const ValueNode *node) { return node->GetOpcode() == LOAD_ATTR && node->GetName() == "cell_contents"; }

std::string GetFileName(const ValueNode *node) { return Utils::GetPyName(node->GetGraph()->GetCodeObj()->co_filename); }
}  // namespace

bool GraphAnalyzer::AnalyzeSubGraphAliveLocals(Graph *sub_graph, const std::vector<ValueNode *> &alive_nodes,
                                               std::vector<ValueNode *> *sub_graph_outputs) {
  bool finish = true;
  auto func_graph_builder = sub_graph->func_graph_builder();
  MS_EXCEPTION_IF_NULL(func_graph_builder);
  func_graph_builder->ClearOutputNodes();

  auto &captured = GetCaptureInfo().captured_;
  auto &values = GetCaptureInfo().interpret_.values;
  auto &outputs_opt = GetCaptureInfo().outputs_optimize_;
  auto &sub_outputs = *sub_graph_outputs;
  auto &traced_nodes = sub_graph->GetTracedNodes();
  //  bool has_outputs_optimize = false;

  std::list<ValueNode *> nodes(alive_nodes.begin(), alive_nodes.end());
  while (!nodes.empty()) {
    auto node = nodes.front();
    nodes.pop_front();
    if (IsNonLocalValue(node)) {
      MS_LOG(INFO) << "Skip non local value used as graph output: " << node->ToString();
      continue;
    }
    // This node is defined out of the graph
    if (std::find(values.begin(), values.end(), node) != values.end()) {
      continue;
    }
    // This node has been added to the subgraph output
    if (std::find(sub_outputs.begin(), sub_outputs.end(), node) != sub_outputs.end()) {
      continue;
    }
    // This node has been added to the output
    if (std::find(captured.outputs.begin(), captured.outputs.end(), node) != captured.outputs.end()) {
      continue;
    }
    // This node has been handle
    if (std::find(outputs_opt.operations.begin(), outputs_opt.operations.end(), node) != outputs_opt.operations.end()) {
      continue;
    }
    auto &replaced_nodes = GetCaptureInfo().replaced_nodes_;
    if (replaced_nodes.find(node) != replaced_nodes.end()) {
      MS_LOG(DEBUG) << "Already added as replaced_nodes: " << node->ToString();
      continue;
    }

    if (IsLoadDeref(node)) {
      MS_LOG(INFO) << "Handle free variable node: " << node->ToString();
      //      has_outputs_optimize = true;
      ADD_NODE(outputs_opt.operations, node);
      MS_EXCEPTION_IF_CHECK_FAIL(node->getInputs().size() == 1, "inputs.size() should be 1");
      auto binary_subscr = node->getInputs()[0];
      ADD_NODE(outputs_opt.operations, binary_subscr);
      MS_EXCEPTION_IF_CHECK_FAIL(binary_subscr->getInputs().size() == 2, "inputs.size() should be 2");
      auto load_attr = binary_subscr->getInputs()[0];
      ADD_NODE(outputs_opt.operations, load_attr);
      MS_EXCEPTION_IF_CHECK_FAIL(node->getInputs().size() == 1, "inputs.size() should be 1");
      auto src_node = load_attr->getInputs()[0];
      nodes.push_back(src_node);
      continue;
    }

    if (func_graph_builder->AddOutput(node->abstract_wrapper(), true)) {
      MS_LOG(INFO) << "Add subgraph output success: " << node->ToString();
      sub_graph_outputs->push_back(node);
      continue;
    }
    MS_LOG(INFO) << "Add subgraph output failed: " << node->ToString();

    //    ADD_NODE(outputs_opt.operations, node);
    //    if (Opcode(node->GetOpcode()).IsCall()) {
    //      MS_LOG(INFO) << "This call node will executed in pynative: " << node->ToString();
    //    }
    //    auto inputs = node->getInputs();
    //    std::for_each(inputs.begin(), inputs.end(), [this, &nodes, node](ValueNode *input) {
    //      if (std::find(nodes.begin(), nodes.end(), input) == nodes.end()) {
    //        nodes.push_back(input);
    //        maybe_update_nodes_[input].push_back(node);
    //      }
    //    });
    //    continue;

    if (std::find(traced_nodes.begin(), traced_nodes.end(), node) == traced_nodes.end()) {
      MS_LOG(INFO) << "Not a traced node, abandon current subgraph: " << sub_graph << ", node: " << node->ToString();
      sub_graph->StopTraceAt(0, StopTraceReason::kStopTraceDataDependsOnGraphOut);
      func_graph_builder->ClearOutputNodes();
      sub_graph_outputs->clear();
      finish = true;
      break;
    }
    int new_break_bci = node->bci();
    if (new_break_bci <= 0 || new_break_bci >= sub_graph->GetStopTraceBci()) {
      MS_LOG(WARNING) << "Subgraph reset bci error, new bci: " << new_break_bci << ", old bci: " << node->ToString();
      // todo do not throw exception
      MS_EXCEPTION_IF_CHECK_FAIL(false, "Subgraph bci reset error!");
    }
    MS_LOG(INFO) << "Reset subgraph break bci: " << node->ToString() << ", file: \"" << GetFileName(node) << ":"
                 << node->GetLineNo() << "\"";
    sub_graph->StopTraceAt(new_break_bci, StopTraceReason::kStopTraceDataDependsOnGraphOut);
    finish = false;
    break;
  }
  //  if (has_outputs_optimize) {
  //    outputs_opt.inputs = CollectInputs(&outputs_opt.operations);
  //    UpdateUseDefOrder(&outputs_opt.operations);
  //  }
  return finish;
}

inline bool IsBreakAtCall(Graph *graph) { return FindBreakAtCall(graph) != nullptr; }

void GraphAnalyzer::ResetSideEffectRecord() const {
  // side-effect rollback, adapter later
  // sub-graph side-effect rollback, adapter later
  int break_bci = graph_->GetStopTraceBci();
  if (break_bci == -1 || graph_->GetSideEffect()->IsEmpty()) {
    return;
  }
  auto &side_effect = graph_->GetSideEffect();
  //  if (info_.captured_.operations.empty()) {
  //    MS_LOG(DEBUG) << "Has no graph, clear all side-effect";
  //    side_effect->ResetRecord({});
  //    return;
  //  }
  if (IsBreakAtCall(graph_) && !graphs_list_.empty()) {
    MS_LOG(DEBUG) << "Break at call, and need to recollect side-effect nodes for " << graphs_list_.size() << " graphs";
    std::set<ValueNode *> nodes_set;
    for (auto *graph : graphs_list_) {
      const auto &nodes = graph->CollectSideEffectRecords(graph->GetStopTraceBci());
      nodes_set.insert(nodes.begin(), nodes.end());
    }
    side_effect->ResetRecord(nodes_set);
    return;
  }
  const auto &nodes = graph_->CollectSideEffectRecords(break_bci);
  side_effect->ResetRecord({nodes.begin(), nodes.end()});

  //  const auto &nodes = graph_->GetSideEffect()->nodes();
  //  for (const auto &pair : nodes) {
  //    Graph *g = pair.first->GetGraph();
  //    if (g != nullptr && g != graph_) {
  //      MS_LOG(ERROR) << "function " << PyCodeWrapper(g->GetCodeObj()).Name()
  //                    << " has side-effect but not implement side-effect rollback";
  //      return;
  //    }
  //  }
  //  this->GraphAnalyzer::ResetSideEffectRecord();
}

namespace {
// specialize simple data, not all equal
bool IsDuplicateData(const AbstractBasePtr &left, const AbstractBasePtr &right) {
  if (left == nullptr || right == nullptr || left->tid() != right->tid()) {
    return false;
  }
  // first check ptr
  if (left == right) {
    return true;
  }
  // check type
  if (left->isa<abstract::AbstractTensor>()) {
    return false;  // tensor always not duplicate
  }
  if (left->isa<abstract::AbstractSequence>()) {
    const auto &arr_l = left->cast<abstract::AbstractSequencePtr>()->elements();
    const auto &arr_r = right->cast<abstract::AbstractSequencePtr>()->elements();
    return std::equal(arr_l.begin(), arr_l.end(), arr_r.begin(), arr_r.end(), IsDuplicateData);
  }
  if (left->isa<abstract::AbstractDictionary>()) {
    const auto &arr_l = left->cast<abstract::AbstractDictionaryPtr>()->elements();
    const auto &arr_r = right->cast<abstract::AbstractDictionaryPtr>()->elements();
    auto comp = [](const abstract::AbstractElementPair &a, const abstract::AbstractElementPair &b) {
      return IsDuplicateData(a.first, b.first) && IsDuplicateData(a.second, b.second);
    };
    return std::equal(arr_l.begin(), arr_l.end(), arr_r.begin(), arr_r.end(), comp);
  }
  if (left->isa<abstract::AbstractScalar>()) {
    return left->BuildValue() != kValueAny && *left == *right;
  }
  return false;  // invalid output
}

ValueNode *FindDuplicateData(const std::vector<ValueNode *> &nodes, size_t end_idx, ValueNode *node) {
  MS_EXCEPTION_IF_CHECK_FAIL(end_idx <= nodes.size(), "error arguments");
  const auto end_iter = nodes.begin() + end_idx;
  auto iter = std::find(nodes.begin(), end_iter, node);
  if (iter != end_iter) {
    return *iter;
  }
  iter = std::find_if(nodes.begin(), end_iter, [&node](ValueNode *k) {
    auto left = node->abstract_wrapper() ? node->abstract_wrapper()->abstract() : nullptr;
    auto right = k->abstract_wrapper() ? k->abstract_wrapper()->abstract() : nullptr;
    return IsDuplicateData(left, right) || (node->GetVobj() != nullptr && node->GetVobj() == k->GetVobj());
  });
  if (iter != end_iter) {
    return *iter;
  }
  return nullptr;
}
}  // namespace

bool GraphAnalyzer::NeedSkipAddGraphOutput(ValueNode *node) {
  const auto &values = GetCaptureInfo().interpret_.values;
  const auto &captured = GetCaptureInfo().captured_;
  const auto &outputs_optimize = GetCaptureInfo().outputs_optimize_;
  const auto &replaced = GetCaptureInfo().replaced_nodes_;
  // If the value can get from local, no need to add to graph output.
  if (IsNonLocalValue(node)) {
    MS_LOG(INFO) << "Skip non local value used as graph output: " << node->ToString();
    return true;
  }
  // This node is defined out of the graph
  if (std::find(values.begin(), values.end(), node) != values.end()) {
    return true;
  }
  // This node has been added to the output
  if (std::find(captured.outputs.begin(), captured.outputs.end(), node) != captured.outputs.end()) {
    return true;
  }
  // This node has been handle
  auto &handled_nodes = outputs_optimize.operations;
  if (std::find(handled_nodes.begin(), handled_nodes.end(), node) != handled_nodes.end()) {
    return true;
  }

  if (node->abstract_wrapper() && node->abstract_wrapper()->IsConstant()) {
    PyObject *op = node->GetVobj() ? node->GetVobj()->GetPyObject().ptr() : nullptr;
    if (op == nullptr) {
      return false;  // constant value no python object, can't make instruction
    } else if (CheckConstPyObject(op)) {
      // now, only python constant
      if (PyUnicode_Check(op) && !IsValidOutputAbstractScalar(node->abstract_wrapper()->abstract())) {
        // filter FakeNodeKey
        return false;
      }
      node->ClearInputs();
      node->SetOpcode(LOAD_CONST);
      return true;
    } else if (PySlice_Check(op)) {
      const auto &slice_inputs = node->abstract_wrapper()->GetSliceInputsPyObject();
      auto start = graph_->NewValueNode(AObject::Convert(slice_inputs[0]), LOAD_CONST, -1, {});
      auto stop = graph_->NewValueNode(AObject::Convert(slice_inputs[1]), LOAD_CONST, -1, {});
      auto step = graph_->NewValueNode(AObject::Convert(slice_inputs[2]), LOAD_CONST, -1, {});
      auto ret = graph_->NewValueNode(AObject::Convert(op), BUILD_SLICE, 3, {start, stop, step});
      GetCaptureInfo().replaced_nodes_[node] = ret;
      GetCaptureInfo().outputs_optimize_.operations.push_back(ret);
    }
  }
  // remove duplicate data
  auto duplicate_data = FindDuplicateData(captured.outputs, captured.outputs.size(), node);
  if (duplicate_data == nullptr) {
    duplicate_data = FindDuplicateData(outputs_optimize.outputs, outputs_optimize.outputs.size(), node);
  }
  if (duplicate_data != nullptr) {
    GetCaptureInfo().replaced_nodes_[node] = duplicate_data;
    MS_LOG(INFO) << "skip same data: [" << node->ToString() << "] and [" << duplicate_data->ToString();
    return true;
  }
  auto iter_replaced = replaced.find(node);
  if (iter_replaced != replaced.end()) {
    MS_LOG(INFO) << "duplicate node " << node->ToString();
    return NeedSkipAddGraphOutput(iter_replaced->second);
  }
  return false;
}

ValueNode *GraphAnalyzer::GetBuiltinMethodNode(std::vector<ValueNode *> *out, const std::string &name,
                                               const std::string &cls) {
  PyObject *builtin_module = PyEval_GetBuiltins();
  MS_EXCEPTION_IF_NULL(builtin_module);
  if (PyModule_Check(builtin_module)) {
    builtin_module = PyModule_GetDict(builtin_module);
    MS_EXCEPTION_IF_NULL(builtin_module);
  }
  py::object builtin_object;
  if (cls.empty()) {
    auto method = PyDict_GetItemString(builtin_module, name.c_str());
    builtin_object = py::reinterpret_borrow<py::object>(method);
  } else {
    auto cls_object = PyDict_GetItemString(builtin_module, cls.c_str());
    MS_EXCEPTION_IF_NULL(cls_object);
    auto method = PyObject_GetAttrString(cls_object, name.c_str());
    builtin_object = py::reinterpret_steal<py::object>(method);
  }
  MS_EXCEPTION_IF_NULL(builtin_object.ptr());
  auto method_node = graph_->NewValueNode(AObject::Convert(builtin_object), LOAD_CONST, 0, {});
  out->push_back(method_node);
  return method_node;
}

namespace {
void UpdateNodeInputs(Graph *graph, std::vector<ValueNode *> *nodes_p, std::map<ValueNode *, ValueNode *> *map_p) {
  const auto &map = *map_p;
  const auto &nodes = *nodes_p;
  auto latest = [&map](ValueNode *node) {
    int limit = 10000;
    for (auto iter = map.find(node); limit > 0 && iter != map.end(); iter = map.find(node), --limit) {
      node = iter->second;
    }
    MS_EXCEPTION_IF_CHECK_FAIL(limit > 0, "maybe circle map");
    return node;
  };
  bool changed;
  do {
    changed = false;
    // for each node check it's inputs
    for (auto node_iter = nodes.begin(); node_iter != nodes.end(); ++node_iter) {
      auto node = *node_iter;
      auto &in = node->getInputs();
      auto in_iter = std::find_if(in.begin(), in.end(), [&map](ValueNode *k) { return map.find(k) != map.end(); });
      if (in_iter == in.end()) {
        continue;  // not find, do nothing
      }
      // collect latest node
      std::vector<ValueNode *> new_in = node->getInputs();
      for (; in_iter != in.end(); ++in_iter) {
        new_in[in_iter - in.begin()] = latest(*in_iter);
      }
      // if node is a a new node, update inputs
      if (node->GetLineNo() < 0) {
        in = std::move(new_in);
        continue;
      }
      Opcode opcode(node->GetOpcode());
      ValueNode *new_node;
      if (opcode.IsCall()) {
        new_node = graph->NewCallNode(opcode, node->GetOparg(), std::move(new_in));
        new_node->SetVobj(node->GetVobj());
      } else {
        new_node = graph->NewValueNode(node->GetVobj(), opcode, node->GetOparg(), std::move(new_in), node->GetName());
      }
      (*nodes_p)[node_iter - nodes.begin()] = new_node;
      (*map_p)[node] = new_node;
      changed = true;
    }
  } while (changed);
}
}  // namespace

void GraphAnalyzer::UpdateUseDefNode() {
  auto &map = GetCaptureInfo().replaced_nodes_;
  auto &nodes = GetCaptureInfo().outputs_optimize_.operations;
  if (map.empty()) {
    UpdateUseDefOrder(&nodes);
    return;
  }
  UpdateNodeInputs(graph_, &nodes, &map);
  UpdateUseDefOrder(&nodes);
}

}  // namespace pijit
}  // namespace mindspore
