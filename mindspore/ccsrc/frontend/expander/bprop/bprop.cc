/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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
#include "frontend/expander/bprop/bprop.h"

#include <algorithm>
#include <queue>
#include <unordered_map>

#include "ops/sequence_ops.h"
#include "ops/array_ops.h"
#include "include/common/expander/core/infer.h"
#include "include/common/profiler.h"
#include "utils/anf_utils.h"
#include "include/common/debug/anf_ir_dump.h"
#include "frontend/expander/utils.h"
namespace mindspore {
namespace expander {
namespace bprop {
namespace {
void UpdateUser(const CNodePtr &cnode, const AnfNodePtrList &cnode_inputs, UserMap *users, const AnfNodePtr &dout) {
  for (size_t i = 1; i < cnode_inputs.size(); i++) {
    auto &inp = cnode_inputs[i];
    if (inp == dout || inp->isa<Parameter>()) {
      (void)users->dout_user_[inp].emplace_back(cnode, i);
    } else if (IsPrimitiveCNode(inp, prim::kPrimTupleGetItem)) {
      // record the dout's successor getitem's users
      auto getitem = inp->cast<CNodePtr>();
      auto real_input = getitem->input(kIndex1);
      if (real_input == dout) {
        (void)users->tuple_getitem_user_[inp].emplace_back(cnode, i);
      }
    }
  }
}
}  // namespace
using BpropGraphCacheMap = std::unordered_map<abstract::AbstractBasePtrList, FuncGraphPtr,
                                              abstract::AbstractBasePtrListHasher, abstract::AbstractBasePtrListEqual>;
#define BPROP_OP(name) \
  { #name, BpropGraphCacheMap() }

std::unordered_map<std::string, BpropGraphCacheMap> bprop_op_graph_map = {
  BPROP_OP(Add), BPROP_OP(Sub),     BPROP_OP(Mul),         BPROP_OP(Div),
  BPROP_OP(Neg), BPROP_OP(Reshape), BPROP_OP(BroadcastTo), BPROP_OP(TensorScatterUpdate),
  BPROP_OP(Pow)};

class ShapeCalcException : public std::runtime_error {
 public:
  using runtime_error::runtime_error;
};

class PynativeIRBuilder : public BpropIRBuilder {
 public:
  PynativeIRBuilder(const std::string &name, const FuncGraphPtr &fg, const ExpanderInferPtr &infer, UserMap *users,
                    const AnfNodePtr &dout)
      : BpropIRBuilder(name, fg, infer), users_(users), dout_(dout) {}
  ~PynativeIRBuilder() = default;

  NodePtr OutZeros(const NodePtr &node) const override {
    need_infer_ = false;
    auto ret = Emit(kZerosLikeOpName, {node});
    need_infer_ = true;
    return ret;
  }

 protected:
  NodePtr EmitGetItemValue(const NodePtrList &inputs) const {
    auto real_input = inputs[0]->get<ValueNodePtr>();
    if (real_input != nullptr) {
      auto real_input_value = real_input->value()->cast<ValueSequeuePtr>();
      if (real_input_value != nullptr) {
        auto item_idx = GetValue<int64_t>(inputs[1]->get<ValueNodePtr>()->value());
        auto valuenode = NewValueNode((*real_input_value)[item_idx]);
        valuenode->set_abstract(valuenode->value()->ToAbstract());
        return NewNode(valuenode);
      }
    }
    return nullptr;
  }

  NodePtr EmitOp(const PrimitivePtr &prim, const NodePtrList &inputs) const override {
    if (prim->name() == prim::kPrimShapeCalc->name()) {
      // temporary solution, remove this after input parameter's value is set.
      throw ShapeCalcException("ShapeCalc is not supported in pynative mode.");
    }
    if (prim->name() == kTupleGetItemOpName) {
      // if the getitem's real input is a ValueSequence, just return the real Value of that.
      auto getitem_value = EmitGetItemValue(inputs);
      if (getitem_value != nullptr) {
        return getitem_value;
      }
    }
    AnfNodePtrList cnode_inputs{NewValueNode(prim)};
    cnode_inputs.reserve(inputs.size() + 1);
    (void)std::transform(inputs.cbegin(), inputs.cend(), std::back_inserter(cnode_inputs),
                         [](const NodePtr &inp) { return inp->get(); });
    auto cnode = func_graph_->NewCNode(cnode_inputs);
    if (scope_ != nullptr) {
      cnode->set_scope(scope_);
    }
    auto node = NewNode(cnode->cast<AnfNodePtr>());
    if (need_infer_) {
      infer_->Infer(node);
    }
    // record the users
    if (users_ != nullptr) {
      UpdateUser(cnode, cnode_inputs, users_, dout_);
    }
    return node;
  }

  UserMap *users_;
  AnfNodePtr dout_;
  mutable bool need_infer_{true};
};

bool BpropExpander::Run(const CNodePtr &cnode, const std::vector<ValuePtr> &input_values) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_LOG(DEBUG) << "Begin building bprop for " << cnode->fullname_with_scope();
  bool ret = true;
  if (outputs_ != nullptr) {
    outputs_->clear();
  }
  auto node_name = AnfUtils::GetCNodeName(cnode);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeGradExpander,
                                     node_name, true);
  if (OpEnvManager::UsePyBprop(node_name)) {
    MS_LOG(DEBUG) << "Python bprop will be used for op " << node_name;
    return false;
  }
  try {
    ret = RunBprop(cnode, input_values);
  } catch (const ShapeCalcException &e) {
    MS_LOG(INFO) << "Bprop \"" << node_name << "\" encounter a problem: [" << e.what()
                 << "]. python bprop will be used.";
    if (outputs_ != nullptr) {
      outputs_->clear();
    }
    ret = false;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Bprop \"" << node_name << "\" encounter a problem: [" << e.what() << "]";
    std::rethrow_exception(std::current_exception());
  }
  MS_LOG(DEBUG) << "Finish building bprop for " << cnode->fullname_with_scope();
  return ret;
}

const mindspore::HashSet<size_t> &BpropExpander::GetUnusedInputs(const string &op_name) {
  auto handle = BpropIRBuilderFactory::Instance().GetBuilder(op_name);
  if (handle == nullptr) {
    MS_LOG(DEBUG) << "Bprop IRBuilder [" << op_name << "] is not registered in bprop expander.";
    static const mindspore::HashSet<size_t> no_handle{INT_MAX};
    return no_handle;
  }
  return handle->unused_inputs;
}

AnfNodePtrList InsertGraph(const FuncGraphPtr &subgraph, const FuncGraphPtr &graph, const AnfNodePtrList &input_nodes,
                           UserMap *users, const AnfNodePtr &dout) {
  std::unordered_map<AnfNodePtr, AnfNodePtr> node_map;
  auto parm = subgraph->parameters();
  auto output = subgraph->output();
  bool is_multi_outputs = IsPrimitiveCNode(output, prim::kPrimMakeTuple);
  auto nodes = TopoSort(subgraph->get_return(), SuccIncoming,
                        [](const AnfNodePtr &node) { return node->isa<CNode>() ? FOLLOW : EXCLUDE; });
  nodes.pop_back();
  for (size_t i = 0; i < input_nodes.size(); i++) {
    node_map[parm[i]] = input_nodes[i];
  }
  for (auto &node : nodes) {
    auto cnode = node->cast<CNodePtr>();
    AnfNodePtrList cnode_list;
    if (node == output && is_multi_outputs) {
      (void)std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(cnode_list),
                           [&node_map](const AnfNodePtr &no) { return node_map.at(no); });
      return cnode_list;
    }
    for (auto &no : cnode->inputs()) {
      if (no->isa<ValueNode>()) {
        auto value = no->cast<ValueNodePtr>()->value();
        if (value->isa<Primitive>()) {
          value = value->cast<PrimitivePtr>()->Clone();
        }
        auto value_node = NewValueNode(value);
        value_node->set_abstract(value->ToAbstract());
        cnode_list.emplace_back(value_node);
      } else {
        cnode_list.emplace_back(node_map.at(no));
      }
    }
    auto new_node = graph->NewCNode(cnode_list);
    new_node->set_abstract(node->abstract()->Clone());
    new_node->set_scope(node->scope());
    node_map[node] = new_node;
    UpdateUser(new_node, cnode_list, users, dout);
  }
  return AnfNodePtrList{node_map.at(output)};
}

bool BpropExpander::RunBprop(const CNodePtr &cnode, const std::vector<ValuePtr> &input_values) {
  auto name = AnfUtils::GetCNodeName(cnode);
  const auto prim = GetCNodePrimitive(cnode);
  mindspore::HashMap<std::string, ValuePtr> attrs;
  {
    PrimitiveReadLock read_lock(prim->shared_mutex());
    attrs = prim->attrs();
  }
  auto handle = BpropIRBuilderFactory::Instance().GetBuilder(name);
  if (handle == nullptr) {
    MS_LOG(DEBUG) << "Bprop IRBuilder [" << name << "] is not registered in bprop expander.";
    return false;
  }
  auto RunIRBuilder = [this, &prim, &attrs, &handle](PynativeIRBuilder &ir_builder,
                                                     const std::vector<ValuePtr> &input_values) {
    if (!input_values.empty()) {
      for (size_t i = 0; i < input_values.size(); ++i) {
        input_nodes_[i]->SetValue(input_values[i]);
      }
    }
    output_nodes_ = ir_builder.Run(input_nodes_, attrs, *handle, prim->instance_name());
    for (auto &node : output_nodes_) {
      // A Value node gradient will loss the trace context in pynative, so emit a node. A example is Eye.
      if (node->isa<ValueNode>()) {
        auto abs = node->abstract();
        MS_EXCEPTION_IF_NULL(abs);
        if (abs->isa<abstract::AbstractScalar>()) {
          node = ir_builder.OutZeros(ir_builder.Tensor(0, abs->BuildType()));
        } else {
          node = ir_builder.OutZeros(node);
        }
      }
    }
  };
  static const bool cache_env = (common::GetEnv("MS_DEV_BPROP_CACHE") == "on");
  bool use_cache = cache_env;
  auto iter = bprop_op_graph_map.end();
  if (use_cache) {
    iter = bprop_op_graph_map.find(name);
    use_cache = (iter != bprop_op_graph_map.end());
  }
  if (!use_cache) {
    PynativeIRBuilder ir_builder(name, cnode->func_graph(), std::make_shared<CppInfer>(), users_,
                                 cnode->inputs().back());
    input_nodes_.reserve(cnode->size());
    (void)std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(input_nodes_),
                         [&ir_builder](const AnfNodePtr &no) { return std::make_shared<Node>(no, &ir_builder); });
    RunIRBuilder(ir_builder, input_values);
    PostProcess(cnode);
    DumpResult(name);
  } else {
    BpropGraphCacheMap &bprop_map = iter->second;
    AbstractBasePtrList abs_list;
    (void)std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(abs_list),
                         [](const AnfNodePtr &no) { return no->abstract(); });
    auto &graph = bprop_map[abs_list];
    if (graph == nullptr) {
      graph = std::make_shared<FuncGraph>();
      PynativeIRBuilder ir_builder(name, graph, std::make_shared<CppInfer>(), nullptr, nullptr);
      input_nodes_.reserve(cnode->size() - 1);
      for (auto &abs : abs_list) {
        auto node = graph->add_parameter();
        node->set_abstract(abs);
        (void)input_nodes_.emplace_back(std::make_shared<Node>(node, &ir_builder));
      }
      RunIRBuilder(ir_builder, input_values);
      for (size_t i = 0; i < output_nodes_.size(); i++) {
        if (IsPrimitiveCNode(output_nodes_[i]->get(), prim::kPrimZerosLike)) {
          output_nodes_[i]->get()->set_abstract(abs_list[i]->Broaden());
        }
      }
      if (output_nodes_.size() == 1) {
        graph->set_output(output_nodes_[0]->get());
      } else {
        AnfNodePtrList new_outputs{NewValueNode(prim::kPrimMakeTuple)};
        AbstractBasePtrList abs;
        (void)std::transform(output_nodes_.cbegin(), output_nodes_.cend(), std::back_inserter(new_outputs),
                             [&abs](const NodePtr &node) {
                               abs.push_back(node->abstract());
                               return node->get();
                             });
        auto mt = graph->NewCNode(new_outputs);
        mt->set_abstract(std::make_shared<abstract::AbstractTuple>(abs));
        graph->set_output(mt);
      }
    }
    auto input_list = AnfNodePtrList(cnode->inputs().cbegin() + 1, cnode->inputs().cend());
    auto outputs = InsertGraph(graph, cnode->func_graph(), input_list, users_, cnode->inputs().back());
    outputs_->reserve(outputs.size());
    for (size_t i = 0; i < outputs.size(); i++) {
      outputs_->emplace_back(outputs[i]->cast<CNodePtr>());
    }
    DumpCacheResult(graph, name);
  }
  return true;
}

void BpropExpander::PostProcess(const CNodePtr &cnode) const {
  outputs_->reserve(output_nodes_.size());
  constexpr const size_t num_out_and_dout = 2;
  if (output_nodes_.size() + num_out_and_dout != input_nodes_.size()) {
    MS_LOG(EXCEPTION) << "For bprop [" << AnfUtils::GetCNodeName(cnode)
                      << "], the output size should be equal to input size (exclude out and dout), but got "
                      << output_nodes_.size() << " vs " << (input_nodes_.size() - num_out_and_dout);
  }
  for (size_t i = 0; i < output_nodes_.size(); i++) {
    auto out = outputs_->emplace_back(output_nodes_[i]->get<CNodePtr>());
    MS_EXCEPTION_IF_NULL(out);
    if (IsPrimitiveCNode(out, prim::kPrimZerosLike)) {
      out->set_abstract(input_nodes_[i]->get()->abstract()->Broaden());
    }
  }
}

void BpropExpander::DumpCacheResult(const FuncGraphPtr &fg, const std::string &name) const {
  static const bool dump_result = (common::GetEnv("MS_DEV_DUMP_BPROP") == "on");
  if (!dump_result) {
    return;
  }
  DumpIR("bprop/bprop_expander_" + name + ".ir", fg, true);
}

void BpropExpander::DumpResult(const std::string &name) const {
  static const bool dump_result = (common::GetEnv("MS_DEV_DUMP_BPROP") == "on");
  if (!dump_result) {
    return;
  }
  auto fg = std::make_shared<FuncGraph>();
  std::map<AnfNodePtr, AnfNodePtr> node_map;
  CNodePtrList newcnodes;
  for (auto &inp : input_nodes_) {
    auto p = fg->add_parameter();
    p->set_abstract(inp->get()->abstract());
    node_map[inp->get()] = p;
  }
  std::queue<CNodePtr> que;
  (void)std::for_each(outputs_->cbegin(), outputs_->cend(), [&que](const CNodePtr &cnode) { que.push(cnode); });

  while (!que.empty()) {
    auto node = que.front();
    que.pop();
    if (node_map.count(node) != 0) {
      continue;
    }
    auto new_node = fg->NewCNode(node->inputs());
    new_node->CloneCNodeInfo(node);
    new_node->set_fullname_with_scope(node->fullname_with_scope());
    node_map[node] = new_node;
    newcnodes.push_back(new_node);
    for (size_t i = 1; i < node->size(); ++i) {
      const auto &inp = node->input(i);
      if (inp->isa<CNode>() && node_map.count(inp) == 0) {
        que.push(inp->cast<CNodePtr>());
      }
    }
  }

  for (auto &cnode : newcnodes) {
    for (size_t i = 1; i < cnode->size(); i++) {
      if (node_map.count(cnode->input(i)) != 0) {
        cnode->set_input(i, node_map[cnode->input(i)]);
      }
    }
  }

  if (outputs_->size() == 1) {
    fg->set_output(node_map[(*outputs_)[0]]);
  } else {
    AnfNodePtrList new_outputs{NewValueNode(prim::kPrimMakeTuple)};
    AbstractBasePtrList abs;
    (void)std::transform(outputs_->cbegin(), outputs_->cend(), std::back_inserter(new_outputs),
                         [&node_map, &abs](const CNodePtr &node) {
                           abs.push_back(node->abstract());
                           return node_map[node];
                         });
    auto mt = fg->NewCNode(new_outputs);
    mt->set_abstract(std::make_shared<abstract::AbstractTuple>(abs));
    fg->set_output(mt);
  }
  DumpIR("bprop/bprop_expander_" + name + ".ir", fg, true);

  if (users_ != nullptr) {
    for (auto &uiter : users_->dout_user_) {
      for (auto &iter : uiter.second) {
        auto user = iter.first.lock();
        if (user == nullptr) {
          continue;
        }
        MS_LOG(INFO) << "Node " << uiter.first->ToString() << " user: " << user->fullname_with_scope()
                     << "  index: " << iter.second;
      }
    }
  }
}

class LazyInfer : public CppInfer {
 public:
  void Infer(const NodePtr &) override { return; }

  AbstractBasePtr GetAbstract(const NodePtr &node) override {
    auto anfnode = node->get();
    if (anfnode->abstract() == nullptr) {
      InferNow(anfnode);
    }
    return anfnode->abstract();
  }

 protected:
  void InferNow(const AnfNodePtr &node) {
    if (node->isa<CNode>()) {
      auto cnode = node->cast<CNodePtr>();
      for (size_t i = 1; i < cnode->size(); i++) {
        if (cnode->input(i)->abstract() == nullptr) {
          InferNow(cnode->input(i));
        }
      }
    }
    CppInfer::InferAnfnode(node);
  }
};

class GraphModeBuilder : public BpropIRBuilder {
 public:
  GraphModeBuilder(const std::string &name, const FuncGraphPtr &func_graph, const ExpanderInferPtr &infer)
      : BpropIRBuilder(name, func_graph, infer) {}

  NodePtrList Build(const NodePtrList &inputs, const DAttr &attrs, const BpropHandle &handle,
                    const std::string &instance_name) {
    auto outputs = Run(inputs, attrs, handle, instance_name);
    auto mt = this->MakeTuple(outputs)->get();
    func_graph_->set_output(mt);
    if (has_ctrl_flow_) {
      // clear all abstract, to let the specializer re-infer the subgraph of controlflow graphs.
      auto todos = TopoSort(func_graph_->get_return(), SuccDeeperSimple, AlwaysInclude);
      for (auto &no : todos) {
        no->set_abstract(nullptr);
        if (IsValueNode<FuncGraph>(no)) {
          auto fg = GetValueNode<FuncGraphPtr>(no);
          for (auto &p : fg->parameters()) {
            p->set_abstract(nullptr);
          }
        }
      }
    }
    return outputs;
  }

 protected:
  NodePtr EmitOp(const PrimitivePtr &prim, const NodePtrList &inputs) const override {
    if (prim->name() == "Switch") {
      has_ctrl_flow_ = true;
    }
    auto primpy = ConvertPrimToPrimPy(prim);
    AnfNodePtrList cnode_inputs = {NewValueNode(primpy ? primpy : prim)};
    cnode_inputs.reserve(inputs.size() + 1);
    (void)std::transform(inputs.cbegin(), inputs.cend(), std::back_inserter(cnode_inputs), [](const NodePtr &no) {
      MS_EXCEPTION_IF_NULL(no);
      return no->get();
    });
    auto cnode = func_graph_->NewCNode(cnode_inputs);
    if (scope_ != nullptr) {
      cnode->set_scope(scope_);
    }
    auto node = NewNode(cnode->cast<AnfNodePtr>());
    infer_->Infer(node);
    return node;
  }

  mutable bool has_ctrl_flow_{false};
};

bool ExpandBpropInGraphMode(const BpropHandle *handle, const PrimitivePtr &prim, const FuncGraphPtr &graph) {
  static const bool use_imm_infer = (common::GetEnv("MS_DEV_BPROP_IMM_INFER") == "on");
  static const bool dump_result = (common::GetEnv("MS_DEV_DUMP_BPROP") == "on");
  auto name = prim->name();
  if (handle == nullptr) {
    MS_LOG(DEBUG) << "Bprop IRBuilder [" << name << "] is not registered in bprop expander.";
    return false;
  }
  ExpanderInferPtr infer;
  if (use_imm_infer) {
    infer = std::make_shared<CppInfer>();
  } else {
    infer = std::make_shared<LazyInfer>();
  }
  GraphModeBuilder ir_builder(name, graph, infer);
  auto &parameters = graph->parameters();
  NodePtrList inputs;
  inputs.reserve(parameters.size());
  (void)std::transform(parameters.cbegin(), parameters.cend(), std::back_inserter(inputs),
                       [&ir_builder](const AnfNodePtr &no) { return std::make_shared<Node>(no, &ir_builder); });
  auto outputs = ir_builder.Build(inputs, prim->attrs(), *handle, prim->instance_name());
  if (outputs.empty()) {
    MS_LOG(DEBUG) << "The output nodes of bprop function [" << name << "] is empty.";
    return false;
  }
  if (dump_result) {
    DumpIR("bprop/bprop_expander_" + name + ".ir", graph, true);
  }
  return true;
}

#ifdef _MSC_VER
void RegGradArrayOps();
void RegGradClipOps();
void RegGradCommOps();
void RegGradDebugOps();
void RegGradImageOps();
void RegGradImplementationsOps();
void RegGradInnerOps();
void RegGradLinalgOps();
void RegGradMathOps();
void RegGradNnOps();
void RegGradOtherOps();
void RegGradQuantOps();
void RegGradScipyOps();
void RegGradSparseOps();

WinBpropRegister::WinBpropRegister() {
  RegGradArrayOps();
  RegGradClipOps();
  RegGradCommOps();
  RegGradDebugOps();
  RegGradImageOps();
  RegGradImplementationsOps();
  RegGradInnerOps();
  RegGradLinalgOps();
  RegGradMathOps();
  RegGradNnOps();
  RegGradOtherOps();
  RegGradQuantOps();
  RegGradScipyOps();
  RegGradSparseOps();
}
#endif
}  // namespace bprop
}  // namespace expander
}  // namespace mindspore
