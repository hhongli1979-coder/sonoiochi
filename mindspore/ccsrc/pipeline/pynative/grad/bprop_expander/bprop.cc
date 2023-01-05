/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "pipeline/pynative/grad/bprop_expander/bprop.h"

#include <algorithm>
#include <queue>
#include <set>
#include <unordered_set>
#include <string>
#include "expander/infer.h"
#include "utils/anf_utils.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/utils/anfalgo.h"
#include "pipeline/pynative/composite/composite_expander.h"

  namespace mindspore {
  namespace expander {
  namespace bprop {

  bool BpropExpander::Run(const CNodePtr &cnode) {
    MS_EXCEPTION_IF_NULL(cnode);
    MS_EXCEPTION_IF_NULL(outputs_);
    MS_LOG(DEBUG) << "Begin building bprop for " << cnode->fullname_with_scope();
    bool ret = true;
    outputs_->clear();
    try {
      ret = RunBprop(cnode);
    } catch (const std::exception &e) {
      auto node_name = AnfUtils::GetCNodeName(cnode);
      MS_LOG(DEBUG) << "Bprop \"" << node_name << "\" encounter a problem: [" << e.what() << "]";
      MS_LOG(INFO) << "Python bprop will be used for \"" << node_name << "\"";
      outputs_->clear();
      ret = false;
    }
    MS_LOG(DEBUG) << "Finish building bprop for " << cnode->fullname_with_scope();
    return ret;
  }
  namespace {
  constexpr size_t kOutDoutSize = 2;
  }  // namespace

  struct BpropInfo {
    AnfNodePtr id;
    NodePtrList fw_inputs_tensor;  // fw inputs tensors
    CNodePtrList fw_inputs_cnode;  // cnode of fw inputs
    NodePtr fw_output;
    NodePtr dout_of_global;        //  [douts of each (global) inputs]
    NodePtrList dout_of_consumer;  // [douts of each comsumer]

    std::string GetName() const {
      if (id != nullptr && id->isa<CNode>()) {
        return GetCNodePrimitive(id->cast<CNodePtr>())->name();
      }
      return "Unknown";
    }

    NodePtrList PackBpropInputs(const Emitter *emitter) {
      // [fw_inputs_tensor] + [fw_outputs] + sum([douts of each comsumer])
      NodePtrList bprop_inputs = fw_inputs_tensor;
      bprop_inputs.push_back(fw_output);
      bprop_inputs.push_back(GetDout(emitter));
      return bprop_inputs;
    }

    NodePtr GetDout(const Emitter *emitter) {
      NodePtrList all_dout;
      if (dout_of_global) {
        all_dout.push_back(dout_of_global);
      }
      (void)std::transform(dout_of_consumer.cbegin(), dout_of_consumer.cend(), std::back_inserter(all_dout),
                           [](const NodePtr &node) { return node; });
      if (all_dout.empty()) {
        MS_LOG(EXCEPTION) << "Fail to get dout for op " << GetName();
      }
      if (all_dout.size() == 1) {
        return all_dout[0];
      } else {
        // TODO: use ad::FunctionNode::HyperAdd instead
        auto dout_sum = emitter->Emit("AddN", {emitter->MakeTuple(all_dout)});
        return dout_sum;
      }
    }

    void Dump() {
      MS_LOG(DEBUG) << "  Start to Dump " << id << " \nName : " << GetName();
      MS_LOG(DEBUG) << "  FW Inputs: ";
      for (size_t i = 0; i < fw_inputs_tensor.size(); ++i) {
        auto in = fw_inputs_tensor[i];
        MS_LOG(DEBUG) << "     " << in << " : " << in->get()->DebugString();
        if (in->get()->isa<CNode>()) {
          auto cnode = in->get()->cast<CNodePtr>();
          MS_LOG(DEBUG) << " cnode : " << cnode;
        } else if (i < fw_inputs_cnode.size()) {
          auto cnode = fw_inputs_cnode[i];
          MS_LOG(DEBUG) << " cnode : " << cnode;
        }
      }

      MS_LOG(DEBUG) << "  FW OutPuts: ";
      if (fw_output && fw_output->get()) {
        MS_LOG(DEBUG) << "     " << fw_output << " : " << fw_output->get()->DebugString();
        if (fw_output->get()->isa<CNode>()) {
          auto cnode = fw_output->get()->cast<CNodePtr>();
          MS_LOG(DEBUG) << " cnode : " << cnode;
        }
      }

      MS_LOG(DEBUG) << "  BProp InPuts: ";
      for (auto out : dout_of_consumer) {
        if (out && out->get()) {
          MS_LOG(DEBUG) << "     " << out << " : " << out->get()->DebugString();
        }
      }
    }
  };

  using BpropInfoPtr = std::shared_ptr<BpropInfo>;
  using BpropMap = std::unordered_map<AnfNodePtr, BpropInfoPtr>;

  const std::vector<size_t> &BpropExpander::GetUnusedInputs(const CNodePtr &cnode) const {
    MS_EXCEPTION_IF_NULL(cnode);
    auto name = AnfUtils::GetCNodeName(cnode);
    auto handle = GetBpropHandle(name);
    if (handle == nullptr) {
      MS_LOG(DEBUG) << "Bprop IRBuilder [" << name << "] is not registered in bprop expander.";
      static std::vector<size_t> empty{};
      return empty;
    }
    return handle->unused_inputs;
  }

  NodePtrList BpropExpander::ExtractInputs(const CNodePtr &cnode, const BpropIRBuilder *ir_builder) {
    NodePtrList nodes;
    nodes.reserve(cnode->size());
    (void)std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(nodes),
                         [ir_builder](const AnfNodePtr &no) { return std::make_shared<Node>(no, ir_builder); });
    return nodes;
  }

  bool BpropExpander::RunBprop(const CNodePtr &cnode) {
    auto infer = std::make_shared<CppInfer>();
    auto name = AnfUtils::GetCNodeName(cnode);
    auto ir_builder = std::make_unique<BpropIRBuilder>(name, cnode->func_graph(), infer);
    auto inputs = ExtractInputs(cnode, ir_builder.get());
    auto &attrs = GetCNodePrimitive(cnode)->attrs();
    auto handle = GetBpropHandle(name);
    if (handle == nullptr) {
      MS_LOG(DEBUG) << "Bprop IRBuilder [" << name << "] is not registered in bprop expander.";
      return false;
    }
    auto output_nodes = ir_builder->Run(inputs, attrs, *handle);
    if (output_nodes.empty()) {
      MS_LOG(DEBUG) << "The output nodes of bprop function [" << name << "] is empty.";
      return false;
    }
    outputs_->reserve(output_nodes.size());
    (void)std::transform(output_nodes.cbegin(), output_nodes.cend(), std::back_inserter(*outputs_),
                         [](const NodePtr &node) {
                           auto cnode = node->get<CNodePtr>();
                           MS_EXCEPTION_IF_NULL(cnode);
                           return cnode;
                         });
    PostProcess(inputs);
    DumpResult(name, inputs);
    return true;
  }

  void BpropExpander::PostProcess(const NodePtrList &inputs) const {
    std::set<AnfNodePtr> visited;
    // do not visit the inputs again.
    std::for_each(inputs.cbegin(), inputs.cend(), [&visited](const NodePtr &node) { visited.insert(node->get()); });

    std::queue<CNodePtr> que;
    std::for_each(outputs_->cbegin(), outputs_->cend(), [&que](const CNodePtr &cnode) { que.push(cnode); });

    AnfNodePtr dout = inputs.back()->get();
    while (!que.empty()) {
      auto node = que.front();
      que.pop();
      for (size_t i = 1; i < node->size(); ++i) {
        const auto &inp = node->input(i);
        // record parameter's and dout's user
        if (users_ != nullptr) {
          if (inp == dout || inp->isa<Parameter>()) {
            (*users_)[inp].emplace_back(node, i);
          }
        }
        if (IsPrimitiveCNode(inp, prim::kPrimTupleGetItem)) {
          auto getitem = inp->cast<CNodePtr>();
          auto real_input = getitem->input(kIndex1);
          // record the dout's successor getitem's users
          if (users_ != nullptr && real_input == dout) {
            (*users_)[inp].emplace_back(node, i);
          } else if (real_input->isa<ValueNode>()) {
            // eliminate redundant getitem
            auto real_input_value = real_input->cast<ValueNodePtr>()->value();
            if (real_input_value->isa<ValueSequence>()) {
              auto item_idx = GetValue<int64_t>(getitem->input(kIndex2)->cast<ValueNodePtr>()->value());
              auto newnode = NewValueNode((*(real_input_value->cast<ValueSequencePtr>()))[item_idx]);
              newnode->set_abstract(newnode->value()->ToAbstract());
              node->set_input(i, newnode);
              continue;  // do not visit the getitem again from this node
            }
          }
        }
        if (inp->isa<CNode>() && visited.count(inp) == 0) {
          (void)visited.insert(inp);
          que.push(inp->cast<CNodePtr>());
        }
      }
    }
  }

  void BpropExpander::DumpResult(const std::string &name, const NodePtrList &inputs) const {
    static bool dump_result = (common::GetEnv("MS_DEV_DUMP_BPROP") == "on");
    if (!dump_result) {
      return;
    }
    auto fg = std::make_shared<FuncGraph>();
    std::map<AnfNodePtr, AnfNodePtr> node_map;
    CNodePtrList newcnodes;
    for (auto &inp : inputs) {
      auto p = fg->add_parameter();
      p->set_abstract(inp->get()->abstract());
      node_map[inp->get()] = p;
    }
    std::queue<CNodePtr> que;
    std::for_each(outputs_->cbegin(), outputs_->cend(), [&que](const CNodePtr &cnode) { que.push(cnode); });

    while (!que.empty()) {
      auto node = que.front();
      que.pop();
      if (node_map.count(node)) {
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
      for (auto &uiter : *users_) {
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
  };
#endif
  class CompositeOpBpropExpander : BpropExpander {
   public:
    CompositeOpBpropExpander(CNodePtrList *outputs, DoutUserType *dout_user, UserType *users, const CNodePtr &fw_cnode)
        : BpropExpander(outputs, users), fw_cnode_(fw_cnode) {}
    ~CompositeOpBpropExpander() = default;

    bool Run(const CNodePtr &bp_input_node) {
      auto infer = std::make_shared<CppInfer>();
      auto bp_name = AnfUtils::GetCNodeName(bp_input_node);
      auto fw_prim = GetCNodePrimitive(fw_cnode_);
      if (!fw_prim->HasAttr(expander::composite::kCompFuncGraph)) {
        MS_LOG(EXCEPTION) << "No forward function graph found in attr.";
      }
      auto fw_graph = fw_prim->GetAttr(expander::composite::kCompFuncGraph)->cast<FuncGraphPtr>();
      MS_EXCEPTION_IF_NULL(fw_graph);

      auto bp_func_graph = bp_input_node->func_graph();
      auto ir_builder = std::make_unique<BpropIRBuilder>(bp_name, bp_func_graph, infer);
      emitter_ = ir_builder.get();

      bp_graph_inputs_ = ExtractInputs(bp_input_node, ir_builder.get());
      InitIndex();

      auto out_anf = bp_graph_inputs_[out_index_]->get();
      ExtractOutputTensor(out_anf);

      BuildBpropMapFromFwGraph(fw_graph);
      MS_EXCEPTION_IF_CHECK_FAIL(out_ptr_list_.size() == real_kernels_.size(), "Output ptr size != real kernel size");

      auto dout_anf = bp_graph_inputs_[dout_index_]->get();
      ExtractDout(dout_anf);

      static bool dump_result = (common::GetEnv("MS_DEV_DUMP_BPROP") == "on");
      for (auto i = real_kernels_.rbegin(); i != real_kernels_.rend(); ++i) {
        auto kernel = *i;
        auto prim = GetCNodePrimitive(kernel);
        auto name = prim->name();
        auto it = bprop_map_.find(kernel);
        if (it == bprop_map_.end()) {
          MS_LOG(EXCEPTION) << "Cannot launch kernel " << name;
        }
        auto bprop_info = it->second;
        auto bprop_inputs = bprop_info->PackBpropInputs(emitter_);
        MS_LOG(INFO) << "CNode " << kernel << " prim: " << name << " bprop name = " << name;
        bprop_info->Dump();
        ir_builder->SetName(name);
        auto curr_attrs = prim->attrs();
        auto out_nodes = ir_builder->Run(bprop_inputs, curr_attrs, *GetBpropHandle(name));
        if (out_nodes.empty()) {
          MS_LOG(EXCEPTION) << "Bprop ir builder run fail for op " << ir_builder->name();
        }
        if (dump_result) {
          DumpResult(ir_builder->name(), bprop_inputs);
        }
        UpdateNextEdge(bprop_info);
      }
      UpdateGlobalDout();
      PostProcess(bp_graph_inputs_);
      if (dump_result) {
        DumpResult(bp_name, bp_graph_inputs_);
      }
      return true;
    }

   protected:
    void InitIndex() {
      if (bp_graph_inputs_.size() <= kOutDoutSize) {
        MS_LOG(EXCEPTION) << "Empty input: " << bp_graph_inputs_.size();
      }
      input_size_ = bp_graph_inputs_.size() - kOutDoutSize;
      out_index_ = input_size_;
      dout_index_ = out_index_ + 1;
    }

    // CompositeOp's output contains outputs of all meta op in the CompositeOp.
    // This function will extract the actual value ptr in it to avoid re-computation.
    void ExtractOutputTensor(const AnfNodePtr output) {
      if (!output->isa<ValueNode>()) {
        return;
      }
      auto value_node = GetValueNode(output);
      if (!value_node) {
        return;
      }
      auto AddValueNode = [this](ValuePtr value) {
        auto out_node = NewValueNode(value);
        out_node->set_abstract(value->ToAbstract());
        out_ptr_list_.push_back(std::make_shared<Node>(out_node, emitter_));
      };
      if (value_node->isa<ValueSequence>()) {
        auto comp_out = value_node->cast<ValueSequencePtr>();
        for (auto out : comp_out->value()) {
          AddValueNode(out);
        }
      } else {
        // TODO: consider other type
        AddValueNode(value_node);
      }
    }

    CNodePtrList GetTopoSortKernels(const FuncGraphPtr &fw_graph) {
      CNodePtrList todos;
      auto fw_prim = GetCNodePrimitive(fw_cnode_);
      MS_EXCEPTION_IF_NULL(fw_prim);
      MS_EXCEPTION_IF_CHECK_FAIL(fw_prim->HasAttr(expander::composite::kOrigOutSize),
                                 "Composite graph original output size is not recorded.");
      auto orig_out_size = GetValue<size_t>(fw_prim->GetAttr(expander::composite::kOrigOutSize));
      MS_LOG(INFO) << "bprop orig_out_size = " << orig_out_size;
      auto fw_output = fw_graph->output()->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(fw_output);
      auto all_todos = fw_output->inputs();
      for (size_t i = orig_out_size + 1; i < all_todos.size(); ++i) {
        auto todo_cnode = all_todos[i]->cast<CNodePtr>();
        if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
          continue;
        }
        MS_LOG(INFO) << "[Meta] No " << i << " node " << todo_cnode->DebugString();
        todos.push_back(todo_cnode);
      }
      for (size_t i = 1; i < orig_out_size + 1; ++i) {
        auto todo_cnode = all_todos[i]->cast<CNodePtr>();
        if (todo_cnode == nullptr || !AnfUtils::IsRealKernel(todo_cnode)) {
          continue;
        }
        MS_LOG(INFO) << "[Real] No " << i << " node " << todo_cnode->DebugString();
        todos.push_back(todo_cnode);
      }
      return todos;
    }

    // Store fw tensors and map that to bprop graph through AnfNodePtr (param or cnode)
    void BuildBpropMapFromFwGraph(const FuncGraphPtr &fw_graph) {
      std::unordered_map<AnfNodePtr, NodePtr> fw_tensor_map;

      // map fw parameters to bprop input tensors
      auto param = fw_graph->parameters();
      for (size_t i = 0; i < param.size(); ++i) {
        auto p = param[i];
        if (i >= input_size_) {
          MS_LOG(ERROR) << "Cannot find " << i << "-th parameter in input value";
          continue;
        }
        auto bprop_info = std::make_shared<BpropInfo>();
        auto bp_in_tensor = bp_graph_inputs_[i]->get();
        bprop_info->id = bp_in_tensor;
        bprop_map_[bp_in_tensor] = bprop_info;
        fw_tensor_map[p] = bp_graph_inputs_[i];
      }

      auto todos = GetTopoSortKernels(fw_graph);
      for (auto todo_cnode : todos) {
        auto kernel_idx = real_kernels_.size();
        real_kernels_.push_back(todo_cnode);
        auto prim = GetCNodePrimitive(todo_cnode);
        auto out_idx = GetValue<size_t>(prim->GetAttr(expander::composite::kCompOutIdx));

        MS_LOG(WARNING) << "No." << kernel_idx << " cnode " << todo_cnode
                        << " prim: " << GetCNodePrimitive(todo_cnode)->name() << " OutIdx " << out_idx
                        << " abstract: " << todo_cnode->abstract();
        auto bprop_info = std::make_shared<BpropInfo>();
        bprop_info->id = todo_cnode;
        auto todo_inputs = todo_cnode->inputs();

        // map fw input to bprop input/output tensors
        for (size_t i = 1; i < todo_inputs.size(); ++i) {
          auto todo_input = todo_inputs[i];
          bprop_info->fw_inputs_cnode.push_back(todo_input->cast<CNodePtr>());
          auto in_iter = fw_tensor_map.find(todo_input);
          if (in_iter == fw_tensor_map.end()) {
            bprop_info->fw_inputs_tensor.push_back(std::make_shared<Node>(todo_input, emitter_));
          } else {
            bprop_info->fw_inputs_tensor.push_back(in_iter->second);
          }
        }

        // record output tensor and map it to corresponding fw cnode
        bprop_info->fw_output = out_ptr_list_[out_idx];
        fw_tensor_map[todo_cnode] = bprop_info->fw_output;

        bprop_map_[todo_cnode] = bprop_info;
      }
    }

    // CompositeOp's dout contains dout ptr of `real output` op in the CompositeOp, i.e. meta ops' dout are not
    // included. This function will create a map that match the dout ptr to these `real output` cnodes.
    void ExtractDout(const AnfNodePtr dout) {
      auto dout_cnode = dout->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(dout_cnode);
      NodePtrList dout_ptr_list;
      if (GetCNodePrimitive(dout_cnode)->name() == prim::kMakeTuple) {  // multiple outputs composite op case
        for (size_t i = 1; i < dout_cnode->size(); ++i) {
          NodePtr in = std::make_shared<Node>(dout, emitter_);
          auto tuple_get_item = emitter_->TupleGetItem(in, (i - 1));
          (void)dout_ptr_list.emplace_back(tuple_get_item);
        }
      } else {
        (void)dout_ptr_list.emplace_back(std::make_shared<Node>(dout, emitter_));
      }

      size_t out_count = 0;
      for (size_t i = 0; i < real_kernels_.size(); ++i) {
        auto kernel = real_kernels_[i];
        auto prim = GetCNodePrimitive(kernel);
        if (prim->HasAttr(expander::composite::kOrigOutIdx) /* && ad::IsPrimNeedGrad(prim)*/) {
          MS_EXCEPTION_IF_CHECK_FAIL(out_count < dout_ptr_list.size(), "Cannot get doutptr");
          UpdateGlobalDout(kernel, dout_ptr_list[out_count]);
        }
      }
    }

    // This function will add edge between current node's dout and the corresponding input in fw graph.
    void UpdateNextEdge(const BpropInfoPtr &bprop_info) {
      for (size_t oidx = 0; oidx < GetOutPuts()->size(); ++oidx) {
        auto out = std::make_shared<Node>((*GetOutPuts())[oidx], emitter_);
        if (oidx >= bprop_info->fw_inputs_cnode.size()) {
          MS_LOG(EXCEPTION) << "output idx should be less than input cnode size : " << oidx << " vs "
                            << bprop_info->fw_inputs_cnode.size();
        }
        // try to update cnode edge
        bool is_cnode_consumer = UpdateConsumerDout(bprop_info->fw_inputs_cnode[oidx], out);
        if (is_cnode_consumer) {
          continue;
        }
        // try to update input tensor edge
        bool is_tensor_consumer = (oidx < bprop_info->fw_inputs_tensor.size() &&
                                   UpdateConsumerDout(bprop_info->fw_inputs_tensor[oidx]->get(), out));
        if (!is_tensor_consumer) {
          // TODO: some op may skip/stop gradient?
          MS_LOG(EXCEPTION) << "Update " << bprop_info->GetName() << " fail.";
        }
      }
      GetOutPuts()->clear();
    }

    void UpdateGlobalDout() {
      auto InsertOutput = [this](NodePtr out) {
        if (out == nullptr) {
          MS_LOG(ERROR) << "Dout is null";
          return;
        }
        auto cnode = out->get()->cast<CNodePtr>();
        if (cnode == nullptr) {
          MS_LOG(ERROR) << "Dout is not a CNode";
          return;
        }
        GetOutPuts()->push_back(cnode);
      };
      for (size_t i = 0; i < input_size_; ++i) {
        auto input = bp_graph_inputs_[i];
        auto it = bprop_map_.find(input->get());
        if (it == bprop_map_.end()) {
          MS_LOG(EXCEPTION) << "No " << i << " input not built in bprop_map";
        }
        auto bprop_info = it->second;
        InsertOutput(bprop_info->GetDout(emitter_));
      }
      if (input_size_ != GetOutPuts()->size()) {
        MS_LOG(EXCEPTION) << "Bprop input size should equal to dout size, but get " << input_size_ << " vs "
                          << GetOutPuts()->size();
      }
    }

   private:
    void UpdateGlobalDout(const AnfNodePtr &kernel, const NodePtr &dout) {
      if (bprop_map_.find(kernel) == bprop_map_.end()) {
        MS_LOG(EXCEPTION) << "Fail to find " << kernel << " in bprop map.";
      }
      MS_LOG(INFO) << "Update " << kernel << " GlobalDout : " << dout;
      bprop_map_[kernel]->dout_of_global = dout;
    }

    bool UpdateConsumerDout(const AnfNodePtr &kernel, const NodePtr &dout) {
      if (bprop_map_.find(kernel) == bprop_map_.end()) {
        return false;
      }
      MS_LOG(INFO) << "Update " << kernel << " ConsumerDout : " << dout;
      bprop_map_[kernel]->dout_of_consumer.push_back(dout);
      return true;
    }

    const CNodePtr &fw_cnode_;
    const Emitter *emitter_;
    NodePtrList bp_graph_inputs_;
    BpropMap bprop_map_;
    NodePtrList out_ptr_list_;
    CNodePtrList real_kernels_;
    size_t input_size_;
    size_t out_index_;
    size_t dout_index_;
  };
  }  // namespace bprop
  }  // namespace expander
  bool BuildBprop(const CNodePtr &fw_cnode, const CNodePtr &bp_input_node, CNodePtrList *outputs, UserType *users) {
    MS_LOG(DEBUG) << "Begin building bprop for " << bp_input_node->fullname_with_scope();
    MS_EXCEPTION_IF_NULL(fw_cnode);
    MS_EXCEPTION_IF_NULL(bp_input_node);
    MS_EXCEPTION_IF_NULL(outputs);
    MS_EXCEPTION_IF_NULL(users);
    bool ret = true;
    try {
      expander::bprop::CompositeOpBpropExpander e(outputs, nullptr, users, fw_cnode);
      ret = e.Run(bp_input_node);
    } catch (const std::exception &e) {
      auto node_name = AnfUtils::GetCNodeName(bp_input_node);
      MS_LOG(DEBUG) << "Bprop \"" << node_name << "\" encounter a problem: [" << e.what() << "]";
      MS_LOG(INFO) << "Python bprop will be used for \"" << node_name << "\"";
      outputs->clear();
      ret = false;
    }
    MS_LOG(DEBUG) << "Finish building bprop for " << bp_input_node->fullname_with_scope();
    return ret;
  }
  }  // namespace mindspore
