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
#include "pipeline/pynative/composite/composite_expander.h"

#include <algorithm>
#include <memory>
#include <string>
#include "expander/infer.h"
#include "utils/anf_utils.h"
#include "frontend/optimizer/expander.h"
#include "ir/func_graph_cloner.h"

namespace mindspore {
namespace expander {
namespace composite {


NodePtrList CompositeExpander::ExtractInputs(const CNodePtr &cnode, const CompositeIRBuilder *ir_builder,
                                             const FuncGraphPtr &func_graph) {
  NodePtrList nodes;
  nodes.reserve(cnode->size());
  (void)std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(nodes),
                       [ir_builder, &func_graph](const AnfNodePtr &no) {
                         auto param = func_graph->add_parameter();
                         param->set_abstract(no->abstract());
                         return std::make_shared<Node>(param, ir_builder);
                       });
  return nodes;
}

AnfNodePtr CompositeExpander::Run(const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto infer = std::make_shared<CppInfer>();
  auto name = AnfUtils::GetCNodeName(cnode);
  auto func_graph = std::make_shared<FuncGraph>();
  CNodePtrList outputs;
  auto ir_builder = std::make_unique<CompositeIRBuilder>(name, func_graph, infer);
  auto inputs = ExtractInputs(cnode, ir_builder.get(), func_graph);
  auto &attrs = GetCNodePrimitive(cnode)->attrs();

  auto ret = ir_builder->Run(inputs, attrs, &outputs);
  if (!ret) {
    return nullptr;
  }
  size_t orig_out_cnt = 0;
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto output = outputs[i];
    ValueNodePtr prim_anf_node = output->input(0)->cast<ValueNodePtr>();
    PrimitivePtr prim = prim_anf_node->value()->cast<PrimitivePtr>();
    if (prim->name() == prim::kMakeTuple) {
      for (size_t j = 1; j < output->size(); ++j) {
        MS_LOG(ERROR) << "Set " << prim->name() << " kOrigOutIdx = " << orig_out_cnt;
        GetCNodePrimitive(output->input(j))->set_attr(expander::composite::kOrigOutIdx, MakeValue(orig_out_cnt++));
      }
    } else {
      MS_LOG(ERROR) << "Set " << prim->name() << " kOrigOutIdx = " << orig_out_cnt;
      prim->set_attr(expander::composite::kOrigOutIdx, MakeValue(orig_out_cnt++));
    }
  }


  if (outputs.size() == 0) {
    MS_LOG(INFO) << "The output of Composite Expander is empty.";
  } else if (outputs.size() == 1) {
    func_graph->set_output(outputs[0]);
  } else {
    AbstractBasePtrList out_abs_list;
    AnfNodePtrList anf_inputs;
    (void)std::transform(outputs.begin(), outputs.end(), std::back_inserter(out_abs_list),
                         [&anf_inputs](const CNodePtr &out) {
                           anf_inputs.push_back(out);
                           return out->abstract();
                         });
    auto mt = func_graph->NewCNode(prim::kPrimMakeTuple, anf_inputs);
    mt->set_abstract(std::make_shared<abstract::AbstractTuple>(out_abs_list));
    func_graph->AddNode(mt);
    func_graph->set_output(mt);
  }
  AnfNodePtrList node_inputs = {NewValueNode(func_graph)};
  (void)node_inputs.insert(node_inputs.end(), cnode->inputs().cbegin() + 1, cnode->inputs().cend());
  return cnode->func_graph()->NewCNode(node_inputs);
}
}  // namespace composite
}  // namespace expander

AnfNodePtr TryExpandCompositeNode(const AnfNodePtr &node) {
  auto expand_ptr = std::make_shared<expander::composite::CompositeExpander>();
  auto expand_node = expand_ptr->Run(node);
  auto expand_fg = GetCNodeFuncGraph(expand_node);
  if (expand_fg == nullptr) {
    MS_LOG(INFO) << "Expand Composite Node Failed!";
    return nullptr;
  }
  if (!opt::ConvertPrimToPrimPy(expand_fg)) {
    MS_LOG(INFO) << "Convert Prim To PrimPy for Expand Funcgraph Failed!";
    return nullptr;
  }
  InnerOutputExtendV2(expand_fg);
  auto new_cnode = node->cast<CNodePtr>();
  new_cnode->set_input(0, NewValueNode(expand_fg));
  return new_cnode;
}

void InsertParamIfNew(const AnfNodePtr &todo_in, AnfNodePtrList &new_param) {
  if (todo_in->isa<CNode>() && GetCNodePrimitive(todo_in->cast<CNodePtr>())->name() == prim::kMakeTuple) {
    for (size_t j = 1; j < todo_in->cast<CNodePtr>()->size(); ++j) {
      auto tuple_in = todo_in->cast<CNodePtr>()->input(j);
      if (!tuple_in->isa<ValueNode>()) {
        continue;
      }
      InsertParamIfNew(tuple_in, new_param);
    }
    return;
  }
  if (!todo_in->isa<ValueNode>()) {
    return;
  }
  for (auto p : new_param) {
    if (p == todo_in) {
      return;
    }
  }
  MS_LOG(ERROR) << "Add to gloabl param! : " << todo_in->DebugString();
  new_param.push_back(todo_in);
}

AnfNodePtrList InnerInputExtend(const FuncGraphPtr &orig_fg) {
  auto todos = TopoSort(orig_fg->get_return());
  AnfNodePtrList new_param = orig_fg->parameters();
  for (const auto &todo : todos) {
    auto todo_cnode = todo->cast<CNodePtr>();
    if (!todo_cnode || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    for (size_t in_i = 1; in_i < todo_cnode->size(); ++in_i) {
      auto todo_in = todo_cnode->input(in_i);
      InsertParamIfNew(todo_in, new_param);
    }
  }
  return new_param;
}

void InnerOutputExtendV2(const FuncGraphPtr &new_fg) {
  AnfNodePtrList inputs;
  auto todos = TopoSort(new_fg->get_return());
  AbstractBasePtrList todo_abs;
  for (const auto &todo : todos) {
    auto todo_cnode = todo->cast<CNodePtr>();
    if (!todo_cnode || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    auto prim = GetCNodePrimitive(todo);
    if (prim->HasAttr(expander::composite::kOrigOutIdx)) {
      auto index = GetValue<size_t>(prim->GetAttr(expander::composite::kOrigOutIdx));
      inputs.insert(inputs.begin() + index, todo);
      if (todo->abstract()) {
        todo_abs.insert(todo_abs.begin() + index, todo->abstract());
      }
      MS_LOG(ERROR) << "Insert original output " << prim->name() << " at = " << index;
    } else {
      MS_LOG(ERROR) << "Extent " << prim->name() << " at = " << inputs.size();
      inputs.push_back(todo);
      if (todo->abstract()) {
        todo_abs.push_back(todo->abstract());
      }
    }
  }

  for (size_t topo_idx = 0; topo_idx < inputs.size(); ++topo_idx) {
    auto prim = GetCNodePrimitive(inputs[topo_idx]);
    prim->set_attr(expander::composite::kCompOutIdx, MakeValue(topo_idx));
  }

  auto node = new_fg->NewCNode(prim::kPrimMakeTuple, inputs);
  node->set_abstract(std::make_shared<abstract::AbstractTuple>(todo_abs));
  auto output = new_fg->output();
  if (IsPrimitiveCNode(output, prim::kPrimMakeTuple)) {
    auto mng = new_fg->manager();
    if (mng == nullptr) {
      mng = Manage(new_fg, true);
      new_fg->set_manager(mng);
    }
    (void)mng->Replace(output, node);
  }
  new_fg->set_output(node);
}

FuncGraphPtr InnerOutputExtend(const FuncGraphPtr &orig_fg) {
  auto new_fg = BasicClone(orig_fg);
  AnfNodePtrList inputs;
  auto todos = TopoSort(new_fg->get_return());
  AbstractBasePtrList todo_abs;
  for (const auto &todo : todos) {
    auto todo_cnode = todo->cast<CNodePtr>();
    if (!todo_cnode || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    auto prim = GetCNodePrimitive(todo);
    if (prim->HasAttr(expander::composite::kOrigOutIdx)) {
      auto index = GetValue<size_t>(prim->GetAttr(expander::composite::kOrigOutIdx));
      inputs.insert(inputs.begin() + index, todo);
      if (todo->abstract()) {
        todo_abs.insert(todo_abs.begin() + index, todo->abstract());
      }
      MS_LOG(ERROR) << "Insert original output " << prim->name() << " at = " << index;
    } else {
      MS_LOG(ERROR) << "Extent " << prim->name() << " at = " << inputs.size();
      inputs.push_back(todo);
      if (todo->abstract()) {
        todo_abs.push_back(todo->abstract());
      }
    }
  }

  for (size_t topo_idx = 0; topo_idx < inputs.size(); ++topo_idx) {
    auto prim = GetCNodePrimitive(inputs[topo_idx]);
    prim->set_attr(expander::composite::kCompOutIdx, MakeValue(topo_idx));
  }

  auto node = new_fg->NewCNode(prim::kPrimMakeTuple, inputs);

  node->set_abstract(std::make_shared<abstract::AbstractTuple>(todo_abs));
  auto output = new_fg->output();
  if (IsPrimitiveCNode(output, prim::kPrimMakeTuple)) {
    auto mng = new_fg->manager();
    if (mng == nullptr) {
      mng = Manage(new_fg, true);
      new_fg->set_manager(mng);
    }
    (void)mng->Replace(output, node);
  }
  new_fg->set_output(node);
  return new_fg;
}
}  // namespace mindspore
