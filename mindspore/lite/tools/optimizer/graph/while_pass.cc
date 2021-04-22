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
#include "tools/optimizer/graph/while_pass.h"
#include <vector>
#include <memory>
#include "ops/switch.h"
#include "ops/fusion/partial_fusion.h"
#include "include/errorcode.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/common/log_adapter.h"

namespace mindspore::opt {

ValueNodePtr WhilePass::GetSwitchAnfPrim() {
  auto switch_prim = std::make_shared<mindspore::ops::Switch>();
  ValueNodePtr switch_anf_prim = NewValueNode(switch_prim);
  return switch_anf_prim;
}

ValueNodePtr WhilePass::GetPartialAnfPrim() {
  auto partial_prim = std::make_shared<mindspore::ops::PartialFusion>();
  ValueNodePtr partial_anf_prim = NewValueNode(partial_prim);
  return partial_anf_prim;
}

CNodePtr WhilePass::CreateBodyPartialNode(const FuncGraphPtr &cond_graph, CNodePtr while_cnode) {
  auto body_vnode = while_cnode->input(kWhileBodyIndex);
  auto body_fg = GetValueNode<std::shared_ptr<FuncGraph>>(body_vnode);
  if (body_fg == nullptr) {
    MS_LOG(ERROR) << "Get value as func_graph failed.";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_FAILED);
    return nullptr;
  }

  ValueNodePtr partial_anf_primitive = GetPartialAnfPrim();
  if (partial_anf_primitive == nullptr) {
    MS_LOG(ERROR) << "GetPartialAnfPrim failed.";
    return nullptr;
  }

  std::vector<AnfNodePtr> body_partial_node_inputs{partial_anf_primitive, body_vnode};
  // todo bug here, not while node input, but cond_fg inputs
  auto cond_fg_inputs = cond_graph->get_inputs();
  body_partial_node_inputs.insert(body_partial_node_inputs.end(), cond_fg_inputs.begin(), cond_fg_inputs.end());
  auto body_partial_node = cond_graph->NewCNode(body_partial_node_inputs);
  body_partial_node->set_fullname_with_scope("CNode_" + body_fg->get_attr("graph_name")->ToString());
  // todo whether need set abstract here?
  // todo if we not come back, not need to set abstract

  // todo call the cond graph
  auto cond_partial_vnode = NewValueNode(cond_graph);
  std::vector<AnfNodePtr> cond_partial_node_inputs{cond_partial_vnode};
  // get old output
  auto body_output = body_fg->output()->cast<CNodePtr>();
  MS_ASSERT(body_output != nullptr);
  if (CheckPrimitiveType(body_output, prim::kPrimMakeTuple)) {
    for (size_t i = 1; i < body_output->inputs().size(); ++i) {
      cond_partial_node_inputs.push_back(body_output->input(i));
    }
    RemoveNode(body_fg, body_output);
  } else {
    cond_partial_node_inputs.push_back(body_output);
  }

  auto cond_partial_cnode = body_fg->NewCNode(cond_partial_node_inputs);
  cond_partial_cnode->set_fullname_with_scope(body_fg->get_attr("graph_name")->ToString() + "_call_cond_fg");
  // todo if we not come back, no need to set abstract
  body_fg->set_output(cond_partial_cnode);
  return body_partial_node;
}

CNodePtr WhilePass::CreateAfterPartialNode(const FuncGraphPtr &main_graph, const FuncGraphPtr &cond_graph,
                                           CNodePtr while_cnode) {
  // create after_fg
  FuncGraphPtr after_fg = std::make_shared<FuncGraph>();
  auto manager = main_graph->manager();
  manager->AddFuncGraph(after_fg);
  after_fg->set_attr("fmk", MakeValue(static_cast<int>(lite::converter::FmkType_TF)));
  after_fg->set_attr("graph_name", MakeValue(while_cnode->fullname_with_scope() + "_after_fg"));
  after_fg->set_manager(main_graph->manager());
  // get all after node and set to after_fg

  auto while_cnode_users = main_graph->manager()->node_users()[while_cnode];
  auto while_cnode_users_size = while_cnode_users.size();
  std::unordered_set<AnfNodePtr> seen_node{};

  std::deque<AnfNodePtr> todo(256);
  todo.clear();
  todo.push_back(main_graph->get_return());

  size_t count = 0;
  while (!todo.empty()) {
    AnfNodePtr cur_node = todo.front();
    todo.pop_front();
    if (!cur_node) {
      continue;
    }
    if (seen_node.count(cur_node) > 0) {
      continue;
    }
    (void)seen_node.insert(cur_node);
    if (count == while_cnode_users_size) {
      break;
    }
    if (cur_node == while_cnode) {
      count++;
      continue;
    }
    if (cur_node->isa<ValueNode>()) {
      continue;
    }

    if (cur_node->isa<Parameter>()) {
      auto weight_todo_node = cur_node->cast<ParameterPtr>();
      MS_ASSERT(weight_todo_node != nullptr);
      if (weight_todo_node->has_default()) {
        after_fg->AddNode(cur_node);
      }
      // todo keep parameter node shared.
      continue;
    }

    if (cur_node != main_graph->get_return()) {
      after_fg->AddNode(cur_node);
      cur_node->set_func_graph(after_fg);
      if (cur_node == main_graph->output()) {
        after_fg->set_output(cur_node, false);
      }
      RemoveNode(main_graph, cur_node);
    }

    if (utils::isa<CNodePtr>(cur_node)) {
      auto cur_cnode = utils::cast<CNodePtr>(cur_node);
      for (size_t i = 0; i < cur_cnode->inputs().size(); i++) {
        todo.push_back(cur_cnode->input(i));
      }
    }
  }

  auto after_value_node = NewValueNode(after_fg);
  ValueNodePtr partial_anf_primitive = GetPartialAnfPrim();
  if (partial_anf_primitive == nullptr) {
    MS_LOG(ERROR) << "GetPartialAnfPrim failed.";
    return nullptr;
  }

  std::unordered_map<AnfNodePtr, AnfNodePtr> replace_pairs{};

  std::vector<AnfNodePtr> after_cnode_inputs{partial_anf_primitive, after_value_node};
  // todo  input need to keep with while node user.
  for (const auto &node : after_fg->nodes()) {
    if (!CheckPrimitiveType(node, prim::kPrimTupleGetItem)) {
      continue;
    }
    auto get_tuple_item_cnode = node->cast<CNodePtr>();
    MS_ASSERT(get_tuple_item_cnode->inputs().size() == 3);
    if (get_tuple_item_cnode->input(1) != while_cnode) {
      continue;
    }

    auto index_vnode = get_tuple_item_cnode->inputs().at(2);
    if (!utils::isa<ValueNode>(index_vnode)) {
      MS_LOG(ERROR) << "TupleGetItem's input 2 is not valuenode";
      return nullptr;
    }
    auto value_node = utils::cast<ValueNodePtr>(index_vnode);
    MS_ASSERT(value_node != nullptr);

    auto input_index = value_node->value()->type()->number_type() == kNumberTypeInt64
                         ? GetValue<int64_t>(value_node->value())
                         : GetValue<int>(value_node->value());

    // todo check whether push_back while input here? one-to-one correspondence?
    auto cond_fg_inputs = cond_graph->get_inputs();
    after_cnode_inputs.push_back(cond_fg_inputs.at(input_index));
    // todo create parameter here
    auto new_parameter = after_fg->add_parameter();
    new_parameter->set_name(node->fullname_with_scope() + "_parameter");
    new_parameter->set_abstract(node->abstract());
    replace_pairs[node] = new_parameter;
  }

  for (auto &pair : replace_pairs) {
    // get all nodes in after_fg
    after_fg->manager()->Replace(pair.first, pair.second);
    after_fg->DropNode(pair.first);
  }

  auto after_partial_cnode = cond_graph->NewCNode(after_cnode_inputs);
  after_partial_cnode->set_fullname_with_scope("CNode_" + after_fg->get_attr("graph_name")->ToString());

  return after_partial_cnode;
}

bool WhilePass::RemoveNode(const FuncGraphPtr &graph, AnfNodePtr while_cnode) {
  graph->DropNode(while_cnode);
  auto manager = graph->manager();
  auto while_node_users = graph->manager()->node_users()[while_cnode];
  std::shared_ptr<FuncGraphTransaction> tr = std::make_shared<FuncGraphTransaction>(manager.get());
  if (tr == nullptr) {
    MS_LOG(ERROR) << "create FuncGraphTransaction failed";
    return false;
  }
  for (auto &node_user : while_node_users) {
    tr->SetEdge(node_user.first, node_user.second, while_cnode);
  }
  tr->Commit();
  return true;
}

bool WhilePass::Run(const FuncGraphPtr &graph) {
  if (graph == nullptr) {
    return false;
  }

  auto node_list = TopoSort(graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (!CheckPrimitiveType(node, prim::kPrimWhile)) {
      continue;
    }
    auto while_cnode = node->cast<CNodePtr>();
    MS_ASSERT(while_cnode != nullptr);
    if (while_cnode->inputs().size() < kWhileMinInputSize) {
      MS_LOG(ERROR) << "while input is not right.";
      return false;
    }

    auto cond_vnode = while_cnode->input(kWhileCondIndex);
    auto cond_fg = GetValueNode<std::shared_ptr<FuncGraph>>(cond_vnode);
    if (cond_fg == nullptr) {
      MS_LOG(ERROR) << "Get value as func_graph failed.";
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_FAILED);
      return false;
    }
    auto inputs = cond_fg->get_inputs();

    std::vector<AnfNodePtr> cond_cnode_inputs{cond_vnode};
    cond_cnode_inputs.insert(cond_cnode_inputs.end(), while_cnode->inputs().begin() + kWhileMinInputSize,
                             while_cnode->inputs().end());

    auto cond_partial_node = graph->NewCNode(cond_cnode_inputs);
    cond_partial_node->set_fullname_with_scope("CNode_" + cond_fg->get_attr("graph_name")->ToString());
    // todo cond partial set abstract (need or not?)
    // todo cond_partial_node->set_abstract(cond_fg->output()->abstract());

    // todo insert switch op
    // create switch cnode
    ValueNodePtr switch_anf_primitive = GetSwitchAnfPrim();
    if (switch_anf_primitive == nullptr) {
      MS_LOG(ERROR) << "GetSwitchAnfPrim failed.";
      return false;
    }

    auto body_cnode = CreateBodyPartialNode(cond_fg, while_cnode);
    if (body_cnode == nullptr) {
      MS_LOG(ERROR) << "CreateBodyPartialNode failed.";
      return false;
    }

    auto after_cnode = CreateAfterPartialNode(graph, cond_fg, while_cnode);
    if (after_cnode == nullptr) {
      MS_LOG(ERROR) << "CreateAfterPartialNode failed.";
      return false;
    }

    // insert switch node
    std::vector<AnfNodePtr> switch_node_inputs = {switch_anf_primitive, cond_fg->output(), body_cnode, after_cnode};
    auto switch_cnode = cond_fg->NewCNode(switch_node_inputs);
    switch_cnode->set_fullname_with_scope("Switch-" + cond_fg->get_attr("graph_name")->ToString());

    // insert call node
    std::vector<AnfNodePtr> call_node_inputs{switch_cnode};
    auto call_node = cond_fg->NewCNode(call_node_inputs);
    call_node->set_fullname_with_scope("call_" + switch_cnode->fullname_with_scope());
    cond_fg->set_output(call_node);

    // todo call after_fg while pass

    //    auto manager = graph->manager();
    //    if (!manager->Replace(while_cnode, switch_cnode)) {
    //      MS_LOG(ERROR) << "replace node failed.";
    //      return false;
    //    }

    // todo replace while node with cond_fg cnode
    if (!RemoveNode(graph, while_cnode)) {
      MS_LOG(ERROR) << "remove node failed.";
      return false;
    }

    // todo make main graph call this fg and return
    //    auto call_cnode = graph->NewCNode({cond_partial_node});
    //    graph->set_output(call_node);
    graph->set_output(cond_partial_node);

    FuncGraphPtr after_fg = nullptr;
    //    if (CheckPrimitiveType(after_cnode, prim::kPrimPartial)) {
    //      after_fg = after_cnode->input(1)->cast<ValueNodePtr>()->value()->cast<FuncGraphPtr>();
    //    } else {
    //      after_fg = after_cnode->input(0)->cast<ValueNodePtr>()->value()->cast<FuncGraphPtr>();
    //    }

    after_fg = after_cnode->input(1)->cast<ValueNodePtr>()->value()->cast<FuncGraphPtr>();
    if (after_fg == nullptr) {
      after_fg = after_cnode->input(0)->cast<ValueNodePtr>()->value()->cast<FuncGraphPtr>();
    }

    if (after_fg == nullptr) {
      MS_LOG(ERROR) << "after_fg is nullptr.";
      return false;
    }
    MS_ASSERT(after_fg != nullptr);
    this->Run(after_fg);
    break;
  }
  return true;
}
}  // namespace mindspore::opt