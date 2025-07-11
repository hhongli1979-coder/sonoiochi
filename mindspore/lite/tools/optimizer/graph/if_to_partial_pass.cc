/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#define USE_DEPRECATED_API
#include "tools/optimizer/graph/if_to_partial_pass.h"
#include <op_def/other_ops.h>
#include <vector>
#include <memory>
#include <algorithm>
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "include/errorcode.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/common/node_util.h"
#include "nnacl/op_base.h"
#include "mindspore/core/include/abstract/abstract_function.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"

namespace mindspore::opt {

int IfToPartialPass::ColloctIfNodes(const FuncGraphPtr &fg, std::set<AnfNodePtr> *control_flow_node) {
  // notice: fg->nodes() is not work in this pass, cause too many useless parameter have been created.
  auto node_list = TopoSort(fg->get_return());
  for (auto &node : node_list) {
    MS_ASSERT(node != nullptr);
    if (utils::isa<CNodePtr>(node) && CheckPrimitiveType(node, prim::kPrimIf)) {
      control_flow_node->insert(node);
    }
  }

  return RET_SUCCESS;
}

int IfToPartialPass::CreateIfPartialNodeExternalInputs(const CNodePtr &if_cnode, const FuncGraphPtr &partial_fg,
                                                       std::vector<AnfNodePtr> *then_partial_cnode_inputs) {
  auto if_inputs = if_cnode->inputs();
  auto fg_name_attr = partial_fg->get_attr("graph_name");
  MS_CHECK_TRUE_RET(fg_name_attr != nullptr, RET_FAILED);
  auto partial_fg_name = fg_name_attr->ToString();
  std::vector<AnfNodePtr> if_external_inputs{};
  if_external_inputs.assign(if_inputs.begin() + kIfMinInputSize, if_inputs.end());
  auto origin_then_fg_inputs = partial_fg->get_inputs();
  if (if_external_inputs.size() < origin_then_fg_inputs.size()) {
    MS_LOG(ERROR) << "graph is not right.";
    return RET_FAILED;
  }
  // collect inputs for control flow node in the order of graph input
  for (auto &fg_input : origin_then_fg_inputs) {
    auto fg_input_name = fg_input->fullname_with_scope();
    std::string p = "_parameter";
    size_t end_pos = fg_input_name.size() - p.size();
    size_t start_pos = fg_input_name.rfind("_", end_pos - 1);
    string idx_str = fg_input_name.substr(start_pos + 1, end_pos - start_pos - 1);
    auto partial_idx = 0;
    try {
      partial_idx = std::stoi(idx_str);
    } catch (const std::exception &e) {
      MS_LOG(ERROR) << "Get index failed: " << e.what();
      return RET_FAILED;
    }
    then_partial_cnode_inputs->push_back(if_external_inputs.at(partial_idx));
  }
  return RET_SUCCESS;
}

int IfToPartialPass::CreateIfPartialNode(const FuncGraphPtr &fg, const size_t &index, const CNodePtr &if_cnode,
                                         CNodePtr *then_partial_cnode) {
  auto then_vnode = if_cnode->input(index);
  MS_ASSERT(then_vnode != nullptr);
  auto then_fg = GetValueNode<std::shared_ptr<FuncGraph>>(then_vnode);
  MS_CHECK_TRUE_MSG(then_fg != nullptr, RET_FAILED, "Get value as func_graph failed.");

  // create then partial node
  ValueNodePtr then_partial_anf_primitive = lite::GetPartialPrim();
  MS_CHECK_TRUE_MSG(then_partial_anf_primitive != nullptr, RET_FAILED, "GetPartialPrim failed.");
  std::vector<AnfNodePtr> then_partial_cnode_inputs{then_partial_anf_primitive, then_vnode};
  if (CreateIfPartialNodeExternalInputs(if_cnode, then_fg, &then_partial_cnode_inputs) != RET_SUCCESS) {
    MS_LOG(ERROR) << "CreateIfPartialNodeExternalInputs failed.";
    return RET_FAILED;
  }
  // set fg inputs to then_partial_cnode inputs
  auto origin_then_fg_inputs = then_fg->get_inputs();
  *then_partial_cnode = fg->NewCNode(then_partial_cnode_inputs);
  MS_CHECK_TRUE_MSG(*then_partial_cnode != nullptr, RET_FAILED, "new cnode is nullptr");
  auto fg_name_attr = then_fg->get_attr("graph_name");
  MS_CHECK_TRUE_RET(fg_name_attr != nullptr, RET_FAILED);
  auto then_fg_name = fg_name_attr->ToString();
  (*then_partial_cnode)->set_fullname_with_scope("partial_" + then_fg_name);
  AbstractBasePtrList then_partial_args_list;
  (void)std::for_each(then_partial_cnode_inputs.cbegin() + 2, then_partial_cnode_inputs.cend(),
                      [&then_partial_args_list](const AnfNodeWeakPtr &weak_node) {
                        auto node = weak_node.lock();
                        MS_EXCEPTION_IF_NULL(node);
                        (void)then_partial_args_list.emplace_back(node->abstract());
                      });
  auto then_partial_abs = std::make_shared<abstract::PartialAbstractClosure>(
    then_fg->ToAbstract()->cast<abstract::AbstractFuncAtomPtr>(), then_partial_args_list, *then_partial_cnode);
  (*then_partial_cnode)->set_abstract(then_partial_abs);
  to_process_q.push_back(then_fg);

  return RET_SUCCESS;
}

int IfToPartialPass::CreateIfElsePartialNode(const FuncGraphPtr &main_fg, const CNodePtr &if_cnode,
                                             CNodePtr *else_partial_cnode) {
  return CreateIfPartialNode(main_fg, kIfElseIndex, if_cnode, else_partial_cnode);
}

int IfToPartialPass::CreateIfThenPartialNode(const FuncGraphPtr &main_fg, const CNodePtr &if_cnode,
                                             CNodePtr *then_partial_cnode) {
  return CreateIfPartialNode(main_fg, kIfThenIndex, if_cnode, then_partial_cnode);
}

int IfToPartialPass::ProcessIfOp(const FuncGraphPtr &fg, const std::set<AnfNodePtr> &if_nodes) {
  if (if_nodes.empty()) {
    MS_LOG(INFO) << "not found if, no need to process.";
    return RET_SUCCESS;
  }
  for (const auto &if_node : if_nodes) {
    auto if_cnode = if_node->cast<CNodePtr>();
    MS_ASSERT(if_cnode != nullptr);
    if (if_cnode->size() < kIfMinInputSize) {
      MS_LOG(ERROR) << "if input is not right.";
      return RET_FAILED;
    }

    CNodePtr then_partial_cnode = nullptr;
    int ret = CreateIfThenPartialNode(fg, if_cnode, &then_partial_cnode);
    if (ret != RET_SUCCESS) {
      MS_LOG(ERROR) << "if create then partial cnode failed, ret: " << ret;
      return ret;
    }
    CNodePtr else_partial_cnode = nullptr;
    ret = CreateIfElsePartialNode(fg, if_cnode, &else_partial_cnode);
    if (ret != RET_SUCCESS) {
      MS_LOG(ERROR) << "if create else partial cnode failed, ret: " << ret;
      return ret;
    }

    // create switch cnode
    ValueNodePtr switch_anf_primitive = lite::GetSwitchAnfPrim();
    if (switch_anf_primitive == nullptr) {
      MS_LOG(ERROR) << "GetSwitchAnfPrim failed.";
      return RET_FAILED;
    }

    //  insert switch node
    std::vector<AnfNodePtr> switch_node_inputs = {switch_anf_primitive, if_cnode->input(kIfCondIndex),
                                                  then_partial_cnode, else_partial_cnode};
    auto switch_cnode = fg->NewCNode(switch_node_inputs);
    MS_CHECK_TRUE_MSG(switch_cnode != nullptr, RET_FAILED, "NewCNode failed");
    switch_cnode->set_fullname_with_scope("if-Switch-" + if_cnode->fullname_with_scope() + "-" +
                                          fg->get_attr("graph_name")->ToString());
    switch_cnode->set_abstract(if_cnode->abstract());
    auto manager = Manage(fg, true);
    if (manager == nullptr) {
      MS_LOG(ERROR) << "Manager is nullptr!";
      return false;
    }
    manager->Replace(if_node, switch_cnode);
    UpdateManager(fg);
    fg->DropNode(if_cnode);
  }
  return RET_SUCCESS;
}

int IfToPartialPass::ProcessControlOp(const FuncGraphPtr &fg) {
  if (fg == nullptr) {
    MS_LOG(ERROR) << "fg is nullptr.";
    return RET_FAILED;
  }

  std::set<AnfNodePtr> control_flow_nodes;
  int ret = ColloctIfNodes(fg, &control_flow_nodes);
  if (ret != RET_SUCCESS) {
    MS_LOG(ERROR) << "SplitGraph failed, ret: " << ret;
    return ret;
  }

  if (control_flow_nodes.empty()) {
    MS_LOG(INFO) << "not found control flow op, no need to process.";
    return RET_SUCCESS;
  }

  ret = ProcessIfOp(fg, control_flow_nodes);
  if (ret != RET_SUCCESS) {
    MS_LOG(ERROR) << "ProcessIfOp failed.";
    return ret;
  }
  return RET_SUCCESS;
}

bool IfToPartialPass::Run(const FuncGraphPtr &fg) {
  MS_ASSERT(fg != nullptr);
  to_process_q.push_back(fg);
  while (!to_process_q.empty()) {
    auto cur_fg = to_process_q.front();
    auto cur_fg_name = cur_fg->get_attr("graph_name")->ToString();
    int ret = ProcessControlOp(cur_fg);
    if (ret != RET_SUCCESS) {
      MS_LOG(ERROR) << "ProcessControlOp for graph: " << cur_fg_name << " failed.";
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(ret);
      return false;
    }
    to_process_q.pop_front();
  }
  return true;
}
}  // namespace mindspore::opt
