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

#include "sparse_softmax_crossentropy_with_logits_transform.h"

#include <vector>

#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr char kTransferFlag[] = "sparse_softmax_crossentropy_with_logits_transfer";
constexpr char kIsGrad[] = "is_grad";
constexpr size_t kSparseSoftmaxCrossEntropyWithLogitsOutputNum = 2;
constexpr size_t kNumofSparseSoftmaxCrossEntropyWithLogits= 2;
constexpr size_t kGradOutputSize = 1;
constexpr size_t kDependOutputSize = 1;
}

using AnfNodeIndexPair = std::pair<AnfNodePtr, int>;

void CreateTupleGetItems(const FuncGraphPtr &func_graph, const AnfNodePtr &node, size_t output_num,
                         std::vector<AnfNodePtr> *outputs) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(outputs);
  auto type_ptr = node->Type();
  auto shape_ptr = node->Shape();
  for (size_t i = 0; i < output_num; i++) {
    int64_t temp = SizeToLong(i);
    auto idx = NewValueNode(temp);
    MS_EXCEPTION_IF_NULL(idx);
    auto imm = std::make_shared<Int64Imm>(temp);
    auto abstract_scalar = std::make_shared<abstract::AbstractScalar>(imm);
    idx->set_abstract(abstract_scalar);
    auto tuple_getitem = func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), node, idx});
    tuple_getitem->set_abstract(idx->abstract());
    MS_EXCEPTION_IF_NULL(tuple_getitem);
    common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(type_ptr, i)},
                                                {common::AnfAlgo::GetOutputInferShape(node, shape_ptr, i)},
                                                tuple_getitem.get());
    (*outputs).push_back(tuple_getitem);
  }
}

// return the compute node using grad result as input
// exg: grad->depend->matmul, then return matmul node for further process.
AnfNodeIndexSet HandleBackwardNode(const AnfNodePtr &backward_node, const FuncGraphPtr &fg, const FuncGraphManagerPtr &mgr) {
  MS_EXCEPTION_IF_CHECK_FAIL(mgr->node_users().find(backward_node) != mgr->node_users().end(),
                             "Can't find grad node in nodes_users.");
  // get depend node
  const auto users = mgr->node_users()[backward_node];
  MS_EXCEPTION_IF_CHECK_FAIL(users.size() == kGradOutputSize, "The output size of grad node should be 1!");
  AnfNodePtr depend_node = (*(users.begin())).first;
  if (!IsPrimitiveCNode(depend_node, prim::kPrimDepend)) {
    MS_LOG(EXCEPTION) << "the out put of SparseSoftmaxCrossEntropyWithLogits node is not depend node.";
  }
  // get depend output node which is the 1st compute node of backpropagation
  MS_EXCEPTION_IF_CHECK_FAIL(mgr->node_users().find(depend_node) != mgr->node_users().end(),
                             "Can't find depend node in nodes_users.");
  const auto depend_users = mgr->node_users()[depend_node];

  // remove grad node of SparseSoftmaxCrossEntropyWithLogits and depend node 
  fg->DropNode(backward_node);
  return depend_users;
}

void HandleForwardNode(const AnfNodePtr &forward_node, const AnfNodeIndexSet &depend_users, const FuncGraphPtr &fg,
                       const FuncGraphManagerPtr &mgr) {
  auto cnode = forward_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  // create tuple_getitems to get the forward and backward output of SparseSoftmaxCrossEntropyWithLogits
  std::vector<AnfNodePtr> tuple_getitems;
  (void)CreateTupleGetItems(fg, forward_node, kSparseSoftmaxCrossEntropyWithLogitsOutputNum, &tuple_getitems);
  MS_EXCEPTION_IF_CHECK_FAIL(tuple_getitems.size() == kSparseSoftmaxCrossEntropyWithLogitsOutputNum,
                             "Node SparseSoftmaxCrossEntropyWithLogits output size check fail!");
  auto new_forward_node = tuple_getitems[0];
  auto new_backward_node = tuple_getitems[1];
  // connect new backward node to out node
  for (auto &depend_user : depend_users)
  mgr->SetEdge(depend_user.first, depend_user.second, new_backward_node);
  // the forward node has an output to depend node in the end of graph. e.g., depend(forwad_node, maketuple_node)
  MS_EXCEPTION_IF_CHECK_FAIL(mgr->node_users().find(forward_node) != mgr->node_users().end(),
                             "Can't find grad node in nodes_users.");
  const auto users = mgr->node_users()[forward_node];
  for (auto &iter : users) {
    auto user_node = iter.first;
    auto name = GetCNodeFuncName(user_node->cast<CNodePtr>());
    if (IsPrimitiveCNode(user_node, prim::kPrimDepend)) {
      // connect new forward node to depend node
      mgr->SetEdge(user_node, kIndex1, new_forward_node);
    }
  }
}

void DoTransform(const AnfNodePtrList &node_list) {
  auto forward_node = node_list[0];
  MS_EXCEPTION_IF_NULL(forward_node);
  auto backward_node = node_list[1];
  MS_EXCEPTION_IF_NULL(backward_node);
  auto node = backward_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(node);
  auto fg = node->func_graph();
  MS_EXCEPTION_IF_NULL(fg);
  auto mgr = fg->manager();
  MS_EXCEPTION_IF_NULL(mgr);
  auto prim = GetValueNode<PrimitivePtr>(node->input(0));
  MS_EXCEPTION_IF_NULL(prim);
  auto is_grad_val = prim->GetAttr(kIsGrad);
  MS_EXCEPTION_IF_NULL(is_grad_val);
  auto is_grad = is_grad_val->cast<BoolImmPtr>();
  MS_EXCEPTION_IF_NULL(is_grad);
  if (is_grad->IsOne() == false) {
    forward_node.swap(backward_node);
  }
  // remove the grad node and return the user nodes of depend
  auto depend_users = HandleBackwardNode(backward_node, fg, mgr);
  // connect the forward node to out node
  (void)HandleForwardNode(forward_node, depend_users, fg, mgr);
}
// Transform sparse_softmax_crossentropy_with_logits in ge pipeline
void SparseSoftmaxCrossEntropyWithLogitsTransform(const FuncGraphPtr &fg, const FuncGraphManagerPtr &manager) {
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(fg);
  AnfNodeSet all_node = manager->all_nodes();
  // Transform only execute once
  if (fg->has_flag(kTransferFlag)) {
    return;
  }
  // To store SparseSoftmaxCrossEntropyWithLogits(forward and backward)
  AnfNodePtrList node_list{};
  node_list.reserve(kNumofSparseSoftmaxCrossEntropyWithLogits);
  for (auto &node : all_node) {
    MS_EXCEPTION_IF_NULL(node);
    if (IsPrimitiveCNode(node, prim::kPrimSparseSoftmaxCrossEntropyWithLogits)) {
      node_list.emplace_back(node);
      if (node_list.size() == kNumofSparseSoftmaxCrossEntropyWithLogits) {
        break;
      }
    }
  }
  if (node_list.empty()) {
    MS_LOG(INFO) << "No need to do SparseSoftmaxCrossEntropyWithLogits transfom.";
    return;
  }
  if (node_list.size() != kNumofSparseSoftmaxCrossEntropyWithLogits) {
    MS_LOG(EXCEPTION) << "There should be two SparseSoftmaxCrossEntropyWithLogits node in graph," 
                         " but the actual number is " << node_list.size();
  }
  MS_LOG(INFO) << "Start to transform SparseSoftmaxCrossEntropyWithLogits";
  (void)DoTransform(node_list);
  MS_LOG(INFO) << "SparseSoftmaxCrossEntropyWithLogits transform success.";
  fg->set_flag(kTransferFlag, true);
}
}  // namespace opt
}  // namespace mindspore