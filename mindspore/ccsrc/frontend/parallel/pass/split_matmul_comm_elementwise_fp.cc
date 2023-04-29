/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "frontend/parallel/pass/split_matmul_comm_elementwise_fp.h"

#include <memory>

#include "frontend/parallel/step_parallel.h"
#include "frontend/parallel/graph_util/graph_info.h"
#include "include/common/utils/utils.h"
#include "ir/pattern_matcher.h"

namespace mindspore {
namespace parallel {
namespace {
PrimitiveSet elementwise_op_white_list = {prim::kPrimCast};
constexpr int64_t kInt64Num0 = 0;
constexpr int64_t kInt64Num1 = 1;
constexpr int64_t kInt64Num2 = 2;
}  // namespace

static bool IsForwardCNode(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  return !(cnode->HasPrimalAttr(kPrimalAttrForwardUniqueId) || cnode->HasAttr(kAttrDuplicated));
}

static bool IsCareNode(const AnfNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (!IsOneOfPrimitiveCNode(cnode, elementwise_op_white_list)) {
    return false;
  }
  const auto &node_user = cnode->func_graph()->manager()->node_users()[cnode];
  return node_user.size() == kSizeOne;
}

// MatMul -> AllReduce -> Add
static bool PatternFilter(const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  if (cnode == nullptr || !IsForwardCNode(cnode)) {
    return true;
  }

  static PrimitiveSet expect_prim_type = {prim::kPrimAllReduce};
  if (!IsOneOfPrimitiveCNode(cnode, expect_prim_type)) {
    return true;
  }
  auto input_node = cnode->input(kIndex1);
  if (input_node == nullptr || !IsPrimitiveCNode(input_node, prim::kPrimMatMul)) {
    return true;
  }
  auto output_node_set = cnode->func_graph()->manager()->node_users()[cnode];
  if (output_node_set.size() != kSizeOne) {
    return true;
  }

  auto output_node = output_node_set.front().first;
  auto index = output_node_set.front().second;
  if (!IsPrimitiveCNode(output_node, prim::kPrimAdd) || index != kIndex1) {
    return true;
  }
  return false;
}

static void CopyAllAttrs(const CNodePtr &dst_cnode, const CNodePtr &src_cnode) {
  MS_EXCEPTION_IF_NULL(dst_cnode);
  MS_EXCEPTION_IF_NULL(src_cnode);
  dst_cnode->set_attrs(src_cnode->attrs());
  auto dst_prim_node = GetCNodePrimitive(dst_cnode);
  auto src_prim_node = GetCNodePrimitive(src_cnode);
  auto src_attrs = src_prim_node->attrs();
  for (const auto attr : src_attrs) {
    dst_prim_node->set_attr(attr.first, attr.second);
  }
}

static void ExpandSliceRangeToLeft(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                   const CNodePtr &split_cnode) {
  MS_EXCEPTION_IF_NULL(split_cnode);
  auto pre_node = split_cnode->input(kIndex1);
  while (IsCareNode(pre_node)) {
    auto pre_cnode = pre_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(pre_cnode);
    auto pre_node_prim = GetCNodePrimitive(pre_cnode);
    auto node_users = manager->node_users()[split_cnode];
    for (auto node_user : node_users) {
      auto tuple_get_item_node = node_user.first;
      auto tuple_get_item_node_users = manager->node_users()[tuple_get_item_node];
      auto pre_cnode_sub = func_graph->NewCNode({NewValueNode(pre_node_prim), tuple_get_item_node});
      pre_cnode_sub->set_abstract(tuple_get_item_node->abstract());
      for (auto tuple_get_item_node_user : tuple_get_item_node_users) {
        manager->SetEdge(tuple_get_item_node_user.first, tuple_get_item_node_user.second, pre_cnode_sub);
      }
    }
    manager->SetEdge(split_cnode, kIndex1, pre_cnode->input(kIndex1));
    pre_node = split_cnode->input(kIndex1);
  }
}

static void ExpandSliceRangeToRight(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                    const CNodePtr &concat_cnode) {
  while (1) {
    const auto &node_users = manager->node_users()[concat_cnode];
    if (node_users.size() != kSizeOne) {
      return;
    }
    auto next_cnode = node_users.front().first->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(next_cnode);
    auto next_cnode_prim = GetCNodePrimitive(next_cnode);
    if (!IsOneOfPrimitiveCNode(next_cnode, elementwise_op_white_list)) {
      return;
    }

    auto make_tuple_cnode = concat_cnode->input(kIndex1)->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(make_tuple_cnode);

    for (size_t i = 1; i < make_tuple_cnode->inputs().size(); ++i) {
      auto input_node = make_tuple_cnode->input(i);
      auto next_cnode_sub = func_graph->NewCNode({NewValueNode(next_cnode_prim), input_node});
      next_cnode_sub->set_abstract(input_node->abstract());
      manager->SetEdge(make_tuple_cnode, i, next_cnode_sub);
    }
    auto next_cnode_users = manager->node_users()[next_cnode];
    for (const auto &next_cnode_pair : next_cnode_users) {
      manager->SetEdge(next_cnode_pair.first, next_cnode_pair.second, concat_cnode);
    }
  }
}

static void SplitIntoInterleaved(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                 const AnfNodePtr &comm_node) {
  auto comm_cnode = comm_node->cast<CNodePtr>();
  auto matmul_cnode = comm_cnode->input(kIndex1)->cast<CNodePtr>();
  auto add_cnode = manager->node_users()[comm_cnode].front().first->cast<CNodePtr>();

  bool transpose_a = GetValue<bool>(GetCNodePrimitive(matmul_cnode)->GetAttr("transpose_a"));
  bool transpose_b = GetValue<bool>(GetCNodePrimitive(matmul_cnode)->GetAttr("transpose_b"));
  const int64_t axis_a_0 = transpose_a;
  const int64_t axis_b_1 = 1 - transpose_b;

  auto comm_primtive = GetCNodePrimitive(comm_cnode);
  auto matmul_input1 = matmul_cnode->input(kIndex1);
  auto matmul_input1_shape = BaseShapeToShape(common::AnfAlgo::GetOutputDetailShape(matmul_input1, 0));
  if (matmul_input1_shape[axis_a_0] % kInt64Num2 != 0) {
    return;
  }
  auto matmul_input2 = matmul_cnode->input(kIndex2);
  auto matmul_input2_shape = BaseShapeToShape(common::AnfAlgo::GetOutputDetailShape(matmul_input2, 0));
  auto add_input2 = add_cnode->input(kIndex2);

  // Create const value
  auto value0 = NewValueNode(MakeValue(kInt64Num0));
  auto value1 = NewValueNode(MakeValue(kInt64Num1));

  // New split(matmul_input1, axis_a_0, 2)
  auto split_cnode = func_graph->NewCNode({NewValueNode(prim::kPrimSplit), matmul_input1});
  int64_t slice_size = matmul_input1_shape[axis_a_0] / kInt64Num2;
  AddCNodePrimAttr(split_cnode, kAttrAxis, MakeValue(axis_a_0));
  AddCNodePrimAttr(split_cnode, kAttrOutputNum, MakeValue(kInt64Num2));
  AddCNodePrimAttr(split_cnode, kAttrSizeSplits, MakeValue(ShapeVector{slice_size, slice_size}));
  AddCNodePrimAttr(split_cnode, kAttrNumSplit, MakeValue(kInt64Num2));

  // branch_a: split_cnode->TupleGetItem(0)->Matmul_a->AllReduce_a->Add_a
  auto tuple_get_item_a = func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), split_cnode, value0});
  auto matmul_a = func_graph->NewCNode({NewValueNode(prim::kPrimMatMul), tuple_get_item_a, matmul_input2});
  CopyAllAttrs(matmul_a, matmul_cnode);
  auto comm_a = func_graph->NewCNode({NewValueNode(comm_primtive), matmul_a});
  CopyAllAttrs(comm_a, comm_cnode);
  CNodePtr add_a = func_graph->NewCNode({NewValueNode(prim::kPrimAdd), comm_a, add_input2});

  // branch_b: split_cnode->TupleGetItem(1)->Matmul_b->AllReduce_b(depend AllReduce_a) ->Add_b
  auto tuple_get_item_b = func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), split_cnode, value1});
  auto matmul_b = func_graph->NewCNode({NewValueNode(prim::kPrimMatMul), tuple_get_item_b, matmul_input2});
  CopyAllAttrs(matmul_b, matmul_cnode);
  auto depend = func_graph->NewCNode({NewValueNode(prim::kPrimDepend), matmul_b, comm_a});
  auto comm_b = func_graph->NewCNode({NewValueNode(comm_primtive), depend});
  CopyAllAttrs(comm_b, comm_cnode);
  auto add_b = func_graph->NewCNode({NewValueNode(prim::kPrimAdd), comm_b, add_input2});

  // New concat(MakeTuple(add_a, add_b))
  auto make_tuple_cnode = func_graph->NewCNode({NewValueNode(prim::kPrimMakeTuple), add_a, add_b});
  auto concat_cnode = func_graph->NewCNode({NewValueNode(prim::kPrimConcat), make_tuple_cnode});
  AddCNodePrimAttr(concat_cnode, kAttrAxis, MakeValue(axis_a_0));
  AddCNodePrimAttr(concat_cnode, "N", MakeValue(kInt64Num2));
  AddCNodePrimAttr(concat_cnode, kAttrInputNums, MakeValue(kInt64Num2));

  // Infer path_a abstract
  auto dtype = common::AnfAlgo::GetOutputInferDataType(matmul_input1, 0);
  ShapeVector split_single_shape = matmul_input1_shape;
  split_single_shape[axis_a_0] /= kInt64Num2;
  auto split_shape_abstract = std::make_shared<abstract::Shape>(split_single_shape);
  common::AnfAlgo::SetOutputTypeAndDetailShape({dtype, dtype}, {split_shape_abstract, split_shape_abstract},
                                               split_cnode.get());
  common::AnfAlgo::SetOutputTypeAndDetailShape({dtype}, {split_shape_abstract}, tuple_get_item_a.get());
  ShapeVector matmul_ab_shape{split_single_shape[axis_a_0], matmul_input2_shape[axis_b_1]};
  auto matmul_ab_abstract = std::make_shared<abstract::Shape>(matmul_ab_shape);
  common::AnfAlgo::SetOutputTypeAndDetailShape({dtype}, {matmul_ab_abstract}, matmul_a.get());
  comm_a->set_abstract(matmul_a->abstract());
  add_a->set_abstract(matmul_a->abstract());

  // set path_b from path_a
  tuple_get_item_b->set_abstract(tuple_get_item_a->abstract());
  matmul_b->set_abstract(matmul_a->abstract());
  comm_b->set_abstract(matmul_b->abstract());
  depend->set_abstract(comm_b->abstract());
  add_b->set_abstract(add_a->abstract());

  // set abstract for make_tuple and concat
  common::AnfAlgo::SetOutputTypeAndDetailShape({dtype, dtype}, {matmul_ab_abstract, matmul_ab_abstract},
                                               make_tuple_cnode.get());
  concat_cnode->set_abstract(add_cnode->abstract());

  // Replace graph
  auto prev_cnode = matmul_cnode->input(kIndex1);
  manager->SetEdge(split_cnode, kIndex1, prev_cnode);
  auto next_cnode_users = manager->node_users()[add_cnode];
  for (const auto &next_cnode_pair : next_cnode_users) {
    manager->SetEdge(next_cnode_pair.first, next_cnode_pair.second, concat_cnode);
  }

  // Expand slice range by white list
  ExpandSliceRangeToLeft(func_graph, manager, split_cnode);
  ExpandSliceRangeToRight(func_graph, manager, concat_cnode);
}

// From:
// MatMul -> AllReduce -> Add
// To:
//        --> TupleGetItem(0) -> MatMul_a ->                        AllReduce_a -> Add_a
// Split                                                                                 -> Concat
//        --> TupleGetItem(1) -> MatMul_b -> Depend(AllReduce_a) -> AllReduce_b -> Add_b
void SplitMatmulCommElementwiseFp(const FuncGraphPtr &func_graph) {
  static const auto is_enable = (common::GetEnv("MS_ENABLE_SPLIT_MATMUL_COMM_FP") == "1");
  if (!is_enable) {
    MS_LOG(INFO) << "MS_ENABLE_SPLIT_MATMUL_COMM_FP=0, skip it.";
    return;
  }
  if (parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kSemiAutoParallel &&
      parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kAutoParallel) {
    MS_LOG(INFO) << "SplitMatmulCommElementwiseFp is only support under [semi_]auto_parallel, skip it.";
    return;
  }

  MS_LOG(INFO) << "Step in SplitMatmulCommElementwiseFp pass.";
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto todo = DeepScopedGraphSearchWithFilter(func_graph->get_return(), AlwaysInclude, PatternFilter);
  for (const auto &node : todo) {
    SplitIntoInterleaved(func_graph, manager, node);
  }
}
}  // namespace parallel
}  // namespace mindspore
