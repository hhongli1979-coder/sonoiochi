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

#include "frontend/parallel/pass/split_layernorm_comm_fp.h"
#include "frontend/parallel/step_parallel.h"
#include "frontend/parallel/graph_util/graph_info.h"
#include "include/common/utils/utils.h"
#include "ir/pattern_matcher.h"

namespace mindspore {
namespace parallel {
namespace {
PrimitiveSet elementwise_op_white_list = {prim::kPrimCast, prim::kPrimGeLU, prim::kPrimFastGeLU};
constexpr int64_t int64_0 = 0;
constexpr int64_t int64_1 = 1;
constexpr int64_t int64_2 = 2;
using PrimitiveIndex = std::pair<PrimitivePtr, int>;
using CNodePtrStack = std::stack<CNodePtr>;
}  // namespace

static bool IsForwardCNode(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  return !(cnode->HasPrimalAttr(kPrimalAttrForwardUniqueId) || cnode->HasAttr(kAttrDuplicated));
}

static AnfNodeIndexSet GetLayerNormFirstOutputNodeUser(const CNodePtr &layernrom_cnode) {
  MS_EXCEPTION_IF_NULL(layernrom_cnode);
  if (!IsPrimitiveCNode(layernrom_cnode, prim::kPrimLayerNorm)) {
    MS_LOG(EXCEPTION) << "The primitive type for input cnode must be LayerNorm, but got primitive type: "
                      << GetCNodePrimitive(layernrom_cnode)->name();
  }
  AnfNodeIndexSet first_output_users;
  const auto &node_users = layernrom_cnode->func_graph()->manager()->node_users()[layernrom_cnode];
  for (const auto &node_user : node_users) {
    auto node = node_user.first;
    if (!IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto tuple_get_item_index_node = cnode->input(2);
    if (!IsValueNode<Int64Imm>(tuple_get_item_index_node)) {
      continue;
    }
    auto tuple_get_item_index_value = GetValue<int64_t>(GetValueNode(tuple_get_item_index_node));
    if (tuple_get_item_index_value == int64_0) {
      first_output_users.insert(node_user);
    }
  }
  return first_output_users;
}

static AnfNodeIndexSet GetNodeUsers(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  if (IsPrimitiveCNode(cnode, prim::kPrimLayerNorm)) {
    return GetLayerNormFirstOutputNodeUser(cnode);
  }
  return cnode->func_graph()->manager()->node_users()[cnode];
}

static bool IsCareNode(const AnfNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (!IsOneOfPrimitiveCNode(cnode, elementwise_op_white_list)) {
    return false;
  }
  const auto &node_user = GetNodeUsers(cnode);
  return node_user.size() == kSizeOne;
}

// LayerNorm->TupleGetItem->Cast->AllGather->Matmul->Add->Activation->MatMul->ReduceScatter
static bool PatternFilter(const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  if (cnode == nullptr || !IsForwardCNode(cnode)) {
    return true;
  }
  if (!IsPrimitiveCNode(cnode, prim::kPrimLayerNorm)) {
    return true;
  }

  static std::vector<PrimitiveIndex> expect_primitive_list = {
    {prim::kPrimTupleGetItem, 1}, {prim::kPrimCast, 1},     {prim::kPrimAllGather, 1}, {prim::kPrimMatMul, 1},
    {prim::kPrimAdd, 1},          {prim::kPrimFastGeLU, 1}, {prim::kPrimMatMul, 1},    {prim::kPrimReduceScatter, 1}};
  AnfNodePtr cur_node = node;
  for (const auto &expect_prim : expect_primitive_list) {
    auto cur_cnode = cur_node->cast<CNodePtr>();
    auto output_node_set = GetNodeUsers(cur_cnode);
    if (output_node_set.size() != kSizeOne) {
      return true;
    }
    auto index = output_node_set.front().second;
    if (index != expect_prim.second) {
      return true;
    }
    auto next_node = output_node_set.front().first;
    auto next_cnode = next_node->cast<CNodePtr>();
    if (next_cnode == nullptr || !IsForwardCNode(next_cnode)) {
      return true;
    }
    if (!IsPrimitiveCNode(next_cnode, expect_prim.first)) {
      return true;
    }
    cur_node = next_node;
  }
  return false;
}

static void CopyAllAttrs(const CNodePtr &dst_cnode, const CNodePtr &src_cnode) {
  MS_EXCEPTION_IF_NULL(dst_cnode);
  MS_EXCEPTION_IF_NULL(src_cnode);
  dst_cnode->set_attrs(src_cnode->attrs());
  // TODO(liuluobin): Determine wheather need to set primal_attrs which "forward_comm_node_unique_id"
  //  dst_cnode->set_primal_attrs(src_cnode->primal_attrs());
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
  std::shared_ptr<abstract::Shape> slice_pre_cnode_shape_abstract;
  while (IsCareNode(pre_node)) {
    auto pre_cnode = pre_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(pre_cnode);
    auto pre_cnode_dtype = common::AnfAlgo::GetOutputInferDataType(pre_cnode, kIndex0);
    auto pre_cnode_shape = common::AnfAlgo::GetOutputInferShape(pre_cnode, kIndex0);
    auto slice_pre_cnode_shape = {pre_cnode_shape[kIndex0] / 2, pre_cnode_shape[kIndex1]};
    slice_pre_cnode_shape_abstract = std::make_shared<abstract::Shape>(slice_pre_cnode_shape);
    auto pre_node_prim = GetCNodePrimitive(pre_cnode);
    auto node_users = GetNodeUsers(split_cnode);
    for (auto node_user : node_users) {
      auto tuple_get_item_node = node_user.first;
      auto tuple_get_item_node_users = manager->node_users()[tuple_get_item_node];
      auto pre_cnode_sub = func_graph->NewCNode({NewValueNode(pre_node_prim), tuple_get_item_node});
      common::AnfAlgo::SetOutputTypeAndDetailShape({pre_cnode_dtype}, {slice_pre_cnode_shape_abstract},
                                                   pre_cnode_sub.get());
      for (auto tuple_get_item_node_user : tuple_get_item_node_users) {
        manager->SetEdge(tuple_get_item_node_user.first, tuple_get_item_node_user.second, pre_cnode_sub);
      }
    }

    manager->SetEdge(split_cnode, kIndex1, pre_cnode->input(kIndex1));
    pre_node = split_cnode->input(kIndex1);
  }
  // Refresh abstract for split and tuple_get_item
  auto new_split_cnode_dtype = common::AnfAlgo::GetOutputInferDataType(split_cnode->input(kIndex1), kIndex0);
  common::AnfAlgo::SetOutputTypeAndDetailShape({new_split_cnode_dtype, new_split_cnode_dtype},
                                               {slice_pre_cnode_shape_abstract, slice_pre_cnode_shape_abstract},
                                               split_cnode.get());
  auto node_users = GetNodeUsers(split_cnode);
  for (auto node_user : node_users) {
    common::AnfAlgo::SetOutputTypeAndDetailShape({new_split_cnode_dtype}, {slice_pre_cnode_shape_abstract},
                                                 node_user.first.get());
  }
}

static void ExpandSliceRangeToRight(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                    const CNodePtr &concat_cnode) {
  while (1) {
    const auto &node_users = GetNodeUsers(concat_cnode);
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
    auto next_cnode_users = GetNodeUsers(next_cnode);
    for (const auto &next_cnode_pair : next_cnode_users) {
      manager->SetEdge(next_cnode_pair.first, next_cnode_pair.second, concat_cnode);
    }
  }
}

static void SplitIntoInterleaved(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                 const AnfNodePtr &layernorm_node) {
  auto layernorm_cnode = layernorm_node->cast<CNodePtr>();
  auto tuple_get_item_cnode = GetNodeUsers(layernorm_cnode).front().first->cast<CNodePtr>();
  auto cast_cnode = GetNodeUsers(tuple_get_item_cnode).front().first->cast<CNodePtr>();
  auto allgather_cnode = GetNodeUsers(cast_cnode).front().first->cast<CNodePtr>();
  auto matmul1_cnode = GetNodeUsers(allgather_cnode).front().first->cast<CNodePtr>();
  if (GetValue<bool>(GetCNodePrimitive(matmul1_cnode)->GetAttr("transpose_a")) ||
      GetValue<bool>(GetCNodePrimitive(matmul1_cnode)->GetAttr("transpose_b"))) {
    return;
  }
  auto add_cnode = GetNodeUsers(matmul1_cnode).front().first->cast<CNodePtr>();
  auto fast_gelu_cnode = GetNodeUsers(add_cnode).front().first->cast<CNodePtr>();
  auto matmul2_cnode = GetNodeUsers(fast_gelu_cnode).front().first->cast<CNodePtr>();
  if (GetValue<bool>(GetCNodePrimitive(matmul2_cnode)->GetAttr("transpose_a")) ||
      GetValue<bool>(GetCNodePrimitive(matmul2_cnode)->GetAttr("transpose_b"))) {
    return;
  }
  auto reduce_scatter_cnode = GetNodeUsers(matmul2_cnode).front().first->cast<CNodePtr>();

  // Create const value
  auto value0 = NewValueNode(MakeValue(int64_0));
  auto value1 = NewValueNode(MakeValue(int64_1));

  // New split(layernorm_input1, 0, 2)
  auto layernorm_input1 = layernorm_cnode->input(kIndex1);
  auto layernorm_input1_shape = BaseShapeToShape(common::AnfAlgo::GetOutputDetailShape(layernorm_input1, 0));
  if (layernorm_input1_shape[kIndex0] % 2 != 0) {
    return;
  }
  auto split_cnode = func_graph->NewCNode({NewValueNode(prim::kPrimSplit), layernorm_input1});
  int64_t slice_size = layernorm_input1_shape[kIndex0] / 2;
  AddCNodePrimAttr(split_cnode, kAttrAxis, MakeValue(int64_0));
  AddCNodePrimAttr(split_cnode, kAttrOutputNum, MakeValue(int64_2));
  AddCNodePrimAttr(split_cnode, kAttrSizeSplits, MakeValue(ShapeVector{slice_size, slice_size}));
  AddCNodePrimAttr(split_cnode, kAttrNumSplit, MakeValue(int64_2));

  // branch_a: split_cnode->TupleGetItem(0)->LayerNorm->...->ReduceScatter->MakeTuple->Concat
  auto get_slice_a = func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), split_cnode, value0});
  auto layernorm_a = func_graph->NewCNode({NewValueNode(prim::kPrimLayerNorm), get_slice_a,
                                           layernorm_cnode->input(kIndex2), layernorm_cnode->input(kIndex3)});
  CopyAllAttrs(layernorm_a, layernorm_cnode);
  auto tuple_get_item_a =
    func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), layernorm_a, tuple_get_item_cnode->input(kIndex2)});
  auto cast_a = func_graph->NewCNode({NewValueNode(prim::kPrimCast), tuple_get_item_a, cast_cnode->input(kIndex2)});
  CopyAllAttrs(cast_a, cast_cnode);
  auto allgather_a = func_graph->NewCNode({NewValueNode(prim::kPrimAllGather), cast_a});
  CopyAllAttrs(allgather_a, allgather_cnode);
  auto matmul1_a = func_graph->NewCNode({NewValueNode(prim::kPrimMatMul), allgather_a, matmul1_cnode->input(kIndex2)});
  CopyAllAttrs(matmul1_a, matmul1_cnode);
  auto add_a = func_graph->NewCNode({NewValueNode(prim::kPrimAdd), matmul1_a, add_cnode->input(kIndex2)});
  CopyAllAttrs(add_a, add_cnode);
  auto fast_gelu_a = func_graph->NewCNode({NewValueNode(prim::kPrimFastGeLU), add_a});
  CopyAllAttrs(fast_gelu_a, fast_gelu_cnode);
  auto matmul2_a = func_graph->NewCNode({NewValueNode(prim::kPrimMatMul), fast_gelu_a, matmul2_cnode->input(kIndex2)});
  CopyAllAttrs(matmul2_a, matmul2_cnode);
  auto reduce_scatter_a = func_graph->NewCNode({NewValueNode(prim::kPrimReduceScatter), matmul2_a});
  CopyAllAttrs(reduce_scatter_a, reduce_scatter_cnode);

  // branch_b: split_cnode->TupleGetItem(0)->LayerNorm->...->ReduceScatter->MakeTuple->Concat
  auto get_slice_b = func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), split_cnode, value1});
  auto layernorm_b = func_graph->NewCNode({NewValueNode(prim::kPrimLayerNorm), get_slice_b,
                                           layernorm_cnode->input(kIndex2), layernorm_cnode->input(kIndex3)});
  CopyAllAttrs(layernorm_b, layernorm_cnode);
  auto tuple_get_item_b =
    func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), layernorm_b, tuple_get_item_cnode->input(kIndex2)});
  auto cast_b = func_graph->NewCNode({NewValueNode(prim::kPrimCast), tuple_get_item_b, cast_cnode->input(kIndex2)});
  CopyAllAttrs(cast_b, cast_cnode);
  auto allgather_b = func_graph->NewCNode({NewValueNode(prim::kPrimAllGather), cast_b});
  CopyAllAttrs(allgather_b, allgather_cnode);
  auto matmul1_b = func_graph->NewCNode({NewValueNode(prim::kPrimMatMul), allgather_b, matmul1_cnode->input(kIndex2)});
  CopyAllAttrs(matmul1_b, matmul1_cnode);
  auto add_b = func_graph->NewCNode({NewValueNode(prim::kPrimAdd), matmul1_b, add_cnode->input(kIndex2)});
  CopyAllAttrs(add_b, add_cnode);
  auto fast_gelu_b = func_graph->NewCNode({NewValueNode(prim::kPrimFastGeLU), add_b});
  CopyAllAttrs(fast_gelu_b, fast_gelu_cnode);
  auto matmul2_b = func_graph->NewCNode({NewValueNode(prim::kPrimMatMul), fast_gelu_b, matmul2_cnode->input(kIndex2)});
  CopyAllAttrs(matmul2_b, matmul2_cnode);
  auto reduce_scatter_b = func_graph->NewCNode({NewValueNode(prim::kPrimReduceScatter), matmul2_b});
  CopyAllAttrs(reduce_scatter_b, reduce_scatter_cnode);

  // New concat(MakeTuple(reduce_scatter_a, reduce_scatter_b))
  auto make_tuple_cnode =
    func_graph->NewCNode({NewValueNode(prim::kPrimMakeTuple), reduce_scatter_a, reduce_scatter_b});
  auto concat_cnode = func_graph->NewCNode({NewValueNode(prim::kPrimConcat), make_tuple_cnode});
  AddCNodePrimAttr(concat_cnode, kAttrAxis, MakeValue(int64_0));
  AddCNodePrimAttr(concat_cnode, "N", MakeValue(int64_2));
  AddCNodePrimAttr(concat_cnode, kAttrInputNums, MakeValue(int64_2));

  // Insert depend node
  auto depend_cast_b_allgather_a = func_graph->NewCNode({NewValueNode(prim::kPrimDepend), cast_b, allgather_a});
  manager->SetEdge(allgather_b, kIndex1, depend_cast_b_allgather_a);
  auto depend_matmul2_b_reduce_scatter_a =
    func_graph->NewCNode({NewValueNode(prim::kPrimDepend), matmul2_b, reduce_scatter_a});
  manager->SetEdge(reduce_scatter_b, kIndex1, depend_matmul2_b_reduce_scatter_a);
  auto depend_matmul2_a_allgather_b = func_graph->NewCNode({NewValueNode(prim::kPrimDepend), matmul2_a, allgather_b});
  manager->SetEdge(reduce_scatter_a, kIndex1, depend_matmul2_a_allgather_b);

  // Set abstract for split
  auto dtype = common::AnfAlgo::GetOutputInferDataType(layernorm_input1, 0);
  ShapeVector slice_shape = {layernorm_input1_shape[0] / 2, layernorm_input1_shape[1]};
  auto slice_shape_abstract = std::make_shared<abstract::Shape>(slice_shape);
  common::AnfAlgo::SetOutputTypeAndDetailShape({dtype, dtype}, {slice_shape_abstract, slice_shape_abstract},
                                               split_cnode.get());

  // Set abstract for branch_a
  common::AnfAlgo::SetOutputTypeAndDetailShape({dtype}, {slice_shape_abstract}, get_slice_a.get());
  common::AnfAlgo::SetOutputTypeAndDetailShape(
    {common::AnfAlgo::GetOutputInferDataType(layernorm_cnode, kIndex0),
     common::AnfAlgo::GetOutputInferDataType(layernorm_cnode, kIndex1),
     common::AnfAlgo::GetOutputInferDataType(layernorm_cnode, kIndex2)},
    {slice_shape_abstract, std::make_shared<abstract::Shape>(ShapeVector{slice_shape[kIndex0], 1}),
     std::make_shared<abstract::Shape>(ShapeVector{slice_shape[kIndex0], 1})},
    layernorm_a.get());
  common::AnfAlgo::SetOutputTypeAndDetailShape(
    {common::AnfAlgo::GetOutputInferDataType(layernorm_a, kIndex0)},
    {std::make_shared<abstract::Shape>(common::AnfAlgo::GetOutputInferShape(layernorm_a, kIndex0))},
    tuple_get_item_a.get());
  auto cast_dtype = common::AnfAlgo::GetOutputInferDataType(cast_cnode, kIndex0);
  common::AnfAlgo::SetOutputTypeAndDetailShape({cast_dtype}, {slice_shape_abstract}, cast_a.get());
  auto allgather_shape = common::AnfAlgo::GetOutputInferShape(allgather_cnode, kIndex0);
  ShapeVector slice_allgather_shape = {allgather_shape[kIndex0] / 2, allgather_shape[kIndex1]};
  common::AnfAlgo::SetOutputTypeAndDetailShape({cast_dtype}, {std::make_shared<abstract::Shape>(slice_allgather_shape)},
                                               allgather_a.get());
  ShapeVector matmul1_shape = common::AnfAlgo::GetOutputInferShape(matmul1_cnode, kIndex0);
  ShapeVector slice_matmul1_shape = {matmul1_shape[kIndex0] / 2, matmul1_shape[kIndex1]};
  common::AnfAlgo::SetOutputTypeAndDetailShape({common::AnfAlgo::GetOutputInferDataType(matmul1_cnode, kIndex0)},
                                               {std::make_shared<abstract::Shape>(slice_matmul1_shape)},
                                               matmul1_a.get());
  add_a->set_abstract(matmul1_a->abstract());
  fast_gelu_a->set_abstract(add_a->abstract());
  ShapeVector matmul2_shape = common::AnfAlgo::GetOutputInferShape(matmul2_cnode, kIndex0);
  ShapeVector slice_matmul2_shape = {matmul2_shape[kIndex0] / 2, matmul2_shape[kIndex1]};
  common::AnfAlgo::SetOutputTypeAndDetailShape({common::AnfAlgo::GetOutputInferDataType(matmul2_cnode, kIndex0)},
                                               {std::make_shared<abstract::Shape>(slice_matmul2_shape)},
                                               matmul2_a.get());
  depend_matmul2_a_allgather_b->set_abstract(matmul2_a->abstract());
  reduce_scatter_a->set_abstract(depend_matmul2_a_allgather_b->abstract());

  // Set abstract for branch_b
  get_slice_b->set_abstract(get_slice_a->abstract());
  layernorm_b->set_abstract(layernorm_a->abstract());
  tuple_get_item_b->set_abstract(tuple_get_item_a->abstract());
  cast_b->set_abstract(cast_a->abstract());
  depend_cast_b_allgather_a->set_abstract(cast_b->abstract());
  allgather_b->set_abstract(allgather_a->abstract());
  matmul1_b->set_abstract(matmul1_a->abstract());
  add_b->set_abstract(add_a->abstract());
  fast_gelu_b->set_abstract(fast_gelu_a->abstract());
  matmul2_b->set_abstract(matmul2_a->abstract());
  depend_matmul2_b_reduce_scatter_a->set_abstract(matmul2_b->abstract());
  reduce_scatter_b->set_abstract(reduce_scatter_a->abstract());

  // set abstract for make_tuple and concat
  auto output_dtype = common::AnfAlgo::GetOutputInferDataType(reduce_scatter_cnode, kIndex0);
  auto output_shape = common::AnfAlgo::GetOutputInferShape(reduce_scatter_cnode, kIndex0);
  auto slice_output_shape = {output_shape[kIndex0] / 2, output_shape[kIndex1]};
  auto output_shape_abstract = std::make_shared<abstract::Shape>(output_shape);
  auto slice_output_shape_abstract = std::make_shared<abstract::Shape>(slice_output_shape);
  common::AnfAlgo::SetOutputTypeAndDetailShape(
    {output_dtype, output_dtype}, {slice_output_shape_abstract, slice_output_shape_abstract}, make_tuple_cnode.get());
  common::AnfAlgo::SetOutputTypeAndDetailShape({output_dtype}, {output_shape_abstract}, concat_cnode.get());

  // Replace graph
  auto prev_cnode = layernorm_cnode->input(kIndex1);
  manager->SetEdge(split_cnode, kIndex1, prev_cnode);
  auto next_cnode_users = GetNodeUsers(reduce_scatter_cnode);
  for (const auto &next_cnode_pair : next_cnode_users) {
    manager->SetEdge(next_cnode_pair.first, next_cnode_pair.second, concat_cnode);
  }

  // Expand slice range by white list
  ExpandSliceRangeToLeft(func_graph, manager, split_cnode);
  ExpandSliceRangeToRight(func_graph, manager, concat_cnode);

  return;
}

void SplitLayerNormCommFp(const FuncGraphPtr &func_graph) {
  static const auto is_enable = (common::GetEnv("ENABLE_SPLIT_LAYERNORM_COMM_FP") == "1");
  if (!is_enable) {
    MS_LOG(INFO) << "ENABLE_SPLIT_LAYERNORM_COMM_FP=False, skip it.";
    return;
  }
  if (parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kSemiAutoParallel &&
      parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kAutoParallel) {
    MS_LOG(INFO) << "SplitLayerNormCommFp is only support under [semi_]auto_parallel, skip it.";
    return;
  }

  MS_LOG(INFO) << "Step in SplitLayerNormCommFp pass.";
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto todo = DeepScopedGraphSearchWithFilter(func_graph->get_return(), AlwaysInclude, PatternFilter);
  for (const auto &node : todo) {
    SplitIntoInterleaved(func_graph, manager, node);
  }
  DumpGraph(func_graph, "split_layernorm_comm_fp_end");
}
}  // namespace parallel
}  // namespace mindspore
