/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include <set>
#include <memory>
#include <algorithm>
#include "base/base.h"
#include "plugin/device/ascend/optimizer/common/gllo_utils.h"
#include "plugin/device/ascend/optimizer/ir_fusion/alltoall_allgather_batch_matmul_fusion.h"
#include "plugin/device/ascend/optimizer/ir_fusion/mc2_fusion.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "include/common/utils/anfalgo.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "op_def/math_ops.h"
#include "op_def/other_ops.h"
#include "op_def/lite_ops.h"

namespace mindspore::opt {
namespace {
constexpr int64_t kExpectedAllToAllSplitDim = 0;
constexpr int64_t kExpectedAllToAllConcatDim = 1;
const PrimitiveSet valid_act_prim_list = {prim::kPrimGeLU, prim::kPrimSiLU, prim::kPrimReLU, prim::kPrimFastGeLU};
std::unordered_map<std::string, int64_t> act_type_map = {{prim::kPrimGeLU->name(), 1},
                                                         {prim::kPrimSiLU->name(), 2},
                                                         {prim::kPrimReLU->name(), 3},
                                                         {prim::kPrimFastGeLU->name(), 4}};
using AnfNodeIndex = std::pair<AnfNodePtr, int>;
using AnfNodeIndexList = std::vector<AnfNodeIndex>;

// Copy from mindspore/ccsrc/backend/common/pass/insert_type_transform_op.cc
// TODO: Consider migrating this function to utils
abstract::AbstractBasePtr GenerateAbsByOpInfer(const PrimitivePtr &primitive, const AnfNodePtrList &input_list) {
  MS_EXCEPTION_IF_NULL(primitive);
  std::vector<AbstractBasePtr> input_args;
  (void)std::for_each(input_list.begin(), input_list.end(),
                      [&input_args](const auto &input) { (void)input_args.emplace_back(input->abstract()); });
  auto abs_opt = abstract::TryInferAbstract(primitive, input_args);
  if (!abs_opt.has_value()) {
    MS_LOG(EXCEPTION) << primitive->name() << " infer is not registered.";
  }
  auto abs = abs_opt.value();
  MS_EXCEPTION_IF_NULL(abs);
  MS_LOG(DEBUG) << "Abstract for " << primitive->name() << " is " << abs->ToString();
  return abs;
}

ValuePtr GetAttrFromCNodePrimitive(const AnfNodePtr &node, const std::string &attr_name) {
  MS_EXCEPTION_IF_NULL(node);
  auto prim = GetCNodePrimitive(node);
  MS_EXCEPTION_IF_NULL(prim);
  auto attr = prim->GetAttr(attr_name);
  if (attr == nullptr) {
    MS_LOG(EXCEPTION) << "Get attribute " << attr_name << " from node " << node->DebugString() << " failed.";
  }
  return attr;
}

bool IsValidAllToAll(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!IsPrimitiveCNode(node)) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto prim = GetCNodePrimitive(cnode);
  MS_EXCEPTION_IF_NULL(prim);
  if (!prim->HasAttr(kAttrSplitDim) || !prim->HasAttr(kAttrConcatDim)) {
    return false;
  }
  auto split_dim_attr = prim->GetAttr(kAttrSplitDim);
  auto concat_dim_attr = prim->GetAttr(kAttrConcatDim);
  MS_EXCEPTION_IF_NULL(split_dim_attr);
  MS_EXCEPTION_IF_NULL(concat_dim_attr);
  return GetValue<int64_t>(split_dim_attr) == kExpectedAllToAllSplitDim &&
         GetValue<int64_t>(concat_dim_attr) == kExpectedAllToAllConcatDim;
}

bool GetExpectedUserAndOtherUserList(const AnfNodePtr &node, const PrimitiveSet &expect_prim_set,
                                     const PrimitiveSet &skip_prim_set, bool allow_multi_user,
                                     AnfNodeIndex *expect_user, AnfNodeIndexList *other_user_list) {
  MS_EXCEPTION_IF_NULL(node);
  auto func_graph = node->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  const auto &node_user_list = manager->node_users()[node];
  if (!allow_multi_user && node_user_list.size() > 1) {
    return false;
  }

  other_user_list->clear();
  bool is_found = false;
  for (auto user : node_user_list) {
    if (is_found) {
      other_user_list->push_back(user);
      continue;
    }
    auto cur_user = user;
    while (IsOneOfPrimitiveCNode(cur_user.first, skip_prim_set)) {
      auto next_users = manager->node_users()[cur_user.first];
      if (next_users.size() > 1) {
        break;
      }
      cur_user = next_users.front();
    }
    if (IsOneOfPrimitiveCNode(cur_user.first, expect_prim_set)) {
      *expect_user = cur_user;
      is_found = true;
    } else {
      other_user_list->push_back(user);
    }
  }
  return is_found;
}

void GetAllGatherGatherDimAndLastNode(const CNodePtr &allgather_cnode, int64_t *gather_dim, CNodePtr *last_cnode) {
  MS_EXCEPTION_IF_NULL(allgather_cnode);
  if (!IsPrimitiveCNode(allgather_cnode, prim::kPrimAllGather)) {
    MS_LOG(EXCEPTION) << "Input cnode must be AllGather, but got node " << allgather_cnode->fullname_with_scope();
  }
  // default: gather_dim is 0 and last_cnode is itself.
  *gather_dim = 0;
  *last_cnode = allgather_cnode;

  auto func_graph = allgather_cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  const auto &user_list = manager->node_users()[allgather_cnode];
  if (user_list.size() > 1) {
    return;
  }
  const std::vector<PrimitivePtr> pattern = {prim::kPrimSplit, prim::kPrimTupleGetItem, prim::kPrimMakeTuple,
                                             prim::kPrimConcat};
  AnfNodePtr cur_node = allgather_cnode;
  for (auto expect_prim : pattern) {
    cur_node = manager->node_users()[cur_node].front().first;
    MS_EXCEPTION_IF_NULL(cur_node);
    if (!IsPrimitiveCNode(cur_node, expect_prim)) {
      return;
    }
  }
  auto concat_prim = GetCNodePrimitive(cur_node);
  MS_EXCEPTION_IF_NULL(concat_prim);

  *gather_dim = GetValue<int64_t>(concat_prim->GetAttr(kAttrConcatDim));
  *last_cnode = cur_node->cast<CNodePtr>();
}

CNodePtr CreateTupleGetItemCNode(const FuncGraphPtr &func_graph, const CNodePtr &pre_cnode, int64_t index) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(pre_cnode);
  auto tuple_get_item_cnode =
    func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), pre_cnode, NewValueNode(MakeValue<int64_t>(index))});
  auto shape = common::AnfAlgo::GetOutputInferShape(pre_cnode, index);
  auto dtype = common::AnfAlgo::GetOutputInferDataType(pre_cnode, index);
  common::AnfAlgo::SetOutputInferTypeAndShape({dtype}, {shape}, tuple_get_item_cnode.get());
  return tuple_get_item_cnode;
}

CNodePtr CreateReshapeCNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input_node, const ShapeVector &to_shape) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(input_node);
  auto from_shape = common::AnfAlgo::GetOutputInferShape(input_node, kIndex0);
  if (std::accumulate(from_shape.begin(), from_shape.end(), 1, std::multiplies<int64_t>()) !=
      std::accumulate(to_shape.begin(), to_shape.end(), 1, std::multiplies<int64_t>())) {
    MS_LOG(EXCEPTION) << "Failed to insert reshape behind " << input_node->fullname_with_scope() << ". From shape is "
                      << from_shape << " and to_shape is " << to_shape;
  }
  auto to_shape_node = NewValueNode(MakeValue<std::vector<int64_t>>(to_shape));
  auto reshape_cnode = func_graph->NewCNode({NewValueNode(prim::kPrimReshape), input_node, to_shape_node});
  MS_EXCEPTION_IF_NULL(reshape_cnode);
  auto dtype = common::AnfAlgo::GetOutputInferDataType(input_node, kIndex0);
  common::AnfAlgo::SetOutputInferTypeAndShape({dtype}, {to_shape}, reshape_cnode.get());
  return reshape_cnode;
}

// Insert Reshape op behind node and return reshape node if it is need to insert, else return target_node's input.
AnfNodePtr InsertReshapeCNodeBefore(const FuncGraphPtr func_graph, const CNodePtr target_node, int64_t index,
                                    const ShapeVector &to_shape) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(target_node);
  auto input_node = target_node->input(index);
  auto from_shape = common::AnfAlgo::GetOutputInferShape(input_node, kIndex0);
  if (from_shape == to_shape) {
    MS_LOG(DEBUG) << "The from_shape is equal to to_shape, skip it.";
    return input_node;
  }
  auto reshape_cnode = CreateReshapeCNode(func_graph, input_node, to_shape);

  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->SetEdge(target_node, index, reshape_cnode);
  return reshape_cnode;
}

void PostProcessForOutput(const FuncGraphPtr &func_graph, const CNodePtr &fusion_cnode, int64_t index,
                          const CNodePtr origin_cnode, const AnfNodeIndexList &user_list) {
  MS_EXCEPTION_IF_NULL(fusion_cnode);
  if (user_list.empty()) {
    return;
  }
  auto output_cnode = CreateTupleGetItemCNode(func_graph, fusion_cnode, index);
  auto cur_shape = common::AnfAlgo::GetOutputInferShape(output_cnode, kIndex0);
  auto ori_shape = common::AnfAlgo::GetOutputInferShape(origin_cnode, kIndex0);

  if (cur_shape != ori_shape) {
    output_cnode = CreateReshapeCNode(func_graph, output_cnode, ori_shape);
  }
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  for (auto user : user_list) {
    manager->SetEdge(user.first, user.second, output_cnode);
  }
}
}  // namespace

// Create node and set abstract by call op's infer
CNodePtr AllToAllAllGatherBatchMatMulFusion::PreProcessAndCreateAllToAllAllGatherBatchMatMulCNode(
  const FuncGraphPtr func_graph, bool output_y2_flag, bool output_y3_flag) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto prim = prim::kPrimAlltoAllAllGatherBatchMatmul->Clone();
  auto alltoall_prim = GetCNodePrimitive(alltoall_cnode_);
  auto allgather_prim = GetCNodePrimitive(allgather_cnode_);
  MS_EXCEPTION_IF_NULL(prim);
  prim->AddAttr(kAttrGroupEp, alltoall_prim->GetAttr(kAttrGroup));
  prim->AddAttr(kAttrGroupTp, allgather_prim->GetAttr(kAttrGroup));
  prim->AddAttr(kAttrEpWorldSize, MakeValue<int64_t>(ep_world_size_));
  prim->AddAttr(kAttrTpWorldSize, MakeValue<int64_t>(tp_world_size_));
  prim->AddAttr(kAttrXShardType, MakeValue<int64_t>(x_shard_type_));
  int64_t act_type = 0;
  if (with_act_calc_) {
    if (act_type_map.find(GetCNodePrimitive(act_cnode_)->name()) == act_type_map.end()) {
      MS_LOG(EXCEPTION) << "Not support activate op. The activation node is " << act_cnode_->fullname_with_scope();
    }
    act_type = act_type_map[GetCNodePrimitive(act_cnode_)->name()];
  }
  prim->AddAttr(kAttrActType, MakeValue<int64_t>(act_type));
  auto transpose_weight = GetValue<int64_t>(batch_matmul_cnode_->input(kIndex4)->cast<ValueNodePtr>()->value()) == 1;
  prim->AddAttr(kAttrTransposeWeight, MakeValue<bool>(transpose_weight));
  prim->AddAttr(kAttrOutputY2Flag, MakeValue<bool>(output_y2_flag));
  prim->AddAttr(kAttrOutputY3Flag, MakeValue<bool>(output_y3_flag));

  auto x = alltoall_cnode_->input(kIndex1);
  auto weight = batch_matmul_cnode_->input(kIndex2);
  AnfNodePtrList inputs = {NewValueNode(prim), x, weight};
  if (with_bias_add_) {
    inputs.push_back(bias_add_cnode_->input(kIndex2));
  }
  auto alltoall_allgather_batch_matmul_cnode = func_graph->NewCNode(inputs);

  // Insert reshape for x and weight
  ShapeVector expect_x_shape = {expert_size_, capacity_size_, hidden_size_};
  auto x_reshape = InsertReshapeCNodeBefore(func_graph, alltoall_allgather_batch_matmul_cnode, kIndex1, expect_x_shape);
  ShapeVector expect_weight_shape;
  auto origin_weight_shape = common::AnfAlgo::GetOutputInferShape(alltoall_allgather_batch_matmul_cnode, kIndex2);
  auto origin_weight_size =
    std::accumulate(origin_weight_shape.begin(), origin_weight_shape.end(), 1, std::multiplies<int64_t>());
  if (x_shard_type_ == 0) {
    auto m = origin_weight_size / (expert_size_ / ep_world_size_ * tp_world_size_ * hidden_size_);
    expect_weight_shape = {expert_size_ / ep_world_size_, tp_world_size_ * hidden_size_, m};
  } else {
//    auto m = origin_weight_size / (expert_size_ / ep_world_size_ * hidden_size_);
    expect_weight_shape = {expert_size_ / ep_world_size_, hidden_size_, -1};
  }
  if (transpose_weight) {
    std::swap(expect_weight_shape[kIndex1], expect_weight_shape[kIndex2]);
  }
  auto weight_reshape =
    InsertReshapeCNodeBefore(func_graph, alltoall_allgather_batch_matmul_cnode, kIndex2, expect_weight_shape);

  // Set abstract
  auto abs =
    GenerateAbsByOpInfer(GetCNodePrimitive(alltoall_allgather_batch_matmul_cnode), {inputs.begin() + 1, inputs.end()});
  MS_EXCEPTION_IF_NULL(abs);
  MS_LOG(DEBUG) << "Abstract for AllToAllAllGatherBatchMatMul op is " << abs->ToString();
  alltoall_allgather_batch_matmul_cnode->set_abstract(abs);
  return alltoall_allgather_batch_matmul_cnode;
}

void AllToAllAllGatherBatchMatMulFusion::ClearAttr() {
  alltoall_cnode_ = nullptr;
  allgather_cnode_ = nullptr;
  batch_matmul_cnode_ = nullptr;
  bias_add_cnode_ = nullptr;
  act_cnode_ = nullptr;
  with_bias_add_ = false;
  with_act_calc_ = false;
  split_dim_ = -1;
  concat_dim_ = -1;
  expert_size_ = -1;
  capacity_size_ = -1;
  hidden_size_ = -1;
  ep_world_size_ = -1;
  tp_world_size_ = -1;
  x_shard_type_ = -1;
}

bool AllToAllAllGatherBatchMatMulFusion::InferInputDimAndSplitConcatDimByAllToAllCNode() {
  MS_EXCEPTION_IF_NULL(alltoall_cnode_);
  split_dim_ = GetValue<int64_t>(GetAttrFromCNodePrimitive(alltoall_cnode_, kAttrSplitDim));
  concat_dim_ = GetValue<int64_t>(GetAttrFromCNodePrimitive(alltoall_cnode_, kAttrConcatDim));
  if (split_dim_ + 1 != concat_dim_) {
    MS_LOG(DEBUG) << "For " << name() << ", The split_dim + 1 must be equal to concat_dim, but got " << split_dim_
                  << " and " << concat_dim_ << ". Skip it.";
    return false;
  }
  ep_world_size_ = GetValue<int64_t>(GetAttrFromCNodePrimitive(alltoall_cnode_, kAttrSplitCount));
  auto input_shape = common::AnfAlgo::GetOutputInferShape(alltoall_cnode_->input(kIndex1), kIndex0);
  // expert_size_ = input_shape[0] * input_shape[1] * ... * input_shape[1]
  expert_size_ =
    std::accumulate(input_shape.begin(), input_shape.begin() + split_dim_ + 1, 1, std::multiplies<int64_t>());
  capacity_size_ =
    std::accumulate(input_shape.begin() + concat_dim_, input_shape.end() - 1, 1, std::multiplies<int64_t>());
  hidden_size_ = input_shape.back();
  return true;
}

bool AllToAllAllGatherBatchMatMulFusion::InferXShardTypeAndAllGatherLastCNodeByAllGatherCNode() {
  GetAllGatherGatherDimAndLastNode(allgather_cnode_, &allgather_gather_dim_, &allgather_last_cnode_);
  tp_world_size_ = GetValue<int64_t>(GetAttrFromCNodePrimitive(allgather_cnode_, kAttrRankSize));
  auto allgather_input_shape = common::AnfAlgo::GetOutputInferShape(allgather_cnode_->input(kIndex1), kIndex0);
  if (std::accumulate(allgather_input_shape.begin(), allgather_input_shape.begin() + allgather_gather_dim_, 1,
                      std::multiplies<int64_t>()) *
        ep_world_size_ ==
      expert_size_) {
    x_shard_type_ = 0;
    return true;
  } else if (allgather_gather_dim_ == SizeToLong(allgather_input_shape.size()) - 1) {
    x_shard_type_ = 1;
    return true;
  }
  return false;
}

// AllToAll -> StridedSlice_useless -> AllGather -> Split -> multi TupleGetItem -> MakeTuple -> Concat
// -> StridedSlice_useless -> Reshape -> BatchMatMul
AnfNodePtr AllToAllAllGatherBatchMatMulFusion::Run(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  // 1. Match fusion pattern and get attribute
  // 1.1 AllToAll
  if (!IsValidAllToAll(node)) {
    return nullptr;
  }
  MS_LOG(DEBUG) << "Try to fusion for node: " << node->fullname_with_scope();
  ClearAttr();
  alltoall_cnode_ = node->cast<CNodePtr>();
  if (!InferInputDimAndSplitConcatDimByAllToAllCNode()) {
    MS_LOG(DEBUG) << "InferInputDimAndSplitConcatDimByAllToAllCNode failed, skip fusion.";
    return nullptr;
  }

  // 1.2 AllGather
  AnfNodeIndex alltoall_allgather_user;
  AnfNodeIndexList alltoall_other_user_list;
  if (!GetExpectedUserAndOtherUserList(alltoall_cnode_, {prim::kPrimAllGather},
                                       {prim::kPrimStridedSlice, prim::kPrimReshape}, false, &alltoall_allgather_user,
                                       &alltoall_other_user_list)) {
    MS_LOG(DEBUG) << "Cannot find expect AllGather user";
    return nullptr;
  }
  allgather_cnode_ = alltoall_allgather_user.first->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(allgather_cnode_);
  if (!InferXShardTypeAndAllGatherLastCNodeByAllGatherCNode()) {
    MS_LOG(DEBUG) << "InferShardTypeAndAllGatherLastCNodeByAllGatherCNode failed, skip fusion.";
    return nullptr;
  }
  MS_EXCEPTION_IF_NULL(allgather_last_cnode_);

  // 1.3 BatchMatMul and bias add
  AnfNodeIndex allgather_last_node_batch_matmul_user;
  AnfNodeIndexList allgather_last_node_other_user;
  if (!GetExpectedUserAndOtherUserList(allgather_last_cnode_, {prim::kPrimBatchMatMul}, {}, true,
                                       &allgather_last_node_batch_matmul_user, &allgather_last_node_other_user)) {
    MS_LOG(DEBUG) << "Cannot find expect BatchMatMul user";
    return nullptr;
  }
  batch_matmul_cnode_ = allgather_last_node_batch_matmul_user.first->cast<CNodePtr>();
  AnfNodeIndex batch_matmul_bias_add_user;
  AnfNodeIndexList batch_matmul_other_list;
  with_bias_add_ = GetExpectedUserAndOtherUserList(batch_matmul_cnode_, {prim::kPrimAdd}, {prim::kPrimReshape}, false,
                                                   &batch_matmul_bias_add_user, &batch_matmul_other_list);
  bias_add_cnode_ = batch_matmul_cnode_;
  if (with_bias_add_) {
    bias_add_cnode_ = batch_matmul_bias_add_user.first->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(bias_add_cnode_);
  }
  auto last_cnode = bias_add_cnode_;

  // 1.4 Activation
  AnfNodeIndex bias_add_act_user;
  AnfNodeIndexList bias_add_other_user;
  with_act_calc_ = GetExpectedUserAndOtherUserList(bias_add_cnode_, valid_act_prim_list, {prim::kPrimReshape}, true,
                                                   &bias_add_act_user, &bias_add_other_user);
  if (with_act_calc_) {
    act_cnode_ = bias_add_act_user.first->cast<CNodePtr>();
    last_cnode = act_cnode_;
    MS_EXCEPTION_IF_NULL(act_cnode_);
  }

  // 2. Create Fusion Node
  auto output_y2_flag = !allgather_last_node_other_user.empty();
  auto output_y3_flag = with_act_calc_ && !bias_add_other_user.empty();
  auto alltoall_allgather_batch_matmul_cnode =
    PreProcessAndCreateAllToAllAllGatherBatchMatMulCNode(func_graph, output_y2_flag, output_y3_flag);

  // 3. Replace graph
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  // 3.1 y1.out
  auto last_cnode_user_set = manager->node_users()[last_cnode];
  AnfNodeIndexList last_cnode_user(last_cnode_user_set.begin(), last_cnode_user_set.end());
  PostProcessForOutput(func_graph, alltoall_allgather_batch_matmul_cnode, kIndex0, last_cnode, last_cnode_user);

  // 3.2 y2.out
  if (output_y2_flag) {
    PostProcessForOutput(func_graph, alltoall_allgather_batch_matmul_cnode, kIndex1, allgather_last_cnode_,
                         allgather_last_node_other_user);
  }

  // 3.3 y3.out
  if (output_y3_flag) {
    PostProcessForOutput(func_graph, alltoall_allgather_batch_matmul_cnode, kIndex2, bias_add_cnode_,
                         bias_add_other_user);
  }
  MS_LOG(DEBUG) << "Process succeed. The new fusion node is "
                << alltoall_allgather_batch_matmul_cnode->fullname_with_scope();
  return alltoall_allgather_batch_matmul_cnode;
}

bool AllToAllAllGatherBatchMatMulFusion::Run(const FuncGraphPtr &func_graph) {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto mc2_fusion_level = ms_context->get_param<int>(MS_CTX_COMPUTE_COMMUNICATE_FUSION_LEVEL);
  if (mc2_fusion_level == kMC2NotFusion) {
    MS_LOG(DEBUG) << "MC2 fusion level is 0, not enable AllToAllAllGatherBatchMatMulFusion.";
    return false;
  }
  return NodePass::Run(func_graph);
}
}  // namespace mindspore::opt