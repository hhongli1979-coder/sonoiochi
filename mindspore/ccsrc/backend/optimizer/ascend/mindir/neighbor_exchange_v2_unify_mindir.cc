/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/optimizer/ascend/mindir/neighbor_exchange_v2_unify_mindir.h"
#include <vector>
#include <string>
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/hccl_adapter/hccl_adapter.h"
#include "backend/optimizer/common/helper.h"

namespace mindspore {
namespace opt {

namespace {
constexpr size_t kCNodePrimitiveIdx = 0;
constexpr size_t kNeighborExchangeV2InputIdx = 1;

CNodePtr CreateTopBottomSplitNode(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2, int64_t &num_split) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendRankIds);
  std::vector<int64_t> send_lens =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendLens);  // [top,bottom,left,right]

  if (neighbor_exchange_v2->size() <= kNeighborExchangeV2InputIdx) {  // input[0] is primitive
    MS_LOG(EXCEPTION) << "Invalid cnode " << neighbor_exchange_v2->DebugString() << " input size "
                      << neighbor_exchange_v2->size();
  }

  
}

vector<CNodePtr> CreateSplitNodes(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendRankIds);
  std::vector<int64_t> send_lens =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendLens);  // [top,bottom,left,right]

  if (neighbor_exchange_v2->size() <= kNeighborExchangeV2InputIdx) {  // input[0] is primitive
    MS_LOG(EXCEPTION) << "Invalid cnode " << neighbor_exchange_v2->DebugString() << " input size "
                      << neighbor_exchange_v2->size();
  }
  vector<CNodePtr> split_nodes = {};

  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
  std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
                                         neighbor_exchange_v2_input};

  bool is_top = ((send_rank_ids[0] != -1) || (send_rank_ids[1] != -1) || (send_rank_ids[7] != -1));
  bool is_bottom = ((send_rank_ids[3] != -1) || (send_rank_ids[4] != -1) || (send_rank_ids[5] != -1));
  bool is_left = ((send_rank_ids[5] != -1) || (send_rank_ids[6] != -1) || (send_rank_ids[7] != -1));
  bool is_right = ((send_rank_ids[1] != -1) || (send_rank_ids[2] != -1) || (send_rank_ids[3] != -1));

  auto dtype = AnfAlgo::GetOutputInferDataType(neighbor_exchange_v2_input, 0);
  auto shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);
  if (SizeToLong(shape.size()) != 4) {  // only support NCHW now
    MS_LOG(EXCEPTION) << "Invalid shape size " << shape.size() << ", only support NCHW input now!";
  }
  // splitv for top & bottom
  auto split_v_top_bottom = graph->NewCNode(split_input);
  MS_EXCEPTION_IF_NULL(split_v_top_bottom);

  int64_t num_split_h = 1;
  int64_t split_dim_h = 2;  // H in NCHW
  int64_t split_middle_size_h = shape[split_dim_h];
  std::vector<int64_t> size_splits_h = {};
  auto shape_tmp_h(shape);
  std::vector<std::vector<size_t>> shapes_h = {};
  if (is_top) {
    ++num_split_h;
    size_splits_h.push_back(send_lens[0]);
    split_middle_size_h -= send_lens[0];
    shape_tmp_h[split_dim_h] = send_lens[0];
    shapes_h.push_back(shape_tmp_h);
  }
  if (is_bottom) {
    ++num_split_h;
    split_middle_size_h -= send_lens[1];
    size_splits_h.push_back(split_middle_size_h);
    shape_tmp_h[split_dim_h] = split_middle_size_h;
    shapes_h.push_back(shape_tmp_h);
    size_splits_h.push_back(send_lens[1]);
    shape_tmp_h[split_dim_h] = send_lens[1];
    shapes_h.push_back(shape_tmp_h);
  } else {
    size_splits_h.push_back(split_middle_size_h);
    shape_tmp_h[split_dim_h] = split_middle_size_h;
    shapes_h.push_back(shape_tmp_h);
  }

  std::vector<TypeId> dtypes_h(num_split_h, dtype);
  AnfAlgo::SetOutputInferTypeAndShape(dtypes_h, shapes_h, split_v_top_bottom.get());
  AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(split_dim_h), split_v_top_bottom);
  AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_h), split_v_top_bottom);
  AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_h), split_v_top_bottom);
  AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_top_bottom);
  split_nodes.emplace_back(split_v_top_bottom);

  // splitv for left & right
  auto split_v_left_right = graph->NewCNode(split_input);
  MS_EXCEPTION_IF_NULL(split_v_left_right);

  int64_t num_split_w = 1;
  int64_t split_dim_w = 3;  // w in NCHW
  int64_t split_middle_size_w = shape[split_dim_w];
  std::vector<int64_t> size_splits_w = {};
  auto shape_tmp_w(shape);
  std::vector<std::vector<size_t>> shapes_w = {};
  if (is_left) {
    ++num_split_w;
    size_splits_w.push_back(send_lens[2]);
    split_middle_size_w -= send_lens[2];
    shape_tmp_w[split_dim_w] = send_lens[2];
    shapes_w.push_back(shape_tmp_w);
  }
  if (is_right) {
    ++num_split_w;
    split_middle_size_w -= send_lens[3];
    size_splits_w.push_back(split_middle_size_w);
    shape_tmp_w[split_dim_w] = split_middle_size_w;
    shapes_w.push_back(shape_tmp_w);
    size_splits_w.push_back(send_lens[3]);
    shape_tmp_w[split_dim_w] = send_lens[3];
    shapes_w.push_back(shape_tmp_w);
  } else {
    size_splits_w.push_back(split_middle_size_w);
    shape_tmp_w[split_dim_w] = split_middle_size_w;
    shapes_w.push_back(shape_tmp_w);
  }

  std::vector<TypeId> dtypes_w(num_split_w, dtype);
  AnfAlgo::SetOutputInferTypeAndShape(dtypes_w, shapes_w, split_v_left_right.get());
  AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(split_dim_w), split_v_left_right);
  AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_w), split_v_left_right);
  AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_w), split_v_left_right);
  AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_left_right);
  split_nodes.emplace_back(split_v_left_right);

  // splitv for corner
  std::vector<AnfNodePtr> split_outputs_top_bottom;
  CreateMultipleOutputsOfAnfNode(graph, split_v_top_bottom, static_cast<size_t>(num_split_h),
                                 &split_outputs_top_bottom);
  if (split_outputs_top_bottom.empty()) {
    MS_LOG(EXCEPTION) << "The node " << split_v_top_bottom->DebugString()
                      << " should have at least one output, but got 0.";
  }

  // for top corner
  if (is_top) {
    std::vector<AnfNodePtr> split_v_corner_top_input = {
      NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name()))};
    split_v_corner_top_input.insert(split_v_corner_top_input.end(), split_outputs_top_bottom.begin(),
                                    split_outputs_top_bottom.begin() + 1);

    auto split_v_corner_top = graph->NewCNode(split_v_corner_top_input);
    MS_EXCEPTION_IF_NULL(split_v_corner_top);

    auto shape_top_corner(shapes_w);
    for (size_t i = 0; i < shape_top_corner.size(); ++i) {
      shape_top_corner[i][split_dim_h] = shapes_h[i][split_dim_h];
    }
    AnfAlgo::SetOutputInferTypeAndShape(dtypes_w, shape_top_corner, split_v_corner_top.get());
    AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(split_dim_w), split_v_corner_top);
    AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_w), split_v_corner_top);
    AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_w), split_v_corner_top);
    AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_corner_top);
    split_nodes.emplace_back(split_v_corner_top);
  }

  // for bottom corner
  if (is_bottom) {
    std::vector<AnfNodePtr> split_v_corner_bottom_input = {
      NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name()))};
    split_v_corner_bottom_input.insert(split_v_corner_bottom_input.end(), split_outputs_top_bottom.end() - 1,
                                       split_outputs_top_bottom.end());

    auto split_v_corner_bottom = graph->NewCNode(split_v_corner_bottom_input);
    MS_EXCEPTION_IF_NULL(split_v_corner_bottom);

    auto shape_bottom_corner(shapes_w);
    for (size_t i = 0; i < shape_top_corner.size(); ++i) {
      shape_top_corner[i][split_dim_h] = shapes_h[i][split_dim_h];
    }
    AnfAlgo::SetOutputInferTypeAndShape(dtypes_w, shape_bottom_corner, split_v_corner_bottom.get());
    AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(split_dim_w), split_v_corner_bottom);
    AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_w), split_v_corner_bottom);
    AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_w), split_v_corner_bottom);
    AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_corner_bottom);
    split_nodes.emplace_back(split_v_corner_bottom);
  }

  return split_nodes;
}

CNodePtr CreateAllToAllvNode(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2, const std::vector<CNodePtr> &split_nodes) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  MS_EXCEPTION_IF_NULL(split_nodes);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendRankIds);
  std::vector<int64_t> recv_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrRecvRankIds);
  std::string group = AnfAlgo::GetNodeAttr<std::string>(neighbor_exchange_v2, kAttrGroup);

  CNodePtr top_bottom_split = split_nodes[0];
  CNodePtr left_right_split = split_nodes[1];
  CNodePtr top_corner_split = split_nodes[2];
  CnodePtr bottom_corner_split = split_nodes[3];

  // to do: same null check
  



  std::vector<AnfNodePtr> split_outputs;
  CreateMultipleOutputsOfAnfNode(graph, split, static_cast<size_t>(split_count), &split_outputs);
  if (split_outputs.empty()) {
    MS_LOG(EXCEPTION) << "The node " << split->DebugString() << " should have at least one output, but got 0.";
  }
  std::vector<AnfNodePtr> all_to_all_v_input = {NewValueNode(std::make_shared<Primitive>(kAllToAllVOpName))};
  all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs.begin(), split_outputs.end());
  auto all_to_all_v = graph->NewCNode(all_to_all_v_input);
  MS_EXCEPTION_IF_NULL(all_to_all_v);
  auto single_shape = AnfAlgo::GetOutputInferShape(split_outputs[0], 0);
  auto single_type = AnfAlgo::GetOutputInferDataType(split_outputs[0], 0);
  std::vector<TypeId> dtypes(split_count, single_type);
  std::vector<std::vector<size_t>> shapes(split_count, single_shape);
  AnfAlgo::SetOutputInferTypeAndShape(dtypes, shapes, all_to_all_v.get());
  uint32_t rank_size = GetRankSize(group);
  std::vector<int64_t> rank_ids(rank_size, 0);
  for (uint32_t i = 0; i < rank_size; ++i) {
    rank_ids[i] = static_cast<int64_t>(i);
  }

  AnfAlgo::SetNodeAttr(kAttrSendRankIds, MakeValue<std::vector<int64_t>>(rank_ids), all_to_all_v);
  AnfAlgo::SetNodeAttr(kAttrRecvRankIds, MakeValue<std::vector<int64_t>>(rank_ids), all_to_all_v);
  AnfAlgo::SetNodeAttr(kAttrGroup, MakeValue<std::string>(group), all_to_all_v);
  MS_LOG(INFO) << "Create AllToAllv success, split count " << split_count << ", rank size " << rank_size;
  return all_to_all_v;
}

}  // namespace

const BaseRef NeighborExchangeV2UnifyMindIR::DefinePattern() const {
  return VectorRef({prim::kPrimNeighborExchangeV2, std::make_shared<SeqVar>()});
}

const AnfNodePtr NeighborExchangeV2UnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                        const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto neighbor_exchange_v2 = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  auto split_nodes = CreateSplitNodes(graph, neighbor_exchange_v2);
  auto all_to_all_v = CreateAllToAllvNode(graph, neighbor_exchange_v2, split_nodes);
  auto concat = CreateConcatNode(graph, neighbor_exchange_v2, neighbor_exchange_v2);
  return concat;
}
}  // namespace opt
}  // namespace mindspore