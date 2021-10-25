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
constexpr int64_t kHDim = 2;  // dim of H in NCHW
constexpr int64_t kWDim = 3;  // dim of W in NCHW

std::vector<CNodePtr> CreateSplitNodes(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2,
                                       std::vector<int64_t> &split_num) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendRankIds);
  std::vector<int64_t> send_lens =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendLens);  // [top,bottom,left,right]

  if (neighbor_exchange_v2->size() <=
      kNeighborExchangeV2InputIdx) {  // input[0] is primitive, and has 1 input, so it should be 2
    MS_LOG(EXCEPTION) << "Invalid cnode " << neighbor_exchange_v2->DebugString() << " input size "
                      << neighbor_exchange_v2->size();
  }
  std::vector<CNodePtr> split_nodes = {};

  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
  // std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
  //                                       neighbor_exchange_v2_input};

  bool is_top = ((send_rank_ids[0] != -1) || (send_rank_ids[1] != -1) || (send_rank_ids[7] != -1));
  bool is_bottom = ((send_rank_ids[3] != -1) || (send_rank_ids[4] != -1) || (send_rank_ids[5] != -1));
  // bool is_left = ((send_rank_ids[5] != -1) || (send_rank_ids[6] != -1) || (send_rank_ids[7] != -1));
  // bool is_right = ((send_rank_ids[1] != -1) || (send_rank_ids[2] != -1) || (send_rank_ids[3] != -1));
  bool is_left = (send_rank_ids[6] != -1);
  bool is_right = (send_rank_ids[2] != -1);

  auto dtype = AnfAlgo::GetOutputInferDataType(neighbor_exchange_v2_input, 0);  // input type, TypeId
  auto shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);     // input shape, std::vector<size_t>
  if (SizeToLong(shape.size()) != 4) {                                          // only support NCHW now
    MS_LOG(EXCEPTION) << "Invalid shape size " << shape.size() << ", only support NCHW input now!";
  }

  // splitv for top & bottom
  std::vector<std::vector<size_t>> shapes_h = {};
  if (is_top || is_bottom) {
    std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
                                           neighbor_exchange_v2_input};
    auto split_v_top_bottom = graph->NewCNode(split_input);
    MS_EXCEPTION_IF_NULL(split_v_top_bottom);

    int64_t num_split_h = 0;
    int64_t split_middle_size_h = shape[kHDim];
    std::vector<int64_t> size_splits_h = {};
    auto shape_tmp_h(shape);

    if (is_top) {
      ++num_split_h;
      size_splits_h.push_back(send_lens[0]);
      split_middle_size_h -= send_lens[0];
      shape_tmp_h[kHDim] = send_lens[0];
      shapes_h.push_back(shape_tmp_h);
    }
    if (is_bottom) {
      // middle
      ++num_split_h;
      split_middle_size_h -= send_lens[1];
      size_splits_h.push_back(split_middle_size_h);
      shape_tmp_h[kHDim] = split_middle_size_h;
      shapes_h.push_back(shape_tmp_h);
      // bottom
      ++num_split_h;
      size_splits_h.push_back(send_lens[1]);
      shape_tmp_h[kHDim] = send_lens[1];
      shapes_h.push_back(shape_tmp_h);
    } else {
      // middle
      ++num_split_h;
      size_splits_h.push_back(split_middle_size_h);
      shape_tmp_h[kHDim] = split_middle_size_h;
      shapes_h.push_back(shape_tmp_h);
    }

    std::vector<TypeId> dtypes_h(num_split_h, dtype);
    AnfAlgo::SetOutputInferTypeAndShape(dtypes_h, shapes_h, split_v_top_bottom.get());
    AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(kHDim), split_v_top_bottom);
    AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_h), split_v_top_bottom);
    AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_h), split_v_top_bottom);
    AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_top_bottom);
    split_nodes.emplace_back(split_v_top_bottom);
    split_num.push_back(num_split_h);
  } else {
    split_nodes.push_back(nullptr);
    split_num.push_back(0);
  }

  // splitv for left & right
  int64_t num_split_w = 0;
  std::vector<int64_t> size_splits_w = {};
  std::vector<std::vector<size_t>> shapes_w = {};
  if (is_left || is_right) {
    std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
                                           neighbor_exchange_v2_input};
    auto split_v_left_right = graph->NewCNode(split_input);
    MS_EXCEPTION_IF_NULL(split_v_left_right);

    int64_t split_middle_size_w = shape[kWDim];
    auto shape_tmp_w(shape);
    if (is_left) {
      ++num_split_w;
      size_splits_w.push_back(send_lens[2]);
      split_middle_size_w -= send_lens[2];
      shape_tmp_w[kWDim] = send_lens[2];
      shapes_w.push_back(shape_tmp_w);
    }
    if (is_right) {
      // middle
      ++num_split_w;
      split_middle_size_w -= send_lens[3];
      size_splits_w.push_back(split_middle_size_w);
      shape_tmp_w[kWDim] = split_middle_size_w;
      shapes_w.push_back(shape_tmp_w);
      // right
      ++num_split_w;
      size_splits_w.push_back(send_lens[3]);
      shape_tmp_w[kWDim] = send_lens[3];
      shapes_w.push_back(shape_tmp_w);
    } else {
      // middle
      ++num_split_w;
      size_splits_w.push_back(split_middle_size_w);
      shape_tmp_w[kWDim] = split_middle_size_w;
      shapes_w.push_back(shape_tmp_w);
    }

    std::vector<TypeId> dtypes_w(num_split_w, dtype);
    AnfAlgo::SetOutputInferTypeAndShape(dtypes_w, shapes_w, split_v_left_right.get());
    AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(kWDim), split_v_left_right);
    AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_w), split_v_left_right);
    AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_w), split_v_left_right);
    AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_left_right);
    split_nodes.emplace_back(split_v_left_right);
    split_num.push_back(num_split_w);
  } else {
    split_nodes.push_back(nullptr);
    split_num.push_back(0);
  }

  // splitv for corner
  // should be directionly judge 1,3,5,7
  if ((send_rank_ids[1] != -1) || (send_rank_ids[7] != -1) || (send_rank_ids[3] != -1) || (send_rank_ids[5] != -1)) {
    // top_bottom split outputs
    std::vector<AnfNodePtr> split_outputs_top_bottom;
    CreateMultipleOutputsOfAnfNode(graph, split_nodes[0], static_cast<size_t>(split_num[0]), &split_outputs_top_bottom);
    if (split_outputs_top_bottom.empty()) {
      MS_LOG(EXCEPTION) << "The node " << split_nodes[0]->DebugString()
                        << " should have at least one output, but got 0.";
    }

    // for top corner
    if ((send_rank_ids[1] != -1) || (send_rank_ids[7] != -1)) {
      int64_t num_split_top_corner = 0;
      int64_t middle_num = shape[kWDim];
      std::vector<std::vector<size_t>> shape_top_corner = {};
      std::vector<int64_t> size_splits_top_corner = {};
      auto shape_tmp(shape);
      shape_tmp[kHDim] = send_lens[0];
      if ((send_rank_ids[7] != -1)) {
        ++num_split_top_corner;
        shape_tmp[kWDim] = send_lens[2];
        shape_top_corner.push_back(shape_tmp);
        middle_num -= send_lens[2];
        size_splits_top_corner.push_back(send_lens[2]);
      }
      if (send_rank_ids[1] != -1) {
        // middle
        ++num_split_top_corner;
        middle_num -= send_lens[3];
        shape_tmp[kWDim] = middle_num;
        shape_top_corner.push_back(shape_tmp);
        size_splits_top_corner.push_back(middle_num);
        // right
        ++num_split_top_corner;
        shape_tmp[kWDim] = send_lens[3];
        shape_top_corner.push_back(shape_tmp);
        size_splits_top_corner.push_back(send_lens[3]);
      } else {
        ++num_split_top_corner;
        shape_tmp[kWDim] = middle_num;
        shape_top_corner.push_back(shape_tmp);
        size_splits_top_corner.push_back(middle_num);
      }

      std::vector<AnfNodePtr> split_v_corner_top_input = {
        NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name()))};
      split_v_corner_top_input.insert(split_v_corner_top_input.end(), split_outputs_top_bottom.begin(),
                                      split_outputs_top_bottom.begin() + 1);

      auto split_v_corner_top = graph->NewCNode(split_v_corner_top_input);
      MS_EXCEPTION_IF_NULL(split_v_corner_top);

      std::vector<TypeId> dtypes_w(num_split_top_corner, dtype);
      AnfAlgo::SetOutputInferTypeAndShape(dtypes_w, shape_top_corner, split_v_corner_top.get());
      AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(kWDim), split_v_corner_top);
      AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_top_corner), split_v_corner_top);
      AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_top_corner), split_v_corner_top);
      AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_corner_top);
      split_nodes.emplace_back(split_v_corner_top);
      split_num.push_back(num_split_top_corner);
    } else {
      split_nodes.emplace_back(nullptr);
      split_num.push_back(0);
    }

    // for bottom corner
    if ((send_rank_ids[3] != -1) || (send_rank_ids[5] != -1)) {
      int64_t num_split_bottom_corner = 0;
      int64_t middle_num = shape[kWDim];
      std::vector<std::vector<size_t>> shape_bottom_corner = {};
      std::vector<int64_t> size_splits_bottom_corner = {};
      auto shape_tmp(shape);
      shape_tmp[kHDim] = send_lens[1];
      if ((send_rank_ids[5] != -1)) {
        ++num_split_bottom_corner;
        shape_tmp[kWDim] = send_lens[2];
        shape_bottom_corner.push_back(shape_tmp);
        middle_num -= send_lens[2];
        size_splits_bottom_corner.push_back(send_lens[2]);
      }
      if (send_rank_ids[3] != -1) {
        // middle
        ++num_split_bottom_corner;
        middle_num -= send_lens[3];
        shape_tmp[kWDim] = middle_num;
        shape_bottom_corner.push_back(shape_tmp);
        size_splits_bottom_corner.push_back(middle_num);
        // right
        ++num_split_bottom_corner;
        shape_tmp[kWDim] = send_lens[3];
        shape_bottom_corner.push_back(shape_tmp);
        size_splits_bottom_corner.push_back(send_lens[3]);
      } else {
        ++num_split_bottom_corner;
        shape_tmp[kWDim] = middle_num;
        shape_bottom_corner.push_back(shape_tmp);
        size_splits_bottom_corner.push_back(send_lens[3]);
      }

      std::vector<AnfNodePtr> split_v_corner_bottom_input = {
        NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name()))};
      split_v_corner_bottom_input.insert(split_v_corner_bottom_input.end(), split_outputs_top_bottom.end() - 1,
                                         split_outputs_top_bottom.end());

      auto split_v_corner_bottom = graph->NewCNode(split_v_corner_bottom_input);
      MS_EXCEPTION_IF_NULL(split_v_corner_bottom);

      std::vector<TypeId> dtypes_w(num_split_bottom_corner, dtype);
      AnfAlgo::SetOutputInferTypeAndShape(dtypes_w, shape_bottom_corner, split_v_corner_bottom.get());
      AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(kWDim), split_v_corner_bottom);
      AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(num_split_bottom_corner), split_v_corner_bottom);
      AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits_bottom_corner), split_v_corner_bottom);
      AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v_corner_bottom);
      split_nodes.emplace_back(split_v_corner_bottom);
      split_num.push_back(num_split_bottom_corner);
    } else {
      split_nodes.emplace_back(nullptr);
      split_num.push_back(0);
    }
  } else {
    split_nodes.emplace_back(nullptr);
    split_num.push_back(0);
    split_nodes.emplace_back(nullptr);
    split_num.push_back(0);
  }

  return split_nodes;  // {top_bottom, left_right, top_corner, bottom_corner}, if no split, its nullptr
}

CNodePtr CreateAllToAllvNode(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2,
                             const std::vector<CNodePtr> &split_nodes, const std::vector<int64_t> &split_num) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendRankIds);
  std::vector<int64_t> recv_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrRecvRankIds);
  std::vector<int64_t> recv_lens = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrRecvLens);
  std::string group = AnfAlgo::GetNodeAttr<std::string>(neighbor_exchange_v2, kAttrGroup);

  CNodePtr top_bottom_split = split_nodes[0];
  CNodePtr left_right_split = split_nodes[1];
  CNodePtr top_corner_split = split_nodes[2];
  CNodePtr bottom_corner_split = split_nodes[3];

  // to do: same null check

  std::vector<AnfNodePtr> all_to_all_v_input = {NewValueNode(std::make_shared<Primitive>(kAllToAllVOpName))};

  std::vector<AnfNodePtr> top_bottom_split_outputs;
  std::vector<AnfNodePtr> left_right_split_outputs;
  std::vector<AnfNodePtr> top_corner_split_outputs;
  std::vector<AnfNodePtr> bottom_corner_split_outputs;

  if (top_bottom_split != nullptr) {
    CreateMultipleOutputsOfAnfNode(graph, top_bottom_split, static_cast<size_t>(split_num[0]),
                                   &top_bottom_split_outputs);
    if (top_bottom_split_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << top_bottom_split->DebugString()
                        << " should have at least one output, but got 0.";
    }
  }
  if (left_right_split != nullptr) {
    CreateMultipleOutputsOfAnfNode(graph, left_right_split, static_cast<size_t>(split_num[1]),
                                   &left_right_split_outputs);
    if (left_right_split_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << left_right_split->DebugString()
                        << " should have at least one output, but got 0.";
    }
  }
  if (top_corner_split != nullptr) {
    CreateMultipleOutputsOfAnfNode(graph, top_corner_split, static_cast<size_t>(split_num[2]),
                                   &top_corner_split_outputs);
    if (top_corner_split_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << top_corner_split->DebugString()
                        << " should have at least one output, but got 0.";
    }
  }
  if (bottom_corner_split != nullptr) {
    CreateMultipleOutputsOfAnfNode(graph, bottom_corner_split, static_cast<size_t>(split_num[3]),
                                   &bottom_corner_split_outputs);
    if (bottom_corner_split_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << bottom_corner_split->DebugString()
                        << " should have at least one output, but got 0.";
    }
  }
  // all_to_all_v input
  if (send_rank_ids[0] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), top_bottom_split_outputs.begin(),
                              top_bottom_split_outputs.begin() + 1);
  }
  if (send_rank_ids[1] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), top_corner_split_outputs.end() - 1,
                              top_corner_split_outputs.end());
  }
  if (send_rank_ids[2] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), left_right_split_outputs.end() - 1,
                              left_right_split_outputs.end());
  }
  if (send_rank_ids[3] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), bottom_corner_split_outputs.end() - 1,
                              bottom_corner_split_outputs.end());
  }
  if (send_rank_ids[4] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), top_bottom_split_outputs.end() - 1,
                              top_bottom_split_outputs.end());
  }
  if (send_rank_ids[5] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), bottom_corner_split_outputs.begin(),
                              bottom_corner_split_outputs.begin() + 1);
  }
  if (send_rank_ids[6] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), left_right_split_outputs.begin(),
                              left_right_split_outputs.begin() + 1);
  }
  if (send_rank_ids[7] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), top_corner_split_outputs.begin(),
                              top_corner_split_outputs.begin() + 1);
  }
  // output shapes and dtypes
  std::vector<TypeId> dtypes = {};
  std::vector<std::vector<size_t>> shapes = {};
  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
  auto base_dtype = AnfAlgo::GetOutputInferDataType(neighbor_exchange_v2_input, 0);  // input type, TypeId
  auto base_shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);     // input shape, std::vector<size_t>
  if (SizeToLong(base_shape.size()) != 4) {                                          // only support NCHW now
    MS_LOG(EXCEPTION) << "Invalid shape size " << base_shape.size() << ", only support NCHW input now!";
  }
  if (recv_rank_ids[0] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[0]), base_shape[3]};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }
  if (recv_rank_ids[1] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[0]),
                                        static_cast<size_t>(recv_lens[3])};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }
  if (recv_rank_ids[2] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], base_shape[2], static_cast<size_t>(recv_lens[3])};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }
  if (recv_rank_ids[3] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[1]),
                                        static_cast<size_t>(recv_lens[3])};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }
  if (recv_rank_ids[4] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[1]), base_shape[3]};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }
  if (recv_rank_ids[5] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[1]),
                                        static_cast<size_t>(recv_lens[2])};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }
  if (recv_rank_ids[6] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], base_shape[2], static_cast<size_t>(recv_lens[2])};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }
  if (recv_rank_ids[7] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[0]),
                                        static_cast<size_t>(recv_lens[2])};
    shapes.push_back(single_shape);
    dtypes.push_back(base_dtype);
  }

  auto all_to_all_v = graph->NewCNode(all_to_all_v_input);
  MS_EXCEPTION_IF_NULL(all_to_all_v);
  AnfAlgo::SetOutputInferTypeAndShape(dtypes, shapes, all_to_all_v.get());
  // erase -1 in send_rank_ids
  std::vector<int64_t> send_rank_ids_tmp = {};
  std::vector<int64_t> recv_rank_ids_tmp = {};
  for (auto send_id : send_rank_ids) {
    if(send_id != -1) {
      send_rank_ids_tmp.push_back(send_id);
    }
  }
  for (auto recv_id : recv_rank_ids) {
    if(recv_id != -1) {
      recv_rank_ids_tmp.push_back(recv_id);
    }
  }

  AnfAlgo::SetNodeAttr(kAttrSendRankIds, MakeValue<std::vector<int64_t>>(send_rank_ids_tmp), all_to_all_v);
  AnfAlgo::SetNodeAttr(kAttrRecvRankIds, MakeValue<std::vector<int64_t>>(recv_rank_ids_tmp), all_to_all_v);
  AnfAlgo::SetNodeAttr(kAttrRecvType, TypeIdToType(base_dtype), all_to_all_v);
  AnfAlgo::SetNodeAttr(kAttrGroup, MakeValue<std::string>(group), all_to_all_v);
  MS_LOG(INFO) << "Create AllToAllv success, send rank size " << send_rank_ids.size() << ", recv rank size "
               << recv_rank_ids.size();
  return all_to_all_v;
}

int64_t AllToAllRealIds(int64_t ids, const std::vector<int64_t> &recv_rank_ids) {
  int64_t real_ids = 0;
  for (auto i = 0; i < ids; ++i) {
    if (recv_rank_ids[i] != -1) {
      ++real_ids;
    }
  }
  return real_ids;
}

CNodePtr CreateConcatNode(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2,
                          const CNodePtr &all_to_all_v) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  MS_EXCEPTION_IF_NULL(all_to_all_v);
  // std::vector<int64_t> send_rank_ids =
  //  AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendRankIds);
  std::vector<int64_t> recv_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrRecvRankIds);
  std::vector<int64_t> recv_lens =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrRecvLens);  // [top,bottom,left,right]

  int64_t all_to_all_output_num = 0;
  std::vector<int64_t> real_recv_rank_ids;
  for (auto a : recv_rank_ids) {
    if (a != -1) {
      ++all_to_all_output_num;
      real_recv_rank_ids.push_back(a);
    }
  }
  if (all_to_all_output_num == 0) {
    return all_to_all_v;
  }

  std::vector<AnfNodePtr> all_to_all_v_outputs;
  CreateMultipleOutputsOfAnfNode(graph, all_to_all_v, static_cast<size_t>(all_to_all_output_num),
                                 &all_to_all_v_outputs);
  if (all_to_all_v_outputs.empty()) {
    MS_LOG(EXCEPTION) << "The node " << all_to_all_v->DebugString() << " should have at least one output, but got 0.";
  }

  if (recv_rank_ids[0] != -1 || recv_rank_ids[4] != -1) {
    // top or bottom
    // middle concat
    std::vector<AnfNodePtr> concat_input_middle = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
    int64_t input_num_middle = 0;
    auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
    auto single_shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);
    if (recv_rank_ids[0] != -1) {
      concat_input_middle.insert(concat_input_middle.end(), all_to_all_v_outputs.begin(),
                                 all_to_all_v_outputs.begin() + 1);
      ++input_num_middle;
      single_shape[2] += static_cast<size_t>(recv_lens[0]);  // H in NCHW
    }
    // auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kAllToAllInputIdx);
    concat_input_middle.push_back(neighbor_exchange_v2_input);
    ++input_num_middle;
    if (recv_rank_ids[4] != -1) {
      int64_t bottom_num = AllToAllRealIds(4, recv_rank_ids);
      concat_input_middle.insert(concat_input_middle.end(), all_to_all_v_outputs.begin() + bottom_num,
                                 all_to_all_v_outputs.begin() + bottom_num + 1);
      ++input_num_middle;
      single_shape[2] += static_cast<size_t>(recv_lens[1]);  // H in NCHW
    }

    auto concat_middle = graph->NewCNode(concat_input_middle);
    MS_EXCEPTION_IF_NULL(concat_middle);
    AnfAlgo::SetOutputInferTypeAndShape({AnfAlgo::GetOutputInferDataType(all_to_all_v_outputs[0], 0)}, {single_shape},
                                        concat_middle.get());
    AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue<int64_t>(2), concat_middle);
    AnfAlgo::SetNodeAttr(kAttrInputNums, MakeValue(input_num_middle), concat_middle);
    std::vector<int64_t> dyn_input_size_middle{input_num_middle};
    AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(dyn_input_size_middle), concat_middle);

    bool is_left = recv_rank_ids[6] != -1 || recv_rank_ids[5] != -1 || recv_rank_ids[7] != -1;
    bool is_right = recv_rank_ids[1] != -1 || recv_rank_ids[2] != -1 || recv_rank_ids[3] != -1;
    if (!is_left && !is_right) {
      return concat_middle;
    }

    std::vector<AnfNodePtr> concat_input_all = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
    std::vector<size_t> shape_all = single_shape;
    int64_t input_nums_all = 0;
    // left concat
    if (is_left) {
      std::vector<AnfNodePtr> concat_input_left = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
      int64_t input_num_left = 1;
      auto single_shape = AnfAlgo::GetOutputInferShape(all_to_all_v_outputs[AllToAllRealIds(6, recv_rank_ids)], 0);
      if (recv_rank_ids[7] != -1) {
        ++input_num_left;
        single_shape[2] += static_cast<size_t>(recv_lens[0]);  // H in NCHW
      }
      if (recv_rank_ids[5] != -1) {
        ++input_num_left;
        single_shape[2] += static_cast<size_t>(recv_lens[1]);  // H in NCHW
      }

      concat_input_left.insert(concat_input_left.end(), all_to_all_v_outputs.rbegin(),
                               all_to_all_v_outputs.rbegin() + input_num_left);

      auto concat_left = graph->NewCNode(concat_input_left);
      MS_EXCEPTION_IF_NULL(concat_left);

      AnfAlgo::SetOutputInferTypeAndShape(
        {AnfAlgo::GetOutputInferDataType(all_to_all_v_outputs[AllToAllRealIds(6, recv_rank_ids)], 0)}, {single_shape},
        concat_left.get());
      AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue<int64_t>(2), concat_left);
      AnfAlgo::SetNodeAttr(kAttrInputNums, MakeValue(input_num_left), concat_left);
      std::vector<int64_t> dyn_input_size_left{input_num_left};
      AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(dyn_input_size_left), concat_left);
      // connect to concat_all
      std::vector<AnfNodePtr> concat_left_outputs;
      CreateMultipleOutputsOfAnfNode(graph, concat_left, 1, &concat_left_outputs);
      if (concat_left_outputs.empty()) {
        MS_LOG(EXCEPTION) << "The node " << concat_left->DebugString()
                          << " should have at least one output, but got 0.";
      }
      concat_input_all.insert(concat_input_all.end(), concat_left_outputs.begin(), concat_left_outputs.end());
      ++input_nums_all;
      shape_all[3] += single_shape[3];
    }

    // middle concat connect to concat_all
    std::vector<AnfNodePtr> concat_middle_outputs;
    CreateMultipleOutputsOfAnfNode(graph, concat_middle, 1, &concat_middle_outputs);
    if (concat_middle_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << concat_middle->DebugString()
                        << " should have at least one output, but got 0.";
    }
    concat_input_all.insert(concat_input_all.end(), concat_middle_outputs.begin(), concat_middle_outputs.end());
    ++input_nums_all;

    if (is_right) {
      std::vector<AnfNodePtr> concat_input_right = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
      int64_t input_num_right = 1;
      auto single_shape = AnfAlgo::GetOutputInferShape(all_to_all_v_outputs[AllToAllRealIds(2, recv_rank_ids)], 0);
      if (recv_rank_ids[1] != -1) {
        ++input_num_right;
        single_shape[2] += static_cast<size_t>(recv_lens[0]);  // H in NCHW
      }
      if (recv_rank_ids[3] != -1) {
        ++input_num_right;
        single_shape[2] += static_cast<size_t>(recv_lens[1]);  // H in NCHW
      }
      concat_input_right.insert(concat_input_right.end(),
                                all_to_all_v_outputs.begin() + AllToAllRealIds(1, recv_rank_ids),
                                all_to_all_v_outputs.begin() + input_num_right + AllToAllRealIds(1, recv_rank_ids));

      auto concat_right = graph->NewCNode(concat_input_right);
      MS_EXCEPTION_IF_NULL(concat_right);

      AnfAlgo::SetOutputInferTypeAndShape(
        {AnfAlgo::GetOutputInferDataType(all_to_all_v_outputs[AllToAllRealIds(2, recv_rank_ids)], 0)}, {single_shape},
        concat_right.get());
      AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue<int64_t>(2), concat_right);
      AnfAlgo::SetNodeAttr(kAttrInputNums, MakeValue(input_num_right), concat_right);
      std::vector<int64_t> dyn_input_size_right{input_num_right};
      AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(dyn_input_size_right), concat_right);

      // connect to concat_all
      std::vector<AnfNodePtr> concat_right_outputs;
      CreateMultipleOutputsOfAnfNode(graph, concat_right, 1, &concat_right_outputs);
      if (concat_right_outputs.empty()) {
        MS_LOG(EXCEPTION) << "The node " << concat_right->DebugString()
                          << " should have at least one output, but got 0.";
      }
      concat_input_all.insert(concat_input_all.end(), concat_right_outputs.begin(), concat_right_outputs.end());
      ++input_nums_all;
      shape_all[3] += single_shape[3];
    }

    auto concat_all = graph->NewCNode(concat_input_all);
    MS_EXCEPTION_IF_NULL(concat_all);

    AnfAlgo::SetOutputInferTypeAndShape({AnfAlgo::GetOutputInferDataType(concat_input_all[1], 0)}, {shape_all},
                                        concat_all.get());
    AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue<int64_t>(3), concat_all);
    AnfAlgo::SetNodeAttr(kAttrInputNums, MakeValue(input_nums_all), concat_all);
    std::vector<int64_t> dyn_input_size_all{input_nums_all};
    AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(dyn_input_size_all), concat_all);
    return concat_all;

  } else {
    // no top or bottom concat
    std::vector<AnfNodePtr> concat_input_all = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
    int64_t input_num_all = 0;
    auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
    auto single_shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);
    // left
    if (recv_rank_ids[6] != -1) {
      concat_input_all.insert(concat_input_all.end(), all_to_all_v_outputs.end() - 1, all_to_all_v_outputs.end());
      ++input_num_all;
      single_shape[2] += static_cast<size_t>(recv_lens[2]);  // H in NCHW
    }
    // auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kAllToAllInputIdx);
    concat_input_all.push_back(neighbor_exchange_v2_input);
    ++input_num_all;
    // right
    if (recv_rank_ids[2] != -1) {
      concat_input_all.insert(concat_input_all.end(), all_to_all_v_outputs.begin(), all_to_all_v_outputs.begin() + 1);
      ++input_num_all;
      single_shape[2] += static_cast<size_t>(recv_lens[3]);  // H in NCHW
    }

    auto concat_all = graph->NewCNode(concat_input_all);
    MS_EXCEPTION_IF_NULL(concat_all);
    AnfAlgo::SetOutputInferTypeAndShape({AnfAlgo::GetOutputInferDataType(all_to_all_v_outputs[0], 0)}, {single_shape},
                                        concat_all.get());
    AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue<int64_t>(3), concat_all);
    AnfAlgo::SetNodeAttr(kAttrInputNums, MakeValue(input_num_all), concat_all);
    std::vector<int64_t> dyn_input_size_all{input_num_all};
    AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(dyn_input_size_all), concat_all);
    return concat_all;
  }
}
/**
bool IsEmpty(const std::vector<int64_t> &rank_ids) {
  for (auto ids : rank_ids) {
    if (ids != -1) {
      return false;
    }
  }
  return true;
}
*/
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
  std::vector<int64_t> split_num;
  auto split_nodes = CreateSplitNodes(graph, neighbor_exchange_v2, split_num);
  auto all_to_all_v = CreateAllToAllvNode(graph, neighbor_exchange_v2, split_nodes, split_num);
  auto concat = CreateConcatNode(graph, neighbor_exchange_v2, all_to_all_v);
  return concat;
}
}  // namespace opt
}  // namespace mindspore