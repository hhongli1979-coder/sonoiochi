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
#include <algorithm>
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

// cal split attrs size_splits, shapes and num_split
int64_t CalSplitAttrs(std::vector<int64_t> *size_splits, std::vector<std::vector<size_t>> *shapes,
                      const std::vector<size_t> &base_shape, const bool is_first, const bool is_last,
                      const int64_t split_dim, const std::vector<int64_t> &send_lens) {
  int64_t num_split = 0;
  int64_t split_middle_size = base_shape[split_dim];
  std::vector<size_t> shape_tmp(base_shape);
  // [top, bottom, left, right]
  int64_t first_size = split_dim == kWDim ? send_lens[2] : send_lens[0];
  int64_t last_size = split_dim == kWDim ? send_lens[3] : send_lens[1];

  if (is_first) {
    // first
    ++num_split;
    size_splits->push_back(first_size);
    split_middle_size -= first_size;
    shape_tmp[split_dim] = first_size;
    shapes->push_back(shape_tmp);
  }
  if (is_last) {
    // middle
    ++num_split;
    split_middle_size -= last_size;
    size_splits->push_back(split_middle_size);
    shape_tmp[split_dim] = split_middle_size;
    shapes->push_back(shape_tmp);
    // last
    ++num_split;
    size_splits->push_back(last_size);
    shape_tmp[split_dim] = last_size;
    shapes->push_back(shape_tmp);
  } else {
    ++num_split;
    size_splits->push_back(split_middle_size);
    shape_tmp[split_dim] = split_middle_size;
    shapes->push_back(shape_tmp);
  }
  return num_split;
}

CNodePtr CreateSplitNode(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &split_input,
                         const std::vector<size_t> &base_shape, bool is_first, bool is_last, int64_t split_dim,
                         const std::vector<int64_t> &send_lens, TypeId input_dtype, int64_t *num_split) {
  if (split_input.empty()) {
    MS_LOG(EXCEPTION) << "The input is empty, can not create splitv node.";
    return nullptr;
  }
  auto split_v = graph->NewCNode(split_input);
  MS_EXCEPTION_IF_NULL(split_v);
  std::vector<int64_t> size_splits = {};
  std::vector<std::vector<size_t>> shapes = {};
  *num_split = CalSplitAttrs(&size_splits, &shapes, base_shape, is_first, is_last, split_dim, send_lens);

  std::vector<TypeId> dtypes(*num_split, input_dtype);
  AnfAlgo::SetOutputInferTypeAndShape(dtypes, shapes, split_v.get());
  AnfAlgo::SetNodeAttr(kAttrSplitDim, MakeValue<int64_t>(split_dim), split_v);
  AnfAlgo::SetNodeAttr(kAttrNumSplit, MakeValue<int64_t>(*num_split), split_v);
  AnfAlgo::SetNodeAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits), split_v);
  AnfAlgo::SetNodeAttr("is_backend_insert", MakeValue(true), split_v);
  return split_v;
}

// returns {top_bottom, left_right, top_corner, bottom_corner}, if no split, set it nullptr
std::vector<CNodePtr> CreateSplitNodes(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2,
                                       std::vector<int64_t> *split_num) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendRankIds);
  std::vector<int64_t> send_lens = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrSendLens);

  if (neighbor_exchange_v2->size() <= kNeighborExchangeV2InputIdx) {
    MS_LOG(EXCEPTION) << "Invalid cnode " << neighbor_exchange_v2->DebugString() << " input size "
                      << neighbor_exchange_v2->size();
  }
  std::vector<CNodePtr> split_nodes = {};

  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);

  bool is_top = ((send_rank_ids[0] != -1) || (send_rank_ids[1] != -1) || (send_rank_ids[7] != -1));
  bool is_bottom = ((send_rank_ids[3] != -1) || (send_rank_ids[4] != -1) || (send_rank_ids[5] != -1));
  bool is_left = (send_rank_ids[6] != -1);
  bool is_right = (send_rank_ids[2] != -1);

  auto dtype = AnfAlgo::GetOutputInferDataType(neighbor_exchange_v2_input, 0);  // input type, TypeId
  auto shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);     // input shape, std::vector<size_t>
  if (SizeToLong(shape.size()) != 4) {                                          // only support NCHW now
    MS_LOG(EXCEPTION) << "Invalid shape size " << shape.size() << ", only support NCHW input now!";
  }

  // splitv for top & bottom
  int64_t num_split_h = 0;
  CNodePtr split_v_top_bottom = nullptr;
  if (is_top || is_bottom) {
    std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
                                           neighbor_exchange_v2_input};

    split_v_top_bottom =
      CreateSplitNode(graph, split_input, shape, is_top, is_bottom, kHDim, send_lens, dtype, &num_split_h);
  }
  split_nodes.emplace_back(split_v_top_bottom);
  split_num->push_back(num_split_h);

  // splitv for left & right
  int64_t num_split_w = 0;
  CNodePtr split_v_left_right = nullptr;
  if (is_left || is_right) {
    std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
                                           neighbor_exchange_v2_input};
    split_v_left_right =
      CreateSplitNode(graph, split_input, shape, is_left, is_right, kWDim, send_lens, dtype, &num_split_w);
  }
  split_nodes.emplace_back(split_v_left_right);
  split_num->push_back(num_split_w);

  // splitv for corner
  if ((send_rank_ids[1] != -1) || (send_rank_ids[7] != -1) || (send_rank_ids[3] != -1) || (send_rank_ids[5] != -1)) {
    // top_bottom_split outputs
    std::vector<AnfNodePtr> split_outputs_top_bottom;
    CreateMultipleOutputsOfAnfNode(graph, split_nodes[0], static_cast<size_t>((*split_num)[0]),
                                   &split_outputs_top_bottom);
    if (split_outputs_top_bottom.empty()) {
      MS_LOG(EXCEPTION) << "The node " << split_nodes[0]->DebugString()
                        << " should have at least one output, but got 0.";
    }

    // for top corner
    if ((send_rank_ids[1] != -1) || (send_rank_ids[7] != -1)) {
      auto shape_tmp(shape);
      shape_tmp[kHDim] = send_lens[0];
      bool is_first = (send_rank_ids[7] != -1);
      bool is_last = (send_rank_ids[1] != -1);

      std::vector<AnfNodePtr> split_v_corner_top_input = {
        NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name()))};
      split_v_corner_top_input.insert(split_v_corner_top_input.end(), split_outputs_top_bottom.begin(),
                                      split_outputs_top_bottom.begin() + 1);
      int64_t num_split_top_corner = 0;
      CNodePtr split_v_corner_top = CreateSplitNode(graph, split_v_corner_top_input, shape_tmp, is_first, is_last,
                                                    kWDim, send_lens, dtype, &num_split_top_corner);

      split_nodes.emplace_back(split_v_corner_top);
      split_num->push_back(num_split_top_corner);
    } else {
      split_nodes.emplace_back(nullptr);
      split_num->push_back(0);
    }

    // for bottom corner
    if ((send_rank_ids[3] != -1) || (send_rank_ids[5] != -1)) {
      auto shape_tmp(shape);
      shape_tmp[kHDim] = send_lens[1];
      bool is_first = (send_rank_ids[5] != -1);
      bool is_last = (send_rank_ids[3] != -1);

      std::vector<AnfNodePtr> split_v_corner_bottom_input = {
        NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name()))};
      split_v_corner_bottom_input.insert(split_v_corner_bottom_input.end(), split_outputs_top_bottom.end() - 1,
                                         split_outputs_top_bottom.end());

      int64_t num_split_bottom_corner = 0;
      CNodePtr split_v_corner_bottom = CreateSplitNode(graph, split_v_corner_bottom_input, shape_tmp, is_first, is_last,
                                                       kWDim, send_lens, dtype, &num_split_bottom_corner);
      split_nodes.emplace_back(split_v_corner_bottom);
      split_num->push_back(num_split_bottom_corner);
    } else {
      split_nodes.emplace_back(nullptr);
      split_num->push_back(0);
    }
  } else {
    split_nodes.emplace_back(nullptr);
    split_num->push_back(0);
    split_nodes.emplace_back(nullptr);
    split_num->push_back(0);
  }

  return split_nodes;
}

std::vector<AnfNodePtr> CreateAllToAllvInput(const std::vector<std::vector<AnfNodePtr>> &split_outputs,
                                             const std::vector<int64_t> &send_rank_ids) {
  std::vector<AnfNodePtr> all_to_all_v_input = {NewValueNode(std::make_shared<Primitive>(kAllToAllVOpName))};
  if (send_rank_ids[0] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[0].begin(), split_outputs[0].begin() + 1);
  }
  if (send_rank_ids[1] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[2].end() - 1, split_outputs[2].end());
  }
  if (send_rank_ids[2] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[1].end() - 1, split_outputs[1].end());
  }
  if (send_rank_ids[3] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[3].end() - 1, split_outputs[3].end());
  }
  if (send_rank_ids[4] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[0].end() - 1, split_outputs[0].end());
  }
  if (send_rank_ids[5] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[3].begin(), split_outputs[3].begin() + 1);
  }
  if (send_rank_ids[6] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[1].begin(), split_outputs[1].begin() + 1);
  }
  if (send_rank_ids[7] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[2].begin(), split_outputs[2].begin() + 1);
  }
  return all_to_all_v_input;
}

std::vector<std::vector<size_t>> CalAllToAllvOutputShape(const std::vector<size_t> &base_shape,
                                                         const std::vector<int64_t> &recv_lens,
                                                         const std::vector<int64_t> &recv_rank_ids) {
  std::vector<std::vector<size_t>> shapes = {};
  if (recv_rank_ids[0] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[0]), base_shape[3]};
    shapes.emplace_back(single_shape);
  }
  if (recv_rank_ids[1] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[0]),
                                        static_cast<size_t>(recv_lens[3])};
    shapes.emplace_back(single_shape);
  }
  if (recv_rank_ids[2] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], base_shape[2], static_cast<size_t>(recv_lens[3])};
    shapes.emplace_back(single_shape);
  }
  if (recv_rank_ids[3] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[1]),
                                        static_cast<size_t>(recv_lens[3])};
    shapes.emplace_back(single_shape);
  }
  if (recv_rank_ids[4] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[1]), base_shape[3]};
    shapes.emplace_back(single_shape);
  }
  if (recv_rank_ids[5] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[1]),
                                        static_cast<size_t>(recv_lens[2])};
    shapes.emplace_back(single_shape);
  }
  if (recv_rank_ids[6] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], base_shape[2], static_cast<size_t>(recv_lens[2])};
    shapes.emplace_back(single_shape);
  }
  if (recv_rank_ids[7] != -1) {
    std::vector<size_t> single_shape = {base_shape[0], base_shape[1], static_cast<size_t>(recv_lens[0]),
                                        static_cast<size_t>(recv_lens[2])};
    shapes.emplace_back(single_shape);
  }
  return shapes;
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

  // get split nodes output, split_outputs: [top_bottom, left_right, top_corner, bottom_corner]
  std::vector<std::vector<AnfNodePtr>> split_outputs;
  for (size_t i = 0; i < split_nodes.size(); ++i) {
    std::vector<AnfNodePtr> output;
    if (split_nodes[i] != nullptr) {
      CreateMultipleOutputsOfAnfNode(graph, split_nodes[i], static_cast<size_t>(split_num[i]), &output);
      if (output.empty()) {
        MS_LOG(EXCEPTION) << "The node " << split_nodes[i]->DebugString()
                          << " should have at least one output, but got 0.";
      }
    }
    split_outputs.emplace_back(output);
  }

  // all_to_all_v input
  std::vector<AnfNodePtr> all_to_all_v_input = CreateAllToAllvInput(split_outputs, send_rank_ids);

  // output shapes and dtypes
  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
  auto base_dtype = AnfAlgo::GetOutputInferDataType(neighbor_exchange_v2_input, 0);  // input type, TypeId
  auto base_shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);     // input shape, std::vector<size_t>
  if (SizeToLong(base_shape.size()) != 4) {                                          // only support NCHW now
    MS_LOG(EXCEPTION) << "Invalid shape size " << base_shape.size() << ", only support NCHW input now!";
  }
  std::vector<std::vector<size_t>> shapes = CalAllToAllvOutputShape(base_shape, recv_lens, recv_rank_ids);

  // erase -1 in send_rank_ids
  std::vector<int64_t> real_send_rank_ids(send_rank_ids.size());
  std::vector<int64_t> real_recv_rank_ids(recv_rank_ids.size());
  auto iter1 = std::copy_if(send_rank_ids.begin(), send_rank_ids.end(), real_send_rank_ids.begin(),
                            [](const int64_t item) { return item != -1; });
  auto iter2 = std::copy_if(recv_rank_ids.begin(), recv_rank_ids.end(), real_recv_rank_ids.begin(),
                            [](const int64_t item) { return item != -1; });
  real_send_rank_ids.resize(std::distance(real_send_rank_ids.begin(), iter1));
  real_recv_rank_ids.resize(std::distance(real_recv_rank_ids.begin(), iter2));

  std::vector<TypeId> dtypes(real_recv_rank_ids.size(), base_dtype);

  // create alltoallv node
  auto all_to_all_v = graph->NewCNode(all_to_all_v_input);
  MS_EXCEPTION_IF_NULL(all_to_all_v);
  AnfAlgo::SetOutputInferTypeAndShape(dtypes, shapes, all_to_all_v.get());

  AnfAlgo::SetNodeAttr(kAttrSendRankIds, MakeValue<std::vector<int64_t>>(real_send_rank_ids), all_to_all_v);
  AnfAlgo::SetNodeAttr(kAttrRecvRankIds, MakeValue<std::vector<int64_t>>(real_recv_rank_ids), all_to_all_v);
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

CNodePtr CreateConcatNode(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &concat_input,
                          const std::vector<std::vector<size_t>> &output_shape, const std::vector<TypeId> &output_dtype,
                          int64_t axis, int64_t input_nums) {
  MS_EXCEPTION_IF_NULL(graph);
  auto concat = graph->NewCNode(concat_input);
  MS_EXCEPTION_IF_NULL(concat);
  AnfAlgo::SetOutputInferTypeAndShape(output_dtype, output_shape, concat.get());
  AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue<int64_t>(axis), concat);
  AnfAlgo::SetNodeAttr(kAttrInputNums, MakeValue(input_nums), concat);
  std::vector<int64_t> dyn_input_size_empty{input_nums};
  AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue(dyn_input_size_empty), concat);
  return concat;
}

CNodePtr CreateLeftRightConcat(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &all_to_all_v_outputs,
                               const std::vector<int64_t> &recv_rank_ids, const std::vector<int64_t> &recv_lens,
                               bool is_left) {
  MS_EXCEPTION_IF_NULL(graph);

  std::vector<AnfNodePtr> concat_input = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
  int64_t input_num = 1;
  size_t first_ids = is_left ? 7 : 1;
  size_t middle_ids = is_left ? 6 : 2;
  size_t last_ids = is_left ? 5 : 3;

  auto single_shape = AnfAlgo::GetOutputInferShape(all_to_all_v_outputs[AllToAllRealIds(middle_ids, recv_rank_ids)], 0);

  if (recv_rank_ids[first_ids] != -1) {
    ++input_num;
    single_shape[2] += static_cast<size_t>(recv_lens[0]);  // H in NCHW
  }
  if (recv_rank_ids[last_ids] != -1) {
    ++input_num;
    single_shape[2] += static_cast<size_t>(recv_lens[1]);  // H in NCHW
  }
  if (is_left) {
    concat_input.insert(concat_input.end(), all_to_all_v_outputs.rbegin(), all_to_all_v_outputs.rbegin() + input_num);
  } else {
    concat_input.insert(concat_input.end(), all_to_all_v_outputs.begin() + AllToAllRealIds(1, recv_rank_ids),
                        all_to_all_v_outputs.begin() + input_num + AllToAllRealIds(1, recv_rank_ids));
  }

  std::vector<TypeId> concat_output_dtype = {
    AnfAlgo::GetOutputInferDataType(all_to_all_v_outputs[AllToAllRealIds(middle_ids, recv_rank_ids)], 0)};
  auto concat = CreateConcatNode(graph, concat_input, {single_shape}, concat_output_dtype, kHDim, input_num);

  return concat;
}

CNodePtr CreateMiddleConcat(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2,
                            const std::vector<AnfNodePtr> &all_to_all_v_outputs,
                            const std::vector<int64_t> &recv_rank_ids, const std::vector<int64_t> &recv_lens,
                            int64_t concat_dim) {
  std::vector<AnfNodePtr> concat_input_all = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
  int64_t input_num_all = 0;
  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
  auto single_shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);
  size_t first_idx = concat_dim == kWDim ? 6 : 0;
  size_t last_idx = concat_dim == kWDim ? 2 : 4;
  size_t first_len = concat_dim == kWDim ? static_cast<size_t>(recv_lens[2]) : static_cast<size_t>(recv_lens[0]);
  size_t last_len = concat_dim == kWDim ? static_cast<size_t>(recv_lens[3]) : static_cast<size_t>(recv_lens[1]);

  // left
  if (recv_rank_ids[first_idx] != -1) {
    if (concat_dim == kWDim) {
      concat_input_all.insert(concat_input_all.end(), all_to_all_v_outputs.end() - 1, all_to_all_v_outputs.end());
    } else {
      concat_input_all.insert(concat_input_all.end(), all_to_all_v_outputs.begin(), all_to_all_v_outputs.begin() + 1);
    }

    ++input_num_all;
    single_shape[concat_dim] += first_len;
  }

  concat_input_all.push_back(neighbor_exchange_v2_input);
  ++input_num_all;
  // right
  if (recv_rank_ids[last_idx] != -1) {
    if (concat_dim == kWDim) {
      concat_input_all.insert(concat_input_all.end(), all_to_all_v_outputs.begin(), all_to_all_v_outputs.begin() + 1);
    } else {
      int64_t bottom_num = AllToAllRealIds(4, recv_rank_ids);
      concat_input_all.insert(concat_input_all.end(), all_to_all_v_outputs.begin() + bottom_num,
                              all_to_all_v_outputs.begin() + bottom_num + 1);
    }

    ++input_num_all;
    single_shape[concat_dim] += last_len;
  }

  std::vector<TypeId> concat_output_dtype = {AnfAlgo::GetOutputInferDataType(all_to_all_v_outputs[0], 0)};
  auto concat_all =
    CreateConcatNode(graph, concat_input_all, {single_shape}, concat_output_dtype, concat_dim, input_num_all);
  return concat_all;
}

CNodePtr AllToAllvRecvEmpty(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2,
                            const CNodePtr &all_to_all_v) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  MS_EXCEPTION_IF_NULL(all_to_all_v);
  // add depend for input & alltoallv
  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
  std::vector<AnfNodePtr> depend_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                          neighbor_exchange_v2_input, all_to_all_v};
  auto depend = graph->NewCNode(depend_input);
  MS_EXCEPTION_IF_NULL(depend);
  depend->set_abstract(neighbor_exchange_v2_input->abstract());
  return depend;
}

CNodePtr CreateConcatNodes(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2,
                           const CNodePtr &all_to_all_v) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2);
  MS_EXCEPTION_IF_NULL(all_to_all_v);
  std::vector<int64_t> recv_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrRecvRankIds);
  std::vector<int64_t> recv_lens = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2, kAttrRecvLens);

  int64_t all_to_all_output_num =
    std::count_if(recv_rank_ids.begin(), recv_rank_ids.end(), [](int64_t ids) { return ids != -1; });

  if (all_to_all_output_num == 0) {
    return AllToAllvRecvEmpty(graph, neighbor_exchange_v2, all_to_all_v);
  }

  std::vector<AnfNodePtr> all_to_all_v_outputs;
  CreateMultipleOutputsOfAnfNode(graph, all_to_all_v, static_cast<size_t>(all_to_all_output_num),
                                 &all_to_all_v_outputs);
  if (all_to_all_v_outputs.empty()) {
    MS_LOG(EXCEPTION) << "The node " << all_to_all_v->DebugString() << " should have at least one output, but got 0.";
  }

  if (recv_rank_ids[0] == -1 && recv_rank_ids[4] == -1) {
    return CreateMiddleConcat(graph, neighbor_exchange_v2, all_to_all_v_outputs, recv_rank_ids, recv_lens, kWDim);
  }

  // top or bottom
  // middle concat
  auto concat_middle =
    CreateMiddleConcat(graph, neighbor_exchange_v2, all_to_all_v_outputs, recv_rank_ids, recv_lens, kHDim);

  bool is_left = recv_rank_ids[6] != -1 || recv_rank_ids[5] != -1 || recv_rank_ids[7] != -1;
  bool is_right = recv_rank_ids[1] != -1 || recv_rank_ids[2] != -1 || recv_rank_ids[3] != -1;
  if (!is_left && !is_right) {
    return concat_middle;
  }

  std::vector<AnfNodePtr> concat_input_all = {NewValueNode(std::make_shared<Primitive>(kConcatOpName))};
  auto neighbor_exchange_v2_input = neighbor_exchange_v2->input(kNeighborExchangeV2InputIdx);
  std::vector<size_t> shape_all = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_input, 0);
  shape_all[2] = recv_rank_ids[0] != -1 ? shape_all[2] + static_cast<size_t>(recv_lens[0]) : shape_all[2];
  shape_all[2] = recv_rank_ids[4] != -1 ? shape_all[2] + static_cast<size_t>(recv_lens[1]) : shape_all[2];
  int64_t input_nums_all = 0;
  // left concat
  if (is_left) {
    auto concat_left = CreateLeftRightConcat(graph, all_to_all_v_outputs, recv_rank_ids, recv_lens, true);

    // connect to concat_all
    std::vector<AnfNodePtr> concat_left_outputs;
    CreateMultipleOutputsOfAnfNode(graph, concat_left, 1, &concat_left_outputs);
    if (concat_left_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << concat_left->DebugString() << " should have at least one output, but got 0.";
    }
    concat_input_all.insert(concat_input_all.end(), concat_left_outputs.begin(), concat_left_outputs.end());
    ++input_nums_all;
    shape_all[3] += recv_lens[2];
  }

  // middle concat connect to concat_all
  std::vector<AnfNodePtr> concat_middle_outputs;
  CreateMultipleOutputsOfAnfNode(graph, concat_middle, 1, &concat_middle_outputs);
  if (concat_middle_outputs.empty()) {
    MS_LOG(EXCEPTION) << "The node " << concat_middle->DebugString() << " should have at least one output, but got 0.";
  }
  concat_input_all.insert(concat_input_all.end(), concat_middle_outputs.begin(), concat_middle_outputs.end());
  ++input_nums_all;

  if (is_right) {
    auto concat_right = CreateLeftRightConcat(graph, all_to_all_v_outputs, recv_rank_ids, recv_lens, false);

    // connect to concat_all
    std::vector<AnfNodePtr> concat_right_outputs;
    CreateMultipleOutputsOfAnfNode(graph, concat_right, 1, &concat_right_outputs);
    if (concat_right_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << concat_right->DebugString() << " should have at least one output, but got 0.";
    }
    concat_input_all.insert(concat_input_all.end(), concat_right_outputs.begin(), concat_right_outputs.end());
    ++input_nums_all;
    shape_all[3] += recv_lens[3];
  }

  std::vector<TypeId> concat_right_output_dtype = {AnfAlgo::GetOutputInferDataType(concat_input_all[1], 0)};
  auto concat_all =
    CreateConcatNode(graph, concat_input_all, {shape_all}, concat_right_output_dtype, kWDim, input_nums_all);
  return concat_all;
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
  std::vector<int64_t> split_num;
  auto split_nodes = CreateSplitNodes(graph, neighbor_exchange_v2, &split_num);
  auto all_to_all_v = CreateAllToAllvNode(graph, neighbor_exchange_v2, split_nodes, split_num);
  auto concat = CreateConcatNodes(graph, neighbor_exchange_v2, all_to_all_v);
  return concat;
}

}  // namespace opt
}  // namespace mindspore
