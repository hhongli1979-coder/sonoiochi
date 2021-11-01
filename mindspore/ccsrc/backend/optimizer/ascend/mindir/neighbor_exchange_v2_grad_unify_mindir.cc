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

#include "backend/optimizer/ascend/mindir/neighbor_exchange_v2_grad_unify_mindir.h"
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
std::vector<CNodePtr> CreateSplitNodes(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2_grad,
                                       std::vector<int64_t> *split_num) {
  MS_LOG(DEBUG) << "Start create splitv nodes.";
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2_grad);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrSendRankIds);
  std::vector<int64_t> send_lens =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrSendLens);  // [top,bottom,left,right]

  if (neighbor_exchange_v2_grad->size() <=
      kNeighborExchangeV2InputIdx) {  // input[0] is primitive, and has 1 input, so it should be 2
    MS_LOG(EXCEPTION) << "Invalid cnode " << neighbor_exchange_v2_grad->DebugString() << " input size "
                      << neighbor_exchange_v2_grad->size();
  }

  auto neighbor_exchange_v2_grad_input = neighbor_exchange_v2_grad->input(kNeighborExchangeV2InputIdx);

  auto dtype = AnfAlgo::GetOutputInferDataType(neighbor_exchange_v2_grad_input, 0);
  auto shape = AnfAlgo::GetOutputInferShape(neighbor_exchange_v2_grad_input, 0);
  if (SizeToLong(shape.size()) != 4) {
    MS_LOG(EXCEPTION) << "Invalid shape size " << shape.size() << ", only support NCHW input now!";
  }

  std::vector<CNodePtr> split_nodes = {};
  // splitv for top & bottom
  bool is_top = ((send_rank_ids[0] != -1) || (send_rank_ids[1] != -1) || (send_rank_ids[7] != -1));
  bool is_bottom = ((send_rank_ids[3] != -1) || (send_rank_ids[4] != -1) || (send_rank_ids[5] != -1));
  CNodePtr split_v_top_bottom = nullptr;
  int64_t num_split_h = 0;
  if (is_top || is_bottom) {
    std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
                                           neighbor_exchange_v2_grad_input};
    split_v_top_bottom =
      CreateSplitNode(graph, split_input, shape, is_top, is_bottom, kHDim, send_lens, dtype, &num_split_h);
  }
  split_nodes.emplace_back(split_v_top_bottom);
  split_num->push_back(num_split_h);

  // splitvs for left & right
  // inputs
  std::vector<AnfNodePtr> split_outputs_top_bottom;
  std::vector<int64_t> size_split_h;
  if (split_nodes[0] != nullptr) {
    CreateMultipleOutputsOfAnfNode(graph, split_nodes[0], static_cast<size_t>(num_split_h), &split_outputs_top_bottom);
    if (split_outputs_top_bottom.empty()) {
      MS_LOG(EXCEPTION) << "The node " << split_nodes[0]->DebugString()
                        << " should have at least one output, but got 0.";
    }
    size_split_h = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(split_nodes[0], kAttrSizeSplits);
  } else {
    // just middle
    split_outputs_top_bottom.push_back(neighbor_exchange_v2_grad_input);
    size_split_h.push_back(shape[kHDim]);
  }

  // left_right splitv nodes from top to bottom
  bool is_left = (send_rank_ids[5] != -1) || (send_rank_ids[6] != -1) || (send_rank_ids[7] != -1);
  bool is_right = (send_rank_ids[1] != -1) || (send_rank_ids[2] != -1) || (send_rank_ids[3] != -1);
  if (is_left || is_right) {
    if (!is_top) {
      split_nodes.push_back(nullptr);
      split_num->push_back(0);
    }
    for (size_t i = 0; i < split_outputs_top_bottom.size(); ++i) {
      std::vector<AnfNodePtr> split_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSplitV->name())),
                                             split_outputs_top_bottom[i]};

      int64_t num_split_w = 0;
      std::vector<size_t> base_shape(shape);
      base_shape[kHDim] = size_split_h[i];
      auto split_v_left_right =
        CreateSplitNode(graph, split_input, base_shape, is_left, is_right, kWDim, send_lens, dtype, &num_split_w);
      split_nodes.emplace_back(split_v_left_right);
      split_num->push_back(num_split_w);
    }
    if (!is_bottom) {
      split_nodes.push_back(nullptr);
      split_num->push_back(0);
    }
  } else {
    split_nodes.push_back(nullptr);
    split_num->push_back(0);
    split_nodes.push_back(nullptr);
    split_num->push_back(0);
    split_nodes.push_back(nullptr);
    split_num->push_back(0);
  }
  MS_LOG(DEBUG) << "Create splitv nodes success.";
  return split_nodes;
}

// get center of input
AnfNodePtr GetCenter(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2_grad,
                     const std::vector<CNodePtr> &split_nodes, const std::vector<int64_t> &split_num,
                     const std::vector<int64_t> &send_rank_ids) {
  std::vector<AnfNodePtr> output;
  if (split_nodes[2] == nullptr) {
    if (split_nodes[0] != nullptr) {
      CreateMultipleOutputsOfAnfNode(graph, split_nodes[0], static_cast<size_t>(split_num[0]), &output);
      if (send_rank_ids[0] == -1) {
        return output[0];
      } else {
        return output[1];
      }
    } else {
      return neighbor_exchange_v2_grad->input(kNeighborExchangeV2InputIdx);
    }
  } else {
    CreateMultipleOutputsOfAnfNode(graph, split_nodes[2], static_cast<size_t>(split_num[2]), &output);
    if (send_rank_ids[6] == -1) {
      return output[0];
    } else {
      return output[1];
    }
  }
}

std::vector<AnfNodePtr> CreateAllToAllvInput(const std::vector<int64_t> &send_rank_ids,
                                             const std::vector<std::vector<AnfNodePtr>> &split_outputs,
                                             const std::vector<CNodePtr> &split_nodes) {
  std::vector<AnfNodePtr> all_to_all_v_input = {NewValueNode(std::make_shared<Primitive>(kAllToAllVOpName))};
  // only have top-bottom split
  std::vector<size_t> side_idx = {1, 2, 3, 5, 6, 7};
  bool no_send_side =
    std::all_of(side_idx.begin(), side_idx.end(), [&send_rank_ids](int idx) { return send_rank_ids[idx] == -1; });
  if (no_send_side) {
    if (send_rank_ids[0] != -1) {
      all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[0].begin(), split_outputs[0].begin() + 1);
    }
    if (send_rank_ids[4] != -1) {
      all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[0].end() - 1, split_outputs[0].end());
    }
    return all_to_all_v_input;
  }
  // 0, 1
  if (split_nodes[1] != nullptr) {
    if (send_rank_ids[7] != -1) {
      all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[1].begin() + 1, split_outputs[1].end());
    } else {
      all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[1].begin(), split_outputs[1].end());
    }
  }
  // 2
  if (split_nodes[2] != nullptr && send_rank_ids[2] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[2].end() - 1, split_outputs[2].end());
  }
  // 3, 4, 5
  if (split_nodes[3] != nullptr) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[3].rbegin(), split_outputs[3].rend());
  }
  // 6
  if (split_nodes[2] != nullptr && send_rank_ids[6] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[2].begin(), split_outputs[2].begin() + 1);
  }
  // 7
  if (split_nodes[1] != nullptr && send_rank_ids[7] != -1) {
    all_to_all_v_input.insert(all_to_all_v_input.end(), split_outputs[1].begin(), split_outputs[1].begin() + 1);
  }

  return all_to_all_v_input;
}

std::vector<std::vector<size_t>> CalAllToAllvOutputsShape(const std::vector<size_t> &base_shape,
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

CNodePtr CreateAllToAllvNode(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2_grad,
                             const std::vector<CNodePtr> &split_nodes, const std::vector<int64_t> &split_num) {
  MS_LOG(DEBUG) << "Start create alltoallv node.";
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2_grad);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrSendRankIds);
  std::vector<int64_t> recv_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrRecvRankIds);
  std::vector<int64_t> recv_lens = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrRecvLens);
  std::string group = AnfAlgo::GetNodeAttr<std::string>(neighbor_exchange_v2_grad, kAttrGroup);

  // get split nodes output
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
  std::vector<AnfNodePtr> all_to_all_v_input = CreateAllToAllvInput(send_rank_ids, split_outputs, split_nodes);

  // output shapes and dtypes
  auto centerx = GetCenter(graph, neighbor_exchange_v2_grad, split_nodes, split_num, send_rank_ids);
  auto base_dtype = AnfAlgo::GetOutputInferDataType(centerx, 0);
  auto base_shape = AnfAlgo::GetOutputInferShape(centerx, 0);
  if (SizeToLong(base_shape.size()) != 4) {
    MS_LOG(EXCEPTION) << "Invalid shape size " << base_shape.size() << ", only support NCHW input now!";
  }

  std::vector<int64_t> real_send_rank_ids(send_rank_ids.size());
  std::vector<int64_t> real_recv_rank_ids(recv_rank_ids.size());
  auto iter1 = std::copy_if(send_rank_ids.begin(), send_rank_ids.end(), real_send_rank_ids.begin(),
                            [](const int64_t item) { return item != -1; });
  auto iter2 = std::copy_if(recv_rank_ids.begin(), recv_rank_ids.end(), real_recv_rank_ids.begin(),
                            [](const int64_t item) { return item != -1; });
  real_send_rank_ids.resize(std::distance(real_send_rank_ids.begin(), iter1));
  real_recv_rank_ids.resize(std::distance(real_recv_rank_ids.begin(), iter2));

  std::vector<TypeId> dtypes(real_recv_rank_ids.size(), base_dtype);
  std::vector<std::vector<size_t>> shapes = CalAllToAllvOutputsShape(base_shape, recv_lens, recv_rank_ids);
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

CNodePtr CreatePadNode(const FuncGraphPtr &graph, const AnfNodePtr &input, const std::vector<int64_t> &begin,
                       const std::vector<int64_t> &size, const std::vector<size_t> &shape, TypeId dtype) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(input);
  std::vector<AnfNodePtr> pad_inputs = {NewValueNode(std::make_shared<Primitive>(kPadOpName)), input};
  auto pad = graph->NewCNode(pad_inputs);
  std::vector<std::vector<int64_t>> paddings;
  for (size_t i = 0; i < shape.size(); ++i) {
    paddings.emplace_back(std::vector<int64_t>{begin[i], static_cast<int64_t>(shape[i]) - begin[i] - size[i]});
  }
  AnfAlgo::SetOutputInferTypeAndShape({dtype}, {shape}, pad.get());
  AnfAlgo::SetNodeAttr(kAttrPaddings, MakeValue(paddings), pad);
  AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(std::vector<std::string>{"x"}), pad);
  return pad;
}

CNodePtr CreateSplitGradNodes(const FuncGraphPtr &graph, const CNodePtr &neighbor_exchange_v2_grad,
                              const CNodePtr &all_to_all_v, const std::vector<CNodePtr> &split_nodes,
                              const std::vector<int64_t> &split_num) {
  MS_LOG(DEBUG) << "Start create splitvs grad nodes.";
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2_grad);
  std::vector<int64_t> send_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrSendRankIds);
  std::vector<int64_t> recv_rank_ids =
    AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrRecvRankIds);
  std::vector<int64_t> recv_lens = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(neighbor_exchange_v2_grad, kAttrRecvLens);

  auto centerx = GetCenter(graph, neighbor_exchange_v2_grad, split_nodes, split_num, send_rank_ids);
  auto centerx_dtype = AnfAlgo::GetOutputInferDataType(centerx, 0);
  auto centerx_shape = AnfAlgo::GetOutputInferShape(centerx, 0);

  // empty
  int64_t all_to_all_output_num =
    std::count_if(recv_rank_ids.begin(), recv_rank_ids.end(), [](int64_t ids) { return ids != -1; });

  if (all_to_all_output_num == 0) {
    // add depend(alltoallv, centerx)
    std::vector<AnfNodePtr> depend_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                            centerx, all_to_all_v};
    auto depend = graph->NewCNode(depend_input);
    MS_EXCEPTION_IF_NULL(depend);
    depend->set_abstract(centerx->abstract());
    return depend;
  }
  // get alltoallv outputs
  std::vector<AnfNodePtr> all_to_all_v_outputs;
  CreateMultipleOutputsOfAnfNode(graph, all_to_all_v, static_cast<size_t>(all_to_all_output_num),
                                 &all_to_all_v_outputs);
  if (all_to_all_v_outputs.empty()) {
    MS_LOG(EXCEPTION) << "The node " << all_to_all_v->DebugString() << " should have at least one output, but got 0.";
  }

  // create pad nodes
  // slice begin & size
  std::vector<std::vector<int64_t>> begins = {{0, 0, 0, 0},
                                              {0, 0, 0, static_cast<int64_t>(centerx_shape[3]) - recv_lens[3]},
                                              {0, 0, 0, static_cast<int64_t>(centerx_shape[3]) - recv_lens[3]},
                                              {0, 0, static_cast<int64_t>(centerx_shape[2]) - recv_lens[1],
                                               static_cast<int64_t>(centerx_shape[3]) - recv_lens[3]},
                                              {0, 0, static_cast<int64_t>(centerx_shape[2]) - recv_lens[1], 0},
                                              {0, 0, static_cast<int64_t>(centerx_shape[2]) - recv_lens[1], 0},
                                              {0, 0, 0, 0},
                                              {0, 0, 0, 0}};
  std::vector<std::vector<int64_t>> sizes = {
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]), recv_lens[0],
     static_cast<int64_t>(centerx_shape[3])},
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]), recv_lens[0], recv_lens[3]},
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]),
     static_cast<int64_t>(centerx_shape[2]), recv_lens[3]},
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]), recv_lens[1], recv_lens[3]},
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]), recv_lens[1],
     static_cast<int64_t>(centerx_shape[3])},
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]), recv_lens[1], recv_lens[2]},
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]),
     static_cast<int64_t>(centerx_shape[2]), recv_lens[2]},
    {static_cast<int64_t>(centerx_shape[0]), static_cast<int64_t>(centerx_shape[1]), recv_lens[0], recv_lens[2]}};
  std::vector<CNodePtr> pad_nodes;
  size_t output_index = 0;
  for (size_t i = 0; i < recv_rank_ids.size(); ++i) {
    if (recv_rank_ids[i] != -1) {
      auto pad =
        CreatePadNode(graph, all_to_all_v_outputs[output_index], begins[i], sizes[i], centerx_shape, centerx_dtype);
      ++output_index;
      pad_nodes.emplace_back(pad);
    }
  }

  // create add node
  std::vector<AnfNodePtr> addn_inputs = {NewValueNode(std::make_shared<Primitive>(kAddNOpName)), centerx};
  int64_t pad_num = 1;
  for (auto pad : pad_nodes) {
    std::vector<AnfNodePtr> pad_outputs;
    CreateMultipleOutputsOfAnfNode(graph, pad, 1, &pad_outputs);
    if (pad_outputs.empty()) {
      MS_LOG(EXCEPTION) << "The node " << pad->DebugString() << " should have at least one output, but got 0.";
    }
    addn_inputs.insert(addn_inputs.end(), pad_outputs.begin(), pad_outputs.end());
    ++pad_num;
  }
  auto addn = graph->NewCNode(addn_inputs);
  MS_EXCEPTION_IF_NULL(addn);
  AnfAlgo::SetOutputInferTypeAndShape({centerx_dtype}, {centerx_shape}, addn.get());
  AnfAlgo::SetNodeAttr(kAttrDynInputSizes, MakeValue<std::vector<int64_t>>({pad_num}), addn);
  AnfAlgo::SetNodeAttr(kAttrN, MakeValue(pad_num), addn);
  MS_LOG(DEBUG) << "Create splitvs grad nodes success.";
  return addn;
}
}  // namespace

const BaseRef NeighborExchangeV2GradUnifyMindIR::DefinePattern() const {
  return VectorRef({prim::kPrimNeighborExchangeV2Grad, std::make_shared<SeqVar>()});
}
const AnfNodePtr NeighborExchangeV2GradUnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                            const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto neighbor_exchange_v2_grad = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(neighbor_exchange_v2_grad);
  std::vector<int64_t> split_num;
  auto split_nodes = CreateSplitNodes(graph, neighbor_exchange_v2_grad, &split_num);
  auto all_to_all_v = CreateAllToAllvNode(graph, neighbor_exchange_v2_grad, split_nodes, split_num);
  auto add = CreateSplitGradNodes(graph, neighbor_exchange_v2_grad, all_to_all_v, split_nodes, split_num);
  return add;
}
}  // namespace opt
}  // namespace mindspore
