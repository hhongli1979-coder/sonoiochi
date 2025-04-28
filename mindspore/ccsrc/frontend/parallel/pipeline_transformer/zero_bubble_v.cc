/**
 * Copyright 2024-2025Huawei Technologies Co., Ltd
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

#include <queue>
#include "frontend/parallel/pipeline_transformer/zero_bubble_v.h"
#include "frontend/parallel/step_parallel_utils.h"

namespace mindspore {
namespace parallel {
constexpr size_t kTwo = 2;
constexpr size_t kThree = 3;
enum class BorderType { kSend, kReceive, kCallForward, kCallBackward, kOther };

bool HasDataDependency(const AnfNodePtr &prior, const CNodePtr &next) {
  MS_EXCEPTION_IF_NULL(prior);
  MS_EXCEPTION_IF_NULL(next);
  std::vector<AnfNodePtr> next_real_inputs;
  const auto &next_inputs = next->inputs();
  std::transform(next_inputs.begin() + 1, next_inputs.end(), std::back_inserter(next_real_inputs),
                 [](const auto &input) { return GetRealInput(input); });
  return std::any_of(next_real_inputs.begin(), next_real_inputs.end(),
                     [&prior](const auto &input) { return prior == input; });
}

void ControlOrder(const AnfNodePtr &prior, const CNodePtr &last, const FuncGraphPtr &graph,
                  const std::string &tags = "zero_bubble_v_control") {
  MS_EXCEPTION_IF_NULL(prior);
  MS_EXCEPTION_IF_NULL(last);
  if (prior == last) {
    return;
  }
  const auto &manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  std::vector<AnfNodePtr> depend_input = {NewValueNode(prim::kPrimDepend), last->input(1), prior};
  auto depend = graph->NewCNode(depend_input);
  depend->set_abstract(last->input(1)->abstract());
  depend->AddPrimalAttr(tags, MakeValue(true));
  manager->SetEdge(last, 1, depend);
}

bool CompareBorderPair(const BorderPair &bp1, const BorderPair &bp2) {
  auto compare_border = [](const Border &b1, const Border &b2) {
    return b1.chunk == b2.chunk && b1.micro == b2.micro && b1.seq_chunk == b2.seq_chunk && b1.border == b2.border;
  };
  return compare_border(bp1.first, bp2.first) && compare_border(bp1.second, bp2.second);
}

BorderPair GetBorder(const std::vector<Border> &borders, int64_t chunk, int64_t micro, int64_t stage) {
  std::vector<Border> candidates;
  std::copy_if(borders.begin(), borders.end(), std::back_inserter(candidates),
               [&chunk, &micro](const auto &b) { return (b.chunk == chunk && b.micro == micro); });
  if (candidates.empty()) {
    MS_LOG(EXCEPTION) << "Can not find border of the pipeline, stage id:" << stage << ", chunk:" << chunk
                      << ", micro:" << micro;
  }
  if (candidates.size() == 1) {
    return std::make_pair(candidates.front(), candidates.back());
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto &c1, const auto &c2) {
    auto order1 = c1.border->GetPrimalAttr(ORDER);
    auto order2 = c2.border->GetPrimalAttr(ORDER);
    MS_EXCEPTION_IF_NULL(order1);
    MS_EXCEPTION_IF_NULL(order2);
    return GetValue<int64_t>(order1) < GetValue<int64_t>(order2);
  });
  return std::make_pair(candidates.front(), candidates.back());
}

void InsertCallControlEdge(const std::vector<BorderPair> &borders, const FuncGraphPtr &graph,
                           const std::string &tags = "zero_bubble_v_control") {
  size_t size = borders.size();
  if (size < kThree) {
    return;
  }
  for (size_t i = 0; i < size; i++) {
    if (i + kTwo >= size) {
      continue;
    }
    const auto &prior = borders[i];
    const auto &last = borders[i + kTwo];
    ControlOrder(prior.second.border, last.first.border, graph, tags);
  }
}

void Add1b1fReceiveAttr(const BorderPair &recv, const std::string &tag, size_t index_1b1f) {
  if (IsPrimitiveCNode(recv.second.border)) {
    recv.second.border->AddAttr(tag, MakeValue<size_t>(index_1b1f));
  }
  if (IsPrimitiveCNode(recv.first.border)) {
    recv.first.border->AddAttr(tag, MakeValue<size_t>(index_1b1f));
  }
}

void InsertContorlOrder(const std::vector<BorderPair> &borders, const FuncGraphPtr &graph, size_t start, size_t end,
                        const std::string &tags = "zero_bubble_v_control") {
  while (start < end) {
    auto prior_border = borders[start].second;
    auto last_border = borders[start + 1].first;
    ControlOrder(prior_border.border, last_border.border, graph, tags);
    start++;
  }
}

BorderType JudgeBorderType(const CNodePtr &border) {
  if (IsPrimitiveCNode(border, prim::kPrimSend)) {
    return BorderType::kSend;
  }
  if (IsPrimitiveCNode(border, prim::kPrimReceive)) {
    return BorderType::kReceive;
  }
  auto input = border->input(0);
  if (IsValueNode<FuncGraph>(input)) {
    return BorderType::kCallForward;
  }
  if (input->isa<CNode>()) {
    return BorderType::kCallBackward;
  }
  return BorderType::kOther;
}

void LabelFor1b1fOverlap(const std::vector<BorderPair> &borders, const std::pair<size_t, size_t> &border_step4,
                         const std::pair<size_t, size_t> &border_step5) {
  auto start_step4 = border_step4.first;
  auto end_step5 = border_step5.second;

  size_t index_1f1b = 0;
  size_t inter_recv_index = start_step4;
  size_t prior_cell_index = start_step4;
  for (size_t i = start_step4; i < end_step5; i++) {
    const auto &cur = borders[i];
    auto type = JudgeBorderType(cur.first.border);
    if (type == BorderType::kCallBackward) {
      prior_cell_index = i;
    }
    if (type == BorderType::kReceive) {
      inter_recv_index = i;
    }
    if (type == BorderType::kCallForward) {
      const auto &prior_cell_border = borders[prior_cell_index].second.border;
      MS_EXCEPTION_IF_NULL(prior_cell_border);
      const auto &next_cell_border = cur.first.border;
      MS_EXCEPTION_IF_NULL(next_cell_border);
      prior_cell_border->AddAttr(kCNodeAttr1f1bIndexBp, MakeValue<size_t>(index_1f1b));
      next_cell_border->AddAttr(kCNodeAttr1f1bIndexFp, MakeValue<size_t>(index_1f1b));
      auto prior_recv = borders[prior_cell_index - 1];
      const auto &prior_recv_border = prior_recv.second.border;
      MS_EXCEPTION_IF_NULL(prior_recv_border);
      if (JudgeBorderType(prior_recv_border) == BorderType::kReceive &&
          !HasDataDependency(prior_recv_border, prior_cell_border)) {
        Add1b1fReceiveAttr(prior_recv, kCNodeAttr1f1bIndexRecv, index_1f1b);
      }

      auto next_recv = borders[inter_recv_index];
      const auto &next_recv_border = next_recv.second.border;
      MS_EXCEPTION_IF_NULL(next_recv_border);
      if (inter_recv_index > prior_cell_index && !HasDataDependency(next_recv_border, next_cell_border)) {
        Add1b1fReceiveAttr(next_recv, kCNodeAttr1f1bIndexInterRecv, index_1f1b);
      }
      index_1f1b++;
    }
  }
}

BorderPair GetTargetBorderPair(const std::vector<BorderPair> &borders, bool is_reverse, BorderType type) {
  std::vector<BorderPair> sorted_borders;
  if (is_reverse) {
    sorted_borders.insert(sorted_borders.end(), borders.rbegin(), borders.rend());
  } else {
    sorted_borders.insert(sorted_borders.end(), borders.begin(), borders.end());
  }
  BorderPair null_pair;
  auto iter = std::find_if(sorted_borders.begin(), sorted_borders.end(),
                           [type](const auto &border) { return JudgeBorderType(border.first.border) == type; });
  if (iter != sorted_borders.end()) {
    return *iter;
  }
  MS_LOG(EXCEPTION) << "Get target border pair failed.";
}

bool JudgeInsertControlEdge(const CNodePtr &pre, const CNodePtr &cur) {
  const auto &pre_type = JudgeBorderType(pre);
  const auto &cur_type = JudgeBorderType(cur);
  // call_send
  if (pre_type == BorderType::kCallBackward && cur_type == BorderType::kSend) {
    return false;
  }
  // call_recv
  if (pre_type == BorderType::kCallBackward && cur_type == BorderType::kReceive) {
    return false;
  }
  // send_call
  if (pre_type == BorderType::kSend && cur_type == BorderType::kCallForward) {
    return false;
  }
  if (pre_type == BorderType::kCallBackward && cur_type == BorderType::kCallForward) {
    return false;
  }
  return true;
}

void ReorderInnerOverlap(const FuncGraphPtr &graph, const std::vector<BorderPair> borders,
                         const std::vector<std::pair<size_t, size_t>> &overlap_border,
                         const std::pair<size_t, size_t> &border_step4, const std::pair<size_t, size_t> &border_step5) {
  auto start_step4 = border_step4.first;
  auto end_step5 = border_step5.second;
  auto pre_index = start_step4;

  for (size_t i = 0; i < overlap_border.size(); i++) {
    const auto &index = overlap_border[i];
    auto start_index = index.first;
    auto end_index = index.second;
    const auto &start = borders[start_index];
    const auto &end = borders[end_index];
    MS_LOG(INFO) << "ZeroBubbleV::ReorderInnerOverlap: start_index: " << start_index << ", end_index: " << end_index
                 << ", overlap_border size: " << overlap_border.size();
    MS_LOG(INFO) << "ZeroBubbleV::ReorderInnerOverlap: start: " << start.second.border->ToString()
                 << ", end: " << end.first.border->ToString();
    ControlOrder(start.second.border, end.first.border, graph, kPrimalAttr1b1fCallCall);
    InsertContorlOrder(borders, graph, pre_index, start_index);
    pre_index = end_index;
    if (end_index - start_index <= 1) {
      continue;
    }
    for (size_t j = start_index + 1; j <= end_index; j++) {
      const auto &pre_cur = borders[j - 1];
      const auto &cur = borders[j];
      const auto &pre_cur_border = pre_cur.second.border;
      const auto &cur_border = cur.first.border;
      if (JudgeInsertControlEdge(pre_cur_border, cur_border)) {
        ControlOrder(pre_cur_border, cur_border, graph, "inner_overlap");
      }
      const auto &cur_border_type = JudgeBorderType(cur_border);
      if (cur_border_type == BorderType::kSend) {
        auto next_users = GetOutputNodesWithFilter(
          end.first.border, [&](const AnfNodePtr &anode) { return IsPrimitiveCNode(anode, prim::kPrimTupleGetItem); });
        for (const auto &next_user : next_users) {
          if (IsPrimitiveCNode(next_user.first, prim::kPrimDepend)) {
            ControlOrder(cur.second.border, next_user.first->cast<CNodePtr>(), graph, "send_out_1f1b");
          }
        }
      }
      if (cur_border_type == BorderType::kReceive) {
        auto cell_inputs = start.second.border->inputs();
        for (const auto &cell_input : cell_inputs) {
          if (IsPrimitiveCNode(cell_input, prim::kPrimDepend)) {
            ControlOrder(cell_input, cur.first.border, graph, "input_recv_1f1b");
          }
        }
      }
    }
  }
  InsertContorlOrder(borders, graph, overlap_border.back().second, end_step5);
}

bool ZeroBubbleV::IsDetachedBackward(int64_t chunk, int64_t micro) {
  for (const auto &cur_info : need_detach_info_) {
    if (cur_info.chunk == chunk && cur_info.micro == micro) {
      return true;
    }
  }
  return false;
}

void ZeroBubbleV::GetBackwardBorder(const CNodePtr &cnode) {
  auto chunk = GetValue<int64_t>(cnode->GetPrimalAttr(CHUNK));
  auto micro = GetValue<int64_t>(cnode->GetPrimalAttr(MICRO));
  Border border = {cnode, chunk, micro};
  Border border_cell = {nullptr, chunk, micro};
  auto node_users_map = manager_->node_users();

  if (cnode->HasPrimalAttr(PIPELINE_BEGIN)) {
    auto bwd_cell = GetCellBySend(cnode);
    MS_EXCEPTION_IF_NULL(bwd_cell);
    if ((stage_ == stage_num_ - 1 && chunk == 0) || (stage_ == 0 && chunk == 1)) {
      Border bwd_begin = {bwd_cell, chunk, micro};
      bwd_begin_.emplace_back(bwd_begin);
      border_cell.border = bwd_cell;
      bwd_cell_.emplace_back(border_cell);
    }
    bwd_end_.emplace_back(border);
  }
  if (cnode->HasPrimalAttr(PIPELINE_END)) {
    auto bwd_cell = GetCellByReceive(cnode, manager_);
    MS_EXCEPTION_IF_NULL(bwd_cell);
    if ((stage_ == 0 && chunk == 0) || (stage_ == stage_num_ - 1 && chunk == 1)) {
      Border bwd_end = {bwd_cell, chunk, micro};
      bwd_end_.emplace_back(bwd_end);
    }
    border_cell.border = bwd_cell;
    bwd_cell_.emplace_back(border_cell);
    bwd_begin_.emplace_back(border);
  }
  auto dw_node = GetDwBorder(border_cell, node_users_map);
  if (dw_node != nullptr) {
    auto dw_cnode = dw_node->cast<CNodePtr>();
    if (dw_cnode->HasPrimalAttr(VISITED)) {
      return;
    }
    dw_cnode->AddPrimalAttr(VISITED, MakeValue(true));
    Border dw_border = {dw_cnode, chunk, micro};
    dw_border_.emplace_back(std::make_pair(dw_border, dw_border));
  }
  if (cnode->HasPrimalAttr(PIPELINE_PARAM)) {
    bwd_params_.emplace_back(border);
  }
}

AnfNodePtr ZeroBubbleV::GetDwBorder(const Border &bwd_cell, const NodeUsersMap &node_users_map) {
  auto cnode = bwd_cell.border;
  if (cnode == nullptr) {
    return nullptr;
  }
  auto tuple_get_item = cnode->input(0)->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(tuple_get_item);
  auto closure_call = tuple_get_item->input(1);
  auto call_users = node_users_map.at(closure_call);
  for (const auto &call_user : call_users) {
    auto cuser = call_user.first->cast<CNodePtr>();
    if (!IsPrimitiveCNode(cuser, prim::kPrimTupleGetItem)) {
      continue;
    }
    auto index = GetTupleGetItemIndex(cuser);
    if (index != DW_INDEX) {
      continue;
    }
    auto dw_call = node_users_map.at(cuser).front();
    if (dw_call.second != 0) {
      MS_LOG(EXCEPTION) << "Can't find dw call node.";
    }
    return node_users_map.at(cuser).front().first;
  }
  return nullptr;
}

void ZeroBubbleV::GetBorderNode() {
  auto all_nodes = TopoSort(root_->get_return(), SuccDeeperSimple);
  GetChunkNumMicroSize(all_nodes);
  need_detach_info_ = InferNeedDetachInfo(stage_, micro_size_);
  if (chunk_num_ != 2) {
    MS_LOG(EXCEPTION) << "Zero Bubble V scheduler only support chunk_num is 2, but got:" << chunk_num_;
  }
  for (const auto &node : all_nodes) {
    if (!IsPrimitiveCNode(node, prim::kPrimSend) && !IsPrimitiveCNode(node, prim::kPrimReceive)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (!cnode->HasPrimalAttr(CHUNK) || !cnode->HasPrimalAttr(MICRO)) {
      continue;
    }
    if (cnode->HasPrimalAttr(kPrimalAttrForwardNodeName)) {
      GetBackwardBorder(cnode);
      continue;
    }
    auto chunk = GetValue<int64_t>(cnode->GetPrimalAttr(CHUNK));
    auto micro = GetValue<int64_t>(cnode->GetPrimalAttr(MICRO));
    Border border = {cnode, chunk, micro};
    Border border_cell = {nullptr, chunk, micro};
    if (cnode->HasPrimalAttr(PIPELINE_BEGIN)) {
      auto fwd_cell = GetCellByReceive(cnode, manager_);
      MS_EXCEPTION_IF_NULL(fwd_cell);
      if ((chunk == 1 && stage_ == 0) || (chunk == 0 && stage_ == stage_num_ - 1)) {
        Border fwd_end = {fwd_cell, chunk, micro};
        fwd_end_.emplace_back(fwd_end);
      }
      border_cell.border = fwd_cell;
      fwd_cell_.emplace_back(border_cell);
      fwd_begin_.emplace_back(border);
      continue;
    }

    if (cnode->HasPrimalAttr(PIPELINE_END)) {
      auto fwd_cell = GetCellBySend(cnode);
      MS_EXCEPTION_IF_NULL(fwd_cell);
      if ((stage_ == 0 && chunk == 0) || (stage_ == stage_num_ - 1 && chunk == 1)) {
        Border fwd_begin = {fwd_cell, chunk, micro};
        fwd_begin_.emplace_back(fwd_begin);
        border_cell.border = fwd_cell;
        fwd_cell_.emplace_back(border_cell);
      }
      fwd_end_.emplace_back(border);
      continue;
    }
    if (cnode->HasPrimalAttr(PIPELINE_PARAM)) {
      fwd_params_.emplace_back(border);
      continue;
    }
  }
}

static bool SortInAscendingOrder(const BorderPair &a, const BorderPair &b) {
  auto micro_a = a.first.micro;
  auto micro_b = b.first.micro;
  return micro_a < micro_b;
}

std::queue<BorderPair> ZeroBubbleV::GetTargetBorder(const std::vector<BorderPair> &ori_border, int64_t chunk) {
  std::queue<BorderPair> border_q;
  std::vector<BorderPair> border_v;
  for (const auto &border : ori_border) {
    if (border.first.chunk == chunk) {
      border_v.emplace_back(border);
    }
  }
  std::sort(border_v.begin(), border_v.end(),
            [](BorderPair a, BorderPair b) -> bool { return SortInAscendingOrder(a, b); });

  for (const auto &border : border_v) {
    border_q.push(border);
  }
  return border_q;
}

std::vector<std::vector<BorderPair>> ZeroBubbleV::GetSortedBorder(const std::vector<Border> &borders) {
  size_t chunk_num = LongToSize(chunk_num_);
  size_t micro_size = LongToSize(micro_size_);
  std::vector<std::vector<BorderPair>> sorted_borders(chunk_num, std::vector<BorderPair>(micro_size));
  for (size_t chunk = 0; chunk < chunk_num; chunk++) {
    for (size_t micro = 0; micro < micro_size; micro++) {
      auto border = GetBorder(borders, chunk, micro, stage_);
      sorted_borders[chunk][micro] = border;
    }
  }
  return sorted_borders;
}

void ZeroBubbleV::ReorderFor1b1fOverlap(const std::vector<BorderPair> borders,
                                        const std::pair<size_t, size_t> &border_step4,
                                        const std::pair<size_t, size_t> &border_step5) {
  // before: recv, fwd_cell
  // after: backward, send
  auto start_step4 = border_step4.first;
  auto end_step4 = border_step4.second;
  auto start_step5 = border_step5.first;
  auto end_step5 = border_step5.second;
  InsertContorlOrder(borders, root_, 0, start_step4, "before_overlap");
  std::vector<BorderPair> before_overlap(borders.begin(), borders.begin() + start_step4);
  std::vector<BorderPair> after_overlap(borders.begin() + end_step5, borders.end());
  std::vector<BorderPair> after_step4(borders.begin() + start_step5, borders.end());
  auto pre_cell_step4 = GetTargetBorderPair(before_overlap, true, BorderType::kCallForward);

  std::vector<BorderPair> borders_step4(borders.begin() + start_step4, borders.begin() + end_step4);
  std::vector<BorderPair> borders_step5(borders.begin() + start_step5, borders.begin() + end_step5);

  BorderPair next_cell_step4 = GetTargetBorderPair(after_step4, false, BorderType::kCallBackward);
  BorderPair pre_cell_step5 = GetTargetBorderPair(borders_step4, true, BorderType::kCallForward);
  BorderPair next_cell_step5 = GetTargetBorderPair(after_overlap, false, BorderType::kCallBackward);

  std::vector<BorderPair> call_call_step4{pre_cell_step4};
  std::vector<BorderPair> call_call_step5{pre_cell_step5};

  bool is_step4 = true;

  auto call_call_control = [&call_call_step4, &call_call_step5](const BorderPair &cur, bool is_step4) {
    if (is_step4) {
      call_call_step4.push_back(cur);
    } else {
      call_call_step5.push_back(cur);
    }
  };
  size_t overlap_bp_index = 0;
  std::vector<std::pair<size_t, size_t>> overlap_border_index;
  MS_LOG(INFO) << "ZeroBubbleV::ReorderFor1b1fOverlap: start_step4: " << start_step4 << ", end_step5: " << end_step5;
  for (size_t i = start_step4; i < end_step5; i++) {
    if (i >= start_step5) {
      is_step4 = false;
    }
    const auto &cur = borders[i];
    auto type = JudgeBorderType(cur.first.border);
    if (type == BorderType::kCallBackward) {
      overlap_bp_index = i;
      call_call_control(cur, is_step4);
    }
    if (type == BorderType::kCallForward) {
      overlap_border_index.push_back(std::make_pair(overlap_bp_index, i));
      call_call_control(cur, is_step4);
    }
  }
  ReorderInnerOverlap(root_, borders, overlap_border_index, border_step4, border_step5);
  call_call_step4.push_back(next_cell_step4);
  call_call_step5.push_back(next_cell_step5);
  InsertCallControlEdge(call_call_step4, root_, "call_call_1f1b");
  InsertCallControlEdge(call_call_step5, root_, "call_call_1f1b");
  InsertContorlOrder(borders, root_, end_step5, borders.size() - 1, "after_overlap");
}

void MarkDualPipePhase(const std::vector<BorderPair> &orders, const std::string &tag, size_t start, size_t end,
                       size_t phase_id) {
  for (size_t i = start; i < end; i++) {
    const auto &order = orders[i];
    const auto &first_border = order.first.border;
    if (first_border != nullptr) {
      first_border->AddAttr(tag, MakeValue<size_t>(phase_id));
    }
    const auto &second_border = order.second.border;
    if (second_border != nullptr) {
      second_border->AddAttr(tag, MakeValue<size_t>(phase_id));
    }
  }
}

std::vector<BorderPair> FilterExecOrder(const std::vector<BorderPair> &orders) {
  std::vector<BorderPair> unique_exec_order;
  std::copy_if(orders.begin(), orders.end(), std::back_inserter(unique_exec_order),
               [](const auto &item) { return item.first.border != nullptr && item.second.border != nullptr; });
  auto iter = std::unique(unique_exec_order.begin(), unique_exec_order.end(), CompareBorderPair);
  unique_exec_order.erase(iter, unique_exec_order.end());
  return unique_exec_order;
}

std::pair<size_t, size_t> FindBorderIndex(const std::vector<BorderPair> &orders, const std::string &phase_tag,
                                          size_t phase_id) {
  std::pair<size_t, size_t> index;
  bool has_find = false;
  for (size_t i = 0; i < orders.size(); i++) {
    const auto &border = orders[i].first.border;
    MS_EXCEPTION_IF_NULL(border);
    if (border->HasAttr(phase_tag) && GetValue<size_t>(border->GetAttr(phase_tag)) == phase_id) {
      if (!has_find) {
        index.first = i;
        has_find = true;
      }
      index.second = i;
    }
  }
  if (!has_find) {
    MS_LOG(EXCEPTION) << "Has not find border index, phase_id: " << phase_id;
  }
  index.second++;
  return index;
}

void ZeroBubbleV::Reorder() {
  auto fwd_begin = SortInsideMicro(fwd_begin_);
  auto fwd_end = SortInsideMicro(fwd_end_);
  auto fwd_cell = SortInsideMicro(fwd_cell_);
  auto bwd_begin = SortInsideMicro(bwd_begin_);
  auto bwd_end = SortInsideMicro(bwd_end_);
  auto bwd_cell = SortInsideMicro(bwd_cell_);

  auto fwd_begin_phase_0 = GetTargetBorder(fwd_begin, 0);
  auto fwd_cell_phase_0 = GetTargetBorder(fwd_cell, 0);
  auto fwd_end_phase_0 = GetTargetBorder(fwd_end, 0);
  auto bwd_begin_phase_0 = GetTargetBorder(bwd_begin, 0);
  auto bwd_cell_phase_0 = GetTargetBorder(bwd_cell, 0);
  auto bwd_end_phase_0 = GetTargetBorder(bwd_end, 0);
  auto dw_phase_0 = GetTargetBorder(dw_border_, 0);

  auto fwd_begin_phase_1 = GetTargetBorder(fwd_begin, 1);
  auto fwd_cell_phase_1 = GetTargetBorder(fwd_cell, 1);
  auto fwd_end_phase_1 = GetTargetBorder(fwd_end, 1);
  auto bwd_begin_phase_1 = GetTargetBorder(bwd_begin, 1);
  auto bwd_cell_phase_1 = GetTargetBorder(bwd_cell, 1);
  auto bwd_end_phase_1 = GetTargetBorder(bwd_end, 1);
  auto dw_phase_1 = GetTargetBorder(dw_border_, 1);

  auto offset = common::GetEnv("ZBV_offset");
  if (offset.empty()) {
    offset = "0";
  }
  int64_t offset_int = 0;
  (void)StringToInt(&offset, &offset_int);
  if (stage_ == 0) {
    offset_int = stage_num_ - 1;
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: fwd_cell_phase 1: " << fwd_cell_phase_1.size()
               << ", fwd_cell_phase0: " << fwd_cell_phase_0.size() << ", bwd_cell_phase0: " << bwd_cell_phase_0.size()
               << ", bwd_cell_phase1: " << bwd_cell_phase_1.size() << ", fwd_begin_phase0: " << fwd_begin_phase_0.size()
               << ", fwd_begin_phase1: " << fwd_begin_phase_1.size()
               << ", bwd_begin_phase0: " << bwd_begin_phase_0.size()
               << ", bwd_begin_phase1: " << bwd_begin_phase_1.size() << ", fwd_end_phase0: " << fwd_end_phase_0.size()
               << ", fwd_end_phase1: " << fwd_end_phase_1.size() << ", bwd_end_phase0: " << bwd_end_phase_0.size()
               << ", bwd_end_phase1: " << bwd_end_phase_1.size();
  auto fwd_cell_phase_1_bak = fwd_cell_phase_1;
  MS_LOG(INFO) << "ZeroBubbleV::Reorder fwd_cell_phase1 begin. fwd_cell_phase_1_bak size: "
               << fwd_cell_phase_1_bak.size();
  auto fsize = fwd_cell_phase_1_bak.size();
  for (size_t i = 0; i < fsize; i++) {
    const auto &border = fwd_cell_phase_1_bak.front();
    fwd_cell_phase_1_bak.pop();
    MS_LOG(INFO) << "border: " << border.first.border->ToString();
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder fwd_cell_phase1 end.";

  auto fwd_end_phase_1_bak = fwd_end_phase_1;
  MS_LOG(INFO) << "ZeroBubbleV::Reorder fwd_end_phase1 begin. fwd_end_phase_1_bak size: " << fwd_end_phase_1_bak.size();
  auto fesize = fwd_end_phase_1_bak.size();
  for (size_t i = 0; i < fesize; i++) {
    const auto &border = fwd_end_phase_1_bak.front();
    fwd_end_phase_1_bak.pop();
    MS_LOG(INFO) << "border: " << border.first.border->ToString();
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder fwd_end_phase1 end.";

  std::vector<BorderPair> exec_order;
  bool is_first_stage = stage_ == 0;
  bool is_last_stage = stage_ == stage_num_ - 1;
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 0 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 0 exec_order size: " << exec_order.size();

  size_t start_index = 0;
  const std::string phase_tag = "dual_pipe_phase";
  // step1: nF0
  auto step_1 = (stage_num_ - stage_ - 1) * 2;
  for (int64_t i = 0; i < step_1; ++i) {
    exec_order.emplace_back(fwd_begin_phase_0.front());
    fwd_begin_phase_0.pop();
    exec_order.emplace_back(fwd_cell_phase_0.front());
    fwd_cell_phase_0.pop();
    exec_order.emplace_back(fwd_end_phase_0.front());
    fwd_end_phase_0.pop();
  }
  size_t end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex1);
  start_index = exec_order.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 1 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 1 exec_order size: " << exec_order.size();

  // step2: nF0F1
  auto step_2 = stage_ + 1;
  exec_order.emplace_back(fwd_begin_phase_0.front());
  fwd_begin_phase_0.pop();
  for (int64_t i = 0; i < step_2; ++i) {
    exec_order.emplace_back(fwd_cell_phase_0.front());
    fwd_cell_phase_0.pop();
    if (!is_first_stage) {
      exec_order.emplace_back(fwd_begin_phase_0.front());
    }
    fwd_begin_phase_0.pop();
    exec_order.emplace_back(fwd_begin_phase_1.front());
    fwd_begin_phase_1.pop();
    exec_order.emplace_back(fwd_cell_phase_1.front());
    fwd_cell_phase_1.pop();
    if (!is_first_stage) {
      exec_order.emplace_back(fwd_end_phase_1.front());
    }
    fwd_end_phase_1.pop();
    if (!is_last_stage) {
      exec_order.emplace_back(fwd_end_phase_0.front());
    }
    fwd_end_phase_0.pop();
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 2 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 2 exec_order size: " << exec_order.size();
  end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex2);
  start_index = exec_order.size();

  // step3: nB1W1F1
  auto step_3 = stage_num_ - stage_ - 1;
  for (int64_t i = 0; i < step_3; ++i) {
    exec_order.emplace_back(bwd_begin_phase_1.front());
    bwd_begin_phase_1.pop();
    exec_order.emplace_back(bwd_cell_phase_1.front());
    bwd_cell_phase_1.pop();
    // recv in advance
    exec_order.emplace_back(fwd_begin_phase_1.front());
    fwd_begin_phase_1.pop();
    exec_order.emplace_back(bwd_end_phase_1.front());
    bwd_end_phase_1.pop();
    exec_order.emplace_back(dw_phase_1.front());
    dw_phase_1.pop();
    exec_order.emplace_back(fwd_cell_phase_1.front());
    fwd_cell_phase_1.pop();
    exec_order.emplace_back(fwd_end_phase_1.front());
    fwd_end_phase_1.pop();
  }
  end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex3);
  start_index = exec_order.size();

  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 3 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 3 exec_order size: " << exec_order.size();
  // step4: nB1F0B0F1
  auto step_4 = micro_size_ - stage_num_ * 2 + stage_ + 1;
  for (int64_t i = 0; i < step_4; ++i) {
    if (i == 0) {
      // B1F0
      exec_order.emplace_back(bwd_begin_phase_1.front());
      bwd_begin_phase_1.pop();
      exec_order.emplace_back(bwd_cell_phase_1.front());
      bwd_cell_phase_1.pop();
      exec_order.emplace_back(fwd_cell_phase_0.front());
      fwd_cell_phase_0.pop();
      exec_order.emplace_back(fwd_end_phase_0.front());
      fwd_end_phase_0.pop();
      // recv in advance
      if (!is_last_stage) {
        exec_order.emplace_back(fwd_begin_phase_1.front());
        exec_order.emplace_back(bwd_end_phase_1.front());
      }
      fwd_begin_phase_1.pop();
      bwd_end_phase_1.pop();

      // B0F1
      exec_order.emplace_back(bwd_begin_phase_0.front());
      bwd_begin_phase_0.pop();
      exec_order.emplace_back(bwd_cell_phase_0.front());
      bwd_cell_phase_0.pop();
      if (!is_first_stage) {
        exec_order.emplace_back(bwd_begin_phase_1.front());
      }
      bwd_begin_phase_1.pop();
      exec_order.emplace_back(fwd_cell_phase_1.front());
      fwd_cell_phase_1.pop();
      if (!is_first_stage) {
        exec_order.emplace_back(fwd_end_phase_1.front());
        exec_order.emplace_back(bwd_end_phase_0.front());
      }
      fwd_end_phase_1.pop();
      bwd_end_phase_0.pop();
    } else {
      // nB1F0
      if (!is_first_stage) {
        exec_order.emplace_back(fwd_begin_phase_0.front());
      }
      fwd_begin_phase_0.pop();
      exec_order.emplace_back(bwd_cell_phase_1.front());
      bwd_cell_phase_1.pop();
      // recv in advance
      if (!is_last_stage) {
        exec_order.emplace_back(bwd_begin_phase_0.front());
        exec_order.emplace_back(bwd_end_phase_1.front());
      }
      bwd_begin_phase_0.pop();
      bwd_end_phase_1.pop();
      exec_order.emplace_back(fwd_cell_phase_0.front());
      fwd_cell_phase_0.pop();
      // recv in advance
      if (!is_last_stage) {
        exec_order.emplace_back(fwd_begin_phase_1.front());
      }
      fwd_begin_phase_1.pop();
      exec_order.emplace_back(fwd_end_phase_0.front());
      fwd_end_phase_0.pop();

      // nB0F1
      exec_order.emplace_back(bwd_cell_phase_0.front());
      bwd_cell_phase_0.pop();
      if (!is_first_stage) {
        exec_order.emplace_back(bwd_end_phase_0.front());
        exec_order.emplace_back(bwd_begin_phase_1.front());
      }
      bwd_end_phase_0.pop();
      bwd_begin_phase_1.pop();
      exec_order.emplace_back(fwd_cell_phase_1.front());
      fwd_cell_phase_1.pop();
      exec_order.emplace_back(fwd_end_phase_1.front());
      fwd_end_phase_1.pop();
    }
  }
  end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex4);
  start_index = exec_order.size();

  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 4 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 4 exec_order size: " << exec_order.size();
  // step5: nB1B0F1
  auto step_5 = stage_num_ - stage_ - 1;
  for (int64_t i = 0; i < step_5; ++i) {
    exec_order.emplace_back(bwd_cell_phase_1.front());
    bwd_cell_phase_1.pop();
    // recv in advance
    exec_order.emplace_back(bwd_begin_phase_0.front());
    bwd_begin_phase_0.pop();
    exec_order.emplace_back(bwd_end_phase_1.front());
    bwd_end_phase_1.pop();
    exec_order.emplace_back(fwd_begin_phase_1.front());
    fwd_begin_phase_1.pop();
    exec_order.emplace_back(bwd_cell_phase_0.front());
    bwd_cell_phase_0.pop();
    exec_order.emplace_back(bwd_end_phase_0.front());
    bwd_end_phase_0.pop();
    if (!is_first_stage) {
      exec_order.emplace_back(bwd_begin_phase_1.front());
    }
    bwd_begin_phase_1.pop();
    exec_order.emplace_back(fwd_cell_phase_1.front());
    fwd_cell_phase_1.pop();
    exec_order.emplace_back(fwd_end_phase_1.front());
    fwd_end_phase_1.pop();
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 5 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 5 exec_order size: " << exec_order.size();

  end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex5);
  start_index = exec_order.size();
  // step6: nB1B0
  auto step_6 = stage_ + 1;
  for (int64_t i = 0; i < step_6; ++i) {
    exec_order.emplace_back(bwd_cell_phase_1.front());
    bwd_cell_phase_1.pop();
    // recv in advance
    if (!is_last_stage) {
      exec_order.emplace_back(bwd_begin_phase_0.front());
    }
    bwd_begin_phase_0.pop();
    exec_order.emplace_back(bwd_end_phase_1.front());
    bwd_end_phase_1.pop();
    exec_order.emplace_back(bwd_cell_phase_0.front());
    bwd_cell_phase_0.pop();
    exec_order.emplace_back(bwd_end_phase_0.front());
    bwd_end_phase_0.pop();
    if (i != step_6 - 1) {
      exec_order.emplace_back(bwd_begin_phase_1.front());
      bwd_begin_phase_1.pop();
    }
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 6 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 6 exec_order size: " << exec_order.size();
  end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex6);
  start_index = exec_order.size();

  // step7: nWB0
  auto step_7 = stage_num_ - stage_ - 1;
  for (int64_t i = 0; i < step_7; ++i) {
    if (i >= offset_int) {
      exec_order.emplace_back(dw_phase_0.front());
      dw_phase_0.pop();
    }
    exec_order.emplace_back(bwd_begin_phase_0.front());
    bwd_begin_phase_0.pop();
    exec_order.emplace_back(bwd_cell_phase_0.front());
    bwd_cell_phase_0.pop();
    exec_order.emplace_back(bwd_end_phase_0.front());
    bwd_end_phase_0.pop();
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 7 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 7 exec_order size: " << exec_order.size();
  end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex7);
  start_index = exec_order.size();

  // step8: nW
  while (!dw_phase_0.empty()) {
    exec_order.emplace_back(dw_phase_0.front());
    dw_phase_0.pop();
  }
  while (!dw_phase_1.empty()) {
    exec_order.emplace_back(dw_phase_1.front());
    dw_phase_1.pop();
  }
  end_index = exec_order.size();
  MarkDualPipePhase(exec_order, phase_tag, start_index, end_index, kIndex8);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (ms_context->get_param<std::string>(MS_CTX_PP_1F1B_OVERLAP).empty()) {
    for (size_t i = 0; i < exec_order.size() - 1; ++i) {
      auto prior_border = exec_order[i].second;
      auto last_border = exec_order[i + 1].first;
      ControlOrder(prior_border, last_border);
    }
    return;
  }
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 8 fwd_cell_phase 1: " << fwd_cell_phase_1.size();
  MS_LOG(INFO) << "ZeroBubbleV::Reorder: step 8 exec_order size: " << exec_order.size();
  const auto &unique_exec_order = FilterExecOrder(exec_order);
  MS_LOG(INFO) << "print exec order after unique. exec order size: " << unique_exec_order.size();
  std::pair<size_t, size_t> border_step4 = FindBorderIndex(unique_exec_order, phase_tag, kIndex4);
  std::pair<size_t, size_t> border_step5;
  if (is_last_stage) {
    border_step5.first = border_step4.second;
    border_step5.second = border_step4.second;
  } else {
    border_step5 = FindBorderIndex(unique_exec_order, phase_tag, kIndex5);
  }

  for (size_t i = 0; i < unique_exec_order.size(); i++) {
    const auto &border = unique_exec_order[i];
    MS_LOG(INFO) << "border: " << border.first.border->ToString();
  }
  MS_LOG(INFO) << "print exec order end.";
  MS_LOG(INFO) << "print exec order step4 index: " << border_step4.first << ", " << border_step4.second
               << ", step5 index: " << border_step5.first << ", " << border_step5.second;
  LabelFor1b1fOverlap(unique_exec_order, border_step4, border_step5);
  ReorderFor1b1fOverlap(unique_exec_order, border_step4, border_step5);
}

SchedulerRegisterAction PipelineSchedulerZeroBubbleV(parallel::kPipelineZeroBubbleV,
                                                     [](const FuncGraphManagerPtr &manager, const FuncGraphPtr &root,
                                                        int64_t stage, int64_t stage_num) {
                                                       return std::make_shared<parallel::ZeroBubbleV>(manager, root,
                                                                                                      stage, stage_num);
                                                     });
}  // namespace parallel
}  // namespace mindspore
