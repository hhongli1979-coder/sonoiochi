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

  std::vector<BorderPair> exec_order;
  bool is_first_stage = stage_ == 0;
  bool is_last_stage = stage_ == stage_num_ - 1;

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

  // step8: nW
  while (!dw_phase_0.empty()) {
    exec_order.emplace_back(dw_phase_0.front());
    dw_phase_0.pop();
  }
  while (!dw_phase_1.empty()) {
    exec_order.emplace_back(dw_phase_1.front());
    dw_phase_1.pop();
  }

  for (size_t i = 0; i < exec_order.size() - 1; ++i) {
    auto prior_border = exec_order[i].second;
    auto last_border = exec_order[i + 1].first;
    ControlOrder(prior_border, last_border);
  }
}

SchedulerRegisterAction PipelineSchedulerZeroBubbleV(parallel::kPipelineZeroBubbleV,
                                                     [](const FuncGraphManagerPtr &manager, const FuncGraphPtr &root,
                                                        int64_t stage, int64_t stage_num) {
                                                       return std::make_shared<parallel::ZeroBubbleV>(manager, root,
                                                                                                      stage, stage_num);
                                                     });
}  // namespace parallel
}  // namespace mindspore
