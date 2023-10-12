#include <vector>
#include <string>
#include <utility>
#include <algorithm>
#include <memory>
#include "frontend/parallel/pipeline_transformer/pipeline_scheduler.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "frontend/parallel/node_check.h"
#include "mindspore/core/ops/array_ops.h"
#include "ir/anf.h"
#include "ir/graph_utils.h"

namespace mindspore {
namespace parallel {
CNodePtr InterleavedScheduler::GetCellByReceive(const AnfNodePtr &node) {
  // receive->fg
  if (!IsPrimitiveCNode(node, prim::kPrimReceive)) {
    return nullptr;
  }
  auto users = manager_->node_users()[node];
  auto user = users.front().first;
  while (IsPrimitiveCNode(user, prim::kPrimDepend)) {
    users = manager_->node_users()[node];
    user = users.front().first;
  }
  auto fg_cnode = users.front().first->cast<CNodePtr>();
  return fg_cnode;
}

CNodePtr InterleavedScheduler::GetCellBySend(const AnfNodePtr &node) {
  // send->tuple_getitem->fg->slice
  if (!IsPrimitiveCNode(node, prim::kPrimSend)) {
    return nullptr;
  }
  auto cnode = node->cast<CNodePtr>();
  auto fg_node = cnode->input(1);
  while (IsPrimitiveCNode(fg_node, prim::kPrimTupleGetItem) || IsPrimitiveCNode(fg_node, prim::kPrimDepend)) {
    fg_node = fg_node->cast<CNodePtr>()->input(1);
  }
  auto fg_cnode = fg_node->cast<CNodePtr>();
  return fg_cnode;
}

void InterleavedScheduler::GetBorderNode() {
  auto all_nodes = DeepScopedGraphSearch(root_->get_return());
  for (auto &node : all_noodes) {
    if (!IsPrimitiveCNode(node, prim::kPrimSend) && !IsPrimitiveCNode(node, prim::kPrimReceive)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    auto chunk = GetValue<int64_t>(cnode->GetPrimalAttr(CHUNK));
    chunk_num_ = (chunk + 1) > chunk_num_ ? (chunk + 1) : chunk_num_;
  }
  for (auto &node : all_nodes) {
    if (!IsPrimitiveCNode(node, prim::kPrimSend) && !IsPrimitiveCNode(node, prim::kPrimReceive)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    auto chunk = GetValue<int64_t>(cnode->GetPrimalAttr(CHUNK));
    auto micro = GetValue<int64_t>(cnode->GetPrimalAttr(MICRO));
    chunk_num_ = (chunk + 1) > chunk_num_ ? (chunk + 1) : chunk_num_;
    micro_size_ = (micro + 1) > micro_size_ ? (micro + 1) : micro_size_;
    Border border = {cnode, chunk, micro};
    Border border_cell = {nullptr, chunk, micro};
    if (cnode->HasPrimalAttr(kPrimalAttrForwardNodeName)) {
      if (cnode->HasPrimalAttr(PIPELINE_BEGIN)) {
        auto bwd_cell = GetCellBySend(cnode);
        MS_EXCEPTION_IF_NULL(bwd_cell);
        if (stage_ == stage_num_ - 1 && chunk == chunk_num_ - 1) {
          Border bwd_begin = {bwd_cell, chunk, micro};
          bwd_begin_.emplace_back(bwd_begin);
          border_cell.border = bwd_cell;
          bwd_cell_.emplace_back(border_cell);
        }
        bwd_end_.emplace_back(border);
        continue;
      }
      if (cnode->HasPrimalAttr(PIPELINE_END)) {
        auto bwd_cell = GetCellByReceive(cnode);
        MS_EXCEPTION_IF_NULL(bwd_cell);
        if (stage_ == 0 && chunk == 0) {
          Border bwd_end = {bwd_cell, chunk, micro};
          bwd_end_.emplace_back(bwd_end);
        }
        border_cell.border = bwd_cell;
        bwd_cell_.emplace_back(border_cell);
        bwd_begin_.emplace_back(border);
        continue;
      }
      if (cnode->HasPrimalAttr(PIPELINE_PARAM)) {
        bwd_params_.emplace_back(border);
        continue;
      }
    }
    if (cnode->HasPrimalAttr(PIPELINE_BEGIN)) {
      auto fwd_cell = GetCellByReceive(cnode);
      MS_EXCEPTION_IF_NULL(fwd_cell);
      if (stage_ == stage_num_ - 1 && chunk == chunk_num_ - 1) {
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
      if (stage_ == 0 && chunk == 0) {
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

static bool SortFuncInsideMicro(const Border &b_i, const Border &b_j) {
  auto node_i = b_i.border;
  auto node_j = b_j.border;
  auto order_i = node_i->GetPrimalAttr(ORDER);
  auto order_j = node_j->GetPrimalAttr(ORDER);
  return (GetValue<int64_t>(order_i) < GetValue<int64_t>(order_j));
}

static bool SortFuncBetweenMicro(const BorderPair &b_i, const BorderPair &b_j, int64_t stage_num, bool is_backward) {
  auto node_i = b_i.first.border;
  auto node_j = b_j.first.border;
  auto micro_i = b_i.first.micro;
  auto micro_j = b_j.first.micro;
  auto chunk_i = b_i.first.chunk;
  auto chunk_j = b_j.first.chunk;
  auto loop_i = micro_i / stage_num;
  auto loop_j = micro_j / stage_num;
  if (loop_i != loop_j) {
    return loop_i < loop_j;
  }
  if (chunk_i != chunk_j) {
    if (is_backward) {
      return chunk_i > chunk_j;
    }
    return chunk_i < chunk_j;
  }

  if (micro_i == micro_j) {
    MS_LOG(EXCEPTION) << "Some wrong when sorted order between micro.";
  }
  return micro_i < micro_j;
}

void PipelineScheduler::ControlOrder(const Border &b_prior, const Border &b_last) {
  auto node_prior = b_prior.border;
  auto node_last = b_last.border;
  std::vector<AnfNodePtr> depend_input = {NewValueNode(prim::kPrimDepend), node_last->input(1), node_prior};
  auto depend_node = root_->NewCNode(depend_input);
  depend_node->set_abstract(node_last->input(1)->abstract());
  depend_node->AddPrimalAttr("pipeline_control", MakeValue(true));
  manager_->SetEdge(node_last, 1, depend_node);
}

std::vector<BorderPair> InterleavedScheduler::SortInsideMicro(const std::vector<Border> &borders) {
  std::vector<BorderPair> out;
  for (int64_t chunk = 0; chunk < chunk_num_; ++chunk) {
    for (int64_t micro = 0; micro < micro_size_; ++micro) {
      auto border = SpecifiedBorder(borders, chunk, micro);
      out.emplace_back(border);
    }
  }
  return out;
}

std::vector<BorderPair> InterleavedScheduler::SortBetweenMicro(const std::vector<Border> &borders, bool is_backward) {
  auto sorted_borders = SortInsideMicro(borders);
  std::sort(sorted_borders.begin(), sorted_borders.end(), 
            [this, is_backward](BorderPair a, BorderPair b)->bool {return SortFuncBetweenMicro(a, b, this->stage_num_, is_backward);});
  return sorted_borders;
}

std::pair<Border, Border> InterleavedScheduler::SpecifiedBorder(const std::vector<Border> &borders, int64_t chunk, int64_t micro) {
  std::vector<Border> candidates;
  for (auto &border : borders) {
    if (border.chunk == chunk && border.micro == micro) {
      candidates.emplace_back(border);
    }
  }
  if (candidates.empty()) {
    MS_LOG(EXCEPTION) << "Can find border of the pipeline.";
  }
  if (candidates.size() > 1) {users.front().first;
    std::sort(candidates.begin(), candidates.end(), SortFuncInsideMicro);
    ControlOrder(candidates.front(), candidates.back());
  }
  return std::make_pair(candidates.front(), candidates.back());
}

void InterleavedScheduler::Reorder2() {
  auto sorted_fwd_begin = SortBetweenMicro(fwd_begin_, false);
  auto sorted_fwd_end = SortBetweenMicro(fwd_end_, false);
  auto sorted_bwd_begin = SortBetweenMicro(bwd_begin_, true);
  auto sorted_bwd_end = SortBetweenMicro(bwd_end_, true);
  auto sorted_fwd_cell = SortBetweenMicro(fwd_cell_, false);
  auto sorted_bwd_cell = SortBetweenMicro(bwd_cell_, true);
  auto bias = stage_num_ * chunk_num_ - stage_;

  for (size_t i = 0; LongToSize(bias - 1); ++i) {
    if (stage_ == stage_num_ - 1) {
      auto prior = sorted_fwd_begin[i + 1].second;
      auto last = sorted_fwd_end[i].first;
      ControlOrder(prior, last);
      auto prior2 = sorted_fwd_end[i].second;
      auto last2 = sorted_fwd_cell[i + 1].first;
      ControlOrder(prior2, last2);
      auto prio3 = sorted_fwd_cell[i].second;
      auto last3 = sorted_fwd_begin[i + 1].first;
      ControlOrder(prior3, last3);
      continue;
    }
    auto prior = sorted_fwd_end[i].second;
    auto last = sorted_fwd_begin[i + 1].first;
    ControlOrder(prior, last);
  }
  auto temp = stage_num_;
  auto factor = stoi(common::GetEnv('PIPELINE_FACTOR'));
  if (stage_ == 0) {
    temp = stage_num_ * factor;
  }
  auto q = IntToSize(temp / (factor + 1));
  auto r = temp % (factor + 1);
  for (size_t i = bias - 1; i < LongToSize(micro_size_ * chunk_num_); ++i) {
    auto stable_prior = sorted_fwd_end[i].second;
    auto stable_last = sorted_bwd_begin[i - bias + 1].first;
    if (stage_ != stage_num_ - 1) {
      auto stable_prior = sorted_fwd_cell[i].second;
      auto stable_last = sorted_bwd_begin[i - bias + 1].first;
      ControlOrder(stable_prior, stable_last);
      auto stable_prior1 = sorted_bwd_begin[i - bias + 1].second;
      auto stable_last1 = sorted_fwd_end[i].first;
      ControlOrder(stable_prior1, stable_last1);
      auto stable_prior2 = sorted_fwd_end[i].second;
      auto stable_last2 = sorted_bwd_cell[i - bias + 1].first;
      ControlOrder(stable_prior2, stable_last2);
      if (stage_ == 0 && (stable_last.chunk != chunk_num_ - 1)) {
        if (i != LongToSize(micro_size_ * chunk_num_ - 1)) {
          if (r > 1) {
            auto actual_prior = sorted_fwd_cell[i - q].second;
            auto actual_last = sorted_fwd_begin[i + 1].first;
            ControlOrder(actual_prior, actual_last);
            auto actual_prior2 = sorted_fwd_begin[i + 1].second;
            auto actual_last2 = sorted_bwd_begin[i - bias - q + 1].first;
            ControlOrder(actual_prior2, actual_last2);
            auto actual_prior3 = sorted_bwd_end[i - bias + 1].second;
            auto actual_last3 = sorted_fwd_cell[i + 1].first;
            ControlOrder(actual_prior3, actual_last3);
            continue
          } else {
            auto actual_prior = sorted_fwd_cell[i - q].second;
            auto actual_last = sorted_fwd_begin[i + 1].first;
            ControlOrder(actual_prior, actual_last);
            if (sorted_bwd_end[i - bias + 1 -q].first.chunk == chunk_num_ - 1) {
              auto actual_prior2 = sorted_fwd_begin[i + 1].second;
              auto actual_last2 = sorted_fwd_begin[i - q + 1].first;
              ControlOrder(actual_prior2, actual_last2);
            } else {
              auto actual_prior2 = sorted_fwd_begin[i + 1].second;
              auto actual_last2 = sorted_bwd_end[i - bias + 1 - q].first;
              ControlOrder(actual_prior2, actual_last2);
            }
            auto actual_prior3 = sorted_bwd_end[i - bias + 1].second;
            auto actual_last3 = sorted_fwd_cell[i + 1].first;
            ControlOrder(actual_prior3, actual_last3);
            continue;
          }
        }
      }
      if (i != LongToSize(micro * chunk_num_ - 1)) {
        auto prior_cell = sorted_bwd_end[i - bias + 1].second;
        auto last_cell = sorted_fwd_begin[i + 1].first;
        ControlOrder(prior_cell, last_cell);
      }
    } else {
      if (stable_last.chunk != chunk_num_ - 1) {
        if (r > 1) {
          if (sorted_fwd_end[i - q - 1].second.chunk == chunk_num_ - 1) {
            auto actual_prior = sorted_fwd_cell[i - q - 1].second;
            auto actual_last = sorted_bwd_begin[i - bais + 1].first;
            ControlOrder(actual_prior, actual_last);
            auto actual_prior2 = sorted_bwd_begin[i - bias + 1].second;
            auto actual_last2 = sorted_bwd_begin[i - bias - q].first;
            ControlOrder(actual_prior2, actual_last2);
          } else {
            auto actual_prior = sorted_fwd_end[i - q - 1].second;
            auto actual_last = sorted_bwd_begin[i - bais + 1].first;
            ControlOrder(actual_prior, actual_last);
            auto actual_prior2 = sorted_bwd_begin[i - bias + 1].second;
            auto actual_last2 = sorted_bwd_cell[i - bias - q].first;
            ControlOrder(actual_prior2, actual_last2);
          }
          auto actual_prior3 = sorted_fwd_end[i].second;
          auto actual_last3 = sorted_bwd_cell[i - bias + 1].first;
          ControlOrder(actual_prior3, actual_last3);
        }
      } else {
        ControlOrder(stable_prior, stable_last);
      }
      if (i != LongToSize(micro_size_ * chunk_num_ - 1)) {
        auto stable_prior2 = sorted_bwd_end[i - bias + 1].second;
        auto stable_last2 = sorted_fwd_begin[i + 1].first;
        ControlOrder(stable_prior2, stable_last2);
      }
    }
  }

  for (size_t i = LongToSize(micro_size_ * chunk_num_ - bias + 1); i < LongToSize(micro_size_ * chunk_num_); ++i) {
    if (stage_ == stage_num_ - 1) {
      auto end_prior = sorted_bwd_begin[i].second;
      auto end_last = sorted_bwd_end[i - 1].first;
      ControlOrder(end_prior, end_last);
      auto end_prior2 = sorted_bwd_cell[i - 1].second;
      auto end_last2 = sorted_bwd_begin[i].first;
      ControlOrder(end_prior2, end_last2);
      auto end_prior3 = sorted_bwd_end[i - 1].second;
      auto end_last3 = sorted_bwd_cell[i].first;
      ControlOrder(end_prior3, end_last3);
      continue;
    }
    if (i == LongToSize(micro_size_ * chunk_num_ - bias + 1)) {
      auto end_prior = sorted_bwd_end[i - 1].second;
      auto end_last = sorted_bwd_begin[i].first;
      ControlOrder(end_prior, end_last);
    }
    if (i != LongToSize(micro_size_ * chunk_num_ - 1)) {
      auto end_prior = sorted_bwd_end[i].second;
      auto end_last = sorted_bwd_begin[i + 1].first;
      ControlOrder(end_prior, end_last);
    }
  }
    // Parameters phase
  if (!fwd_params_.empty()) {
    std::sort(fwd_params_.begin(), fwd_params_.end(), SortFuncInsideMicro);
    std::sort(bwd_params_.begin(), bwd_params_.end(), SortFuncInsideMicro);
    auto prior = fwd_params_.back();
    auto last = sorted_fwd_begin.front().first;
    ControlOrder(prior, last);
    auto prior2 = sorted_bwd_end.back().second;
    auto last2 = bwd_params_.front();
    ControlOrder(prior2, last2);
  }
}

void InterleavedScheduler::Reorder() {
  auto sorted_fwd_begin = SortBetweenMicro(fwd_begin_, false);
  auto sorted_fwd_end = SortBetweenMicro(fwd_end_, false);
  auto sorted_bwd_begin = SortBetweenMicro(bwd_begin_, true);
  auto sorted_bwd_end = SortBetweenMicro(bwd_end_, true);
  auto sorted_fwd_cell = SortBetweenMicro(fwd_cell_, false);
  auto sorted_bwd_cell = SortBetweenMicro(bwd_cell_, true);
  auto bias = stage_num_ * (chunk_num_ - 1) + (stage_num_ - stage_ - 1) * 2;

  // WarmUp phase
  for (size_t i = 0; i < LongToSize(bias); ++i) {
    // last stage
    if (stage_ == stage_num_ - 1) {
      auto prior = sorted_fwd_begin[i + 1].second;
      auto last = sorted_fwd_end[i].first;
      ControlOrder(prior, last);
      auto prior2 = sorted_fwd_end[i].second;
      auto last2 = sorted_fwd_cell[i + 1].first;
      ControlOrder(prior2, last2);
      continue;
    }
    if (i == LongToSize(bias - 1) && stage_ != stage_num_ - 1) {
      auto prior = sorted_bwd_begin[0].second;
      auto last = sorted_fwd_end[i].first;
      ControlOrder(prior, last);
      auto prior2 = sorted_fwd_end[i].second;
      auto last2 = sorted_fwd_begin[i + 1].first;
      ControlOrder(prior2, last2);
      auto prior3 = sorted_fwd_cell[i].second;
      auto last3 = sorted_bwd_begin[0].first;
      ControlOrder(prior3, last3);
    } else {
      auto prior = sorted_fwd_end[i].second;
      auto last = sorted_fwd_begin[i + 1].first;
      ControlOrder(prior, last);
    }
  }

  // Stable phase
  for (size_t i = bias; i < LongToSize(micro_size_ * chunk_num_); ++i) {
    // Not last stage
    if (stage_ != stage_num_ - 1) {
      auto stable_prior = sorted_bwd_begin[i - bias].second;
      auto stable_last = sorted_fwd_begin[i].first;
      ControlOrder(stable_prior, stable_last);
      auto stable_prior_2 = sorted_bwd_end[i - bias].second;
      auto stable_last_2 = sorted_bwd_begin[i - bias + 1].first;
      ControlOrder(stable_prior_2, stable_last_2);
      auto stable_prior_3 = sorted_bwd_begin[i - bias + 1].second;
      auto stable_last_3 = sorted_fwd_end[i].first;
      ControlOrder(stable_prior_3, stable_last_3);
      auto prior_cell = sorted_fwd_cell[i].second;
      auto last_cell = sorted_bwd_cell[i - bias].first;
      ControlOrder(prior_cell, last_cell);
      if (i != LongToSize(micro_size_ * chunk_num_ - 1)) {
        auto prior_cell2 = sorted_bwd_cell[i - bias].second;
        auto last_cell2 = sorted_fwd_cell[i + 1].first;
        ControlOrder(prior_cell2, last_cell2);
        auto stable_prior4 = sorted_fwd_end[i].second;
        auto stable_last4 = sorted_fwd_begin[i + 1].first;
        ControlOrder(stable_prior4, stable_last4);
      } else {
        auto prior = sorted_fwd_end[i].second;
        auto last = sorted_bwd_cell[i - bias + 1].first;
        ControlOrder(prior, last);
        auto prior_cell2 = sorted_bwd_cell[i - bias].second;
        auto last_cell2 = sorted_bwd_cell[i - bias + 1].first;
        ControlOrder(prior_cell2, last_cell2);
      }
    } else {
      // last stage
      auto stable_prior = sorted_fwd_end[i].second;
      auto stable_last = sorted_bwd_begin[i - bias].first;
      if (stable_last.chunk != chunk_num_ - 1) {
        auto actual_prior = sorted_bwd_begin[i - bias].second;
        auto actual_last = sorted_bwd_end[i - bias - 1].first;
        ControlOrder(actual_prior, actual_last);
        auto actual_prior2 = sorted_bwd_cell[i - bias -1].second;
        auto actual_last2 = sorted_bwd_begin[i - bias].first;
        ControlOrder(actual_prior2, actual_last2);
        auto actual_prior3 = sorted_fwd_cell[i].second;
        auto actual_last3 = sorted_bwd_cell[i - bias].first;
        ControlOrder(actual_prior3, actual_last3);
        if (i != LongToSize(micro_size_ * chunk_num_ - 1)) {
          auto actual_prior4 = sorted_fwd_end[i].second;
          auto actual_last4 = sorted_fwd_cell[i + 1].first;
          ControlOrder(actual_prior4, actual_last4);
        }
        auto actual_prior5 = sorted_fwd_begin[i + 1].second;
        auto actual_last5 = sorted_fwd_end[i].first;
        ControlOrder(actual_prior5, actual_last5);
      } else {
        ControlOrder(stable_prior, stable_last);
      }
      if (i != LongToSize(micro_size_ * chunk_num_ - 1)) {
        auto stable_prior2 = sorted_bwd_end[i - bias].second;
        auto stable_last2 = sorted_fwd_begin[i + 1].first;
        ControlOrder(stable_prior2, stable_last2);
      }
    }
  }

  // End phase
  for (size_t i = LongToSize(micro_size_ * chunk_num_ - bias); i < LongToSize(micro_size_ * chunk_num_); ++i) {
    if (stage_ == stage_num_ - 1) {
      auto end_prior = sorted_bwd_begin[i].second;
      auto end_last = sorted_bwd_end[i - 1].first;
      ControlOrder(end_prior, end_last);
      auto end_prior2 = sorted_bwd_cell[i - 1].second;
      auto end_last2 = sorted_bwd_begin[i].first;
      ControlOrder(end_prior2, end_last2);
      auto end_prior3 = sorted_bwd_end[i - 1].second;
      auto end_last3 = sorted_bwd_cell[i].first;
      ControlOrder(end_prior3, end_last3);
      continue;
    }
    if (i != LongToSize(micro_size_ * chunk_num_ - 1)) {
      auto end_prior = sorted_bwd_end[i].second;
      auto end_last = sorted_bwd_begin[i + 1].first;
      ControlOrder(end_prior, end_last);
    }
  }

  // Parameters phase
  if (!fwd_params_.empty()) {
    std::sort(fwd_params_.begin(), fwd_params_.end(), SortFuncInsideMicro);
    std::sort(bwd_params_.begin(), bwd_params_.end(), SortFuncInsideMicro);
    auto prior = fwd_params_.back();
    auto last = sorted_fwd_begin.front().first;
    ControlOrder(prior, last);
    auto prior2 = sorted_bwd_end.back().second;
    auto last2 = bwd_params_.front();
    ControlOrder(prior2, last2);
  }
}
}  // namespace parallel
}  // namespace mindspore
