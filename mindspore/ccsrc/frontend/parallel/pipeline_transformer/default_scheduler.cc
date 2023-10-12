#include <vector>
#include <string>
#include <utility>
#include <algorithm>
#include <memory>
#include "frontend/parallel/pipeline_transformer/default_scheduler.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "frontend/parallel/node_check.h"
#include "mindspore/core/ops/array_ops.h"
#include "ir/anf.h"
#include "ir/graph_utils.h"

namespace mindspore {
namespace parallel {
void OneForwardOneBackwardScheduler::GetBorderNode() {
  auto all_nodes = DeepScopedGraphSearch(root_->get_return());
  for (auto &node : all_nodes) {
    if (!IsPrimitiveCNode(node, prim::kPrimSend) && !IsPrimitiveCNode(node, prim::kPrimReceive)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    auto micro = GetValue<int64_t>(cnode->GetPrimalAttr(MICRO));
    micro_size_ = (micro + 1) > micro_size_ ? (micro + 1) : micro_size_;
    Border border = {cnode, 1, micro};
    Border border_cell = {nullptr, 1, micro};
    if (cnode->HasPrimalAttr(kPrimalAttrForwardNodeName)) {
      if (cnode->HasPrimalAttr(PIPELINE_BEGIN)) {
        auto bwd_cell = GetCellBySend(cnode);
        MS_EXCEPTION_IF_NULL(bwd_cell);
        if (stage_ == stage_num_ - 1) {
          Border bwd_begin = {bwd_cell, 1, micro};
          bwd_begin_.emplace_back(bwd_begin);
          border_cell.border = bwd_cell;
          bwd_cell_.emplace_back(border_cell);
        }
        bwd_end_.emplace_back(border);
        continue;
      }
      if (cnode->HasPrimalAttr(PIPELINE_END)) {
        auto bwd_cell = GetCellByReceive(cnode, manager_);
        MS_EXCEPTION_IF_NULL(bwd_cell);
        if (stage_ == 0) {
          Border bwd_end = {bwd_cell, 1, micro};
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
      auto fwd_cell = GetCellByReceive(cnode, manager_);
      MS_EXCEPTION_IF_NULL(fwd_cell);
      if (stage_ == stage_num_ - 1) {
        Border fwd_end = {fwd_cell, 1, micro};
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
      if (stage_ == 0) {
        Border fwd_begin = {fwd_cell, 1, micro};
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

static bool SortFuncBetweenMicro(const BorderPair &b_i, const BorderPair &b_j, int64_t stage_num, bool is_backward) {
  auto micro_i = b_i.first.micro;
  auto micro_j = b_j.first.micro;
  if (micro_i == micro_j) {
    MS_LOG(EXCEPTION) << "Some wrong when sorted order between micro.";
  }
  return micro_i < micro_j;
}

std::vector<BorderPair> OneForwardOneBackwardScheduler::SortInsideMicro(const std::vector<Border> &borders) {
  std::vector<BorderPair> out;
  for (int64_t micro = 0; micro < micro_size_; ++micro) {
    auto border = SpecifiedBorder(borders, 0, micro);
    out.emplace_back(border);
  }
  return out;
}

std::vector<BorderPair> OneForwardOneBackwardScheduler::SortBetweenMicro(const std::vector<Border> &borders, bool is_backward) {
  auto sorted_borders = SortInsideMicro(borders);
  std::sort(sorted_borders.begin(), sorted_borders.end(), 
            [this, is_backward](BorderPair a, BorderPair b)->bool {return SortFuncBetweenMicro(a, b, this->stage_num_, is_backward);});
  return sorted_borders;
}

void OneForwardOneBackwardScheduler::Reorder() {
  auto sorted_fwd_begin = SortBetweenMicro(fwd_begin_, false);
  auto sorted_fwd_end = SortBetweenMicro(fwd_end_, false);
  auto sorted_bwd_begin = SortBetweenMicro(bwd_begin_, true);
  auto sorted_bwd_end = SortBetweenMicro(bwd_end_, true);
  auto sorted_fwd_cell = SortBetweenMicro(fwd_cell_, false);
  auto sorted_bwd_cell = SortBetweenMicro(bwd_cell_, true);
  auto bias = stage_num_ - stage_ - 1;

  // WarmUp phase
  for (size_t i = 0; i < LongToSize(bias); ++i) {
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
  for (size_t i = bias; i < LongToSize(micro_size_); ++i) {
    // Not last stage
    if (stage_ != stage_num_ - 1) {
      auto stable_prior = sorted_bwd_begin[i - bias].second;
      auto stable_last = sorted_fwd_end[i].first;
      ControlOrder(stable_prior, stable_last);
      auto stable_prior_2 = sorted_fwd_cell[i].second;
      auto stable_last_2 = sorted_bwd_begin[i - bias].first;
      ControlOrder(stable_prior_2, stable_last_2);
      auto stable_prior_3 = sorted_fwd_end[i].second;
      auto stable_last_3 = sorted_bwd_cell[i - bias].first;
      ControlOrder(stable_prior_3, stable_last_3);
      if (i != LongToSize(micro_size_ - 1)) {
        auto stable_prior_4 = sorted_bwd_end[i - bias].second;
        auto stable_last_4 = sorted_fwd_begin[i + 1].first;
        ControlOrder(stable_prior_4, stable_last_4);
      }
    } else {
      // last stage
      auto stable_prior = sorted_fwd_end[i].second;
      auto stable_last = sorted_bwd_begin[i - bias].first;
      ControlOrder(stable_prior, stable_last);
      if (i != LongToSize(micro_size_ - 1)) {
        auto stable_prior2 = sorted_bwd_end[i - bias].second;
        auto stable_last2 = sorted_fwd_begin[i + 1].first;
        ControlOrder(stable_prior2, stable_last2);
      }
    }
  }

  // End phase
  for (size_t i = LongToSize(micro_size_ - bias - 1); i < LongToSize(micro_size_); ++i) {
    if (i != LongToSize(micro_size_ - 1)) {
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
