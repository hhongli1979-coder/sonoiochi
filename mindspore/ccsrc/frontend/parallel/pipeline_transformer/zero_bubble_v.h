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

#ifndef MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_ZERO_BUBBLE_V_H_
#define MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_ZERO_BUBBLE_V_H_

#include "frontend/parallel/pipeline_transformer/pipeline_scheduler.h"
#include "frontend/parallel/pipeline_transformer/detach_backward.h"

namespace mindspore {
namespace parallel {
class ZeroBubbleV : public PipelineScheduler {
 public:
  ZeroBubbleV(const FuncGraphManagerPtr &manager, const FuncGraphPtr &root, int64_t stage, int64_t stage_num)
      : PipelineScheduler(manager, root, stage, stage_num) {}
  virtual ~ZeroBubbleV() = default;
  void Reorder() override;
  void GetBorderNode() override;

 private:
  std::queue<BorderPair> GetTargetBorder(const std::vector<BorderPair> &ori_border, int64_t chunk);
  bool IsDetachedBackward(int64_t chunk, int64_t micro);
  AnfNodePtr GetDwBorder(const Border &bwd_cell, const NodeUsersMap &node_users_map);
  void GetBackwardBorder(const CNodePtr &cnode);
  // void LabelForOverlap1b1f();
  void ReorderFor1b1fOverlap(const std::vector<BorderPair> borders, const std::pair<size_t, size_t> &border_step4,
                             const std::pair<size_t, size_t> &border_step5);

  std::vector<std::vector<BorderPair>> GetSortedBorder(const std::vector<Border> &borders);
  std::vector<BorderPair> dw_border_;
  std::vector<PPInfo> need_detach_info_;
};

}  // namespace parallel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_ZERO_BUBBLE_V_H_
