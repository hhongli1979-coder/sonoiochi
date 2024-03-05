#ifndef MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_DEFAULT_SCHEDULER_H_
#define MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_DEFAULT_SCHEDULER_H_

#include <set>
#include <utility>
#include <string>
#include <memory>
#include <vector>
#include "ir/value.h"
#include "ir/graph_utils.h"
#include "base/base.h"
#include "utils/hash_map.h"
#include "frontend/parallel/step_parallel.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "frontend/parallel/pipeline_transformer/pipeline_scheduler.h"

namespace mindspore {
namespace parallel {
class OneForwardOneBackwardScheduler : public PipelineScheduler {
 public:
  OneForwardOneBackwardScheduler(const FuncGraphManagerPtr &manager, const FuncGraphPtr &root, int64_t stage, int64_t stage_num)
      : PipelineScheduler(manager, root, stage, stage_num) {}
  virtual ~OneForwardOneBackwardScheduler() = default; 

  void GetBorderNode() override;
  void Reorder() override;

 private:
  void MemoryOptReorder();
  std::vector<BorderPair> SortBetweenMicro(const std::vector<Border> &borders, bool is_backward);
  std::vector<BorderPair> SortInsideMicro(const std::vector<Border> &borders);
  std::vector<Border> fwd_begin_;
  std::vector<Border> fwd_end_;
  std::vector<Border> bwd_begin_;
  std::vector<Border> bwd_end_;
  std::vector<Border> fwd_cell_;
  std::vector<Border> bwd_cell_;
  std::vector<Border> fwd_params_;
  std::vector<Border> bwd_params_;
};
} // namespace parallel
} // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_DEFAULT_SCHEDULER_H_
