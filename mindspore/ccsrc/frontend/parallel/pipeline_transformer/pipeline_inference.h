#ifndef MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_PIPELINE_INFERENCE_H_
#define MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_PIPELINE_INFERENCE_H_

#include <vector>
#include "ir/value.h"
#include "ir/graph_utils.h"
#include "base/base.h"
#include "frontend/parallel/pipeline_transformer/pipeline_scheduler.h"

namespace mindspore {
namespace parallel {
class PipelineInference : public PipelineScheduler{
 public:
  explicit PipelineInference(const FuncGraphManagerPtr &manager, const FuncGraphPtr &root, int64_t stage, int64_t stage_num)
    : PipelineScheduler(manager, root, stage, stage_num) {}
  virtual ~PipelineInference() = default;
  void GetBorderNode() override;
  void Reorder() override;

 protected:
  std::vector<BorderPair> SortBetweenMicro(const std::vector<Border> &borders);
  std::vector<Border> fwd_begin_;
  std::vector<Border> fwd_end_;
  std::vector<Border> fwd_cell_;
  std::vector<Border> fwd_params_;
};
} // namespace parallel
} // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_PIPELINE_INFERENCE_H_
