//
// Created by jojo on 23-2-6.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_FORWARD_TASK_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_FORWARD_TASK_H_

#include <functional>
#include <utility>
#include "runtime/pynative/async/task.h"
#include "pipeline/pynative/base.h"

namespace mindspore {
namespace pynative {
class ForwardTask : public AsyncTask {
 public:
  ForwardTask(std::function<void(const FrontendOpRunInfoPtr &op_run_info)> run_func, FrontendOpRunInfoPtr op_run_info)
      : AsyncTask(kForwardTask), run_func_(std::move(run_func)), op_run_info_(std::move(op_run_info)) {}
  ~ForwardTask() = default;
  void Run() override;

 private:
  std::function<void(const FrontendOpRunInfoPtr &op_run_info)> run_func_;
  FrontendOpRunInfoPtr op_run_info_;
};
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_FORWARD_TASK_H_
