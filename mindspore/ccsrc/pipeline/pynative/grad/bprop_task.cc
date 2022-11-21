#include "pipeline/pynative/grad/bprop_task.h"
#include "utils/log_adapter.h"
namespace mindspore {
namespace pynative {
void BpropTask::Run() {
  MS_LOG(DEBUG) << "run construct bprop task";
  run_task_();
  MS_LOG(DEBUG) << "finish construct bprop task";
}
}  // namespace pynative
}  // namespace mindspore