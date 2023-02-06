//
// Created by jojo on 23-2-6.
//

#include "pipeline/pynative/forward/forward_task.h"

namespace mindspore {
namespace pynative {
void ForwardTask::Run() {
  run_func_(op_run_info_);
}
}  // namespace pynative
}  // namespace mindspore
