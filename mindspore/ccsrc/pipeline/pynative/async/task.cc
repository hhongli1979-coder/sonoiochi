/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/async/task.h"
#include "pipeline/pynative/pynative_utils.h"

namespace mindspore {
namespace pynative {
namespace async {
Task::~Task() = default;

void RunOpTask::Run() {
  MS_LOG(DEBUG) << "Start";
  op_info_->base_op_run_info.graph_info = PyNativeAlgo::Common::GetSingleOpGraphInfo(
    op_info_->base_op_run_info, *op_info_->op_prim, op_info_->base_op_run_info.device_target);
  backend_->RunOp(op_info_);
  MS_LOG(DEBUG) << "End";
}
}  // namespace async
}  // namespace pynative
}  // namespace mindspore