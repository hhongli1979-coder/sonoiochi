/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "scheduler/scheduler_context.h"
#include <map>
#include <memory>

namespace mindspore {
namespace scheduler {

std::shared_ptr<SchedulerContext> SchedulerContext::inst_context_ = nullptr;

std::shared_ptr<SchedulerContext> SchedulerContext::GetInstance() {
  if (inst_context_ == nullptr) {
    inst_context_.reset(new (std::nothrow) SchedulerContext());
  }
  return inst_context_;
}

void SchedulerContext::enable_distributed_scheduler(bool enabled) { distributed_scheduler_enabled_ = enabled; }

void SchedulerContext::set_node_type(int node_type) { node_type_ = node_type; }
}  // namespace scheduler
}  // namespace mindspore
