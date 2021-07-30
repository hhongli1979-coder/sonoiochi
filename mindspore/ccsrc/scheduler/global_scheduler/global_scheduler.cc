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

#include "scheduler/global_scheduler/global_scheduler.h"
#include "scheduler/manager/graph_manager.h"

namespace mindspore {
namespace scheduler {
std::shared_ptr<GlobalScheduler> GlobalScheduler::instance_ = nullptr;

std::shared_ptr<GlobalScheduler> GlobalScheduler::GetInstance() {
  if (instance_ == nullptr) {
    instance_.reset(new (std::nothrow) GlobalScheduler());
  }
  return instance_;
}

void GlobalScheduler::DistributeGraphs() const {
  auto graph_manager = GraphManager::GetInstance();
  MS_EXCEPTION_IF_NULL(graph_manager);

  auto graphs = graph_manager->GetGraphs();
  MS_LOG(DEBUG) << "start scheduling subgraph, size: " << graphs.size();

  // todo: assign subgraph to specified target
}

void GlobalScheduler::InitScheduler() {
  // init worker
}
}  // namespace scheduler
}  // namespace mindspore
