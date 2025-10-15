/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "runtime/pipeline/task/task.h"

namespace mindspore {
namespace runtime {
namespace {
thread_local uint64_t current_task_id = UINT64_MAX;
std::atomic<uint64_t> g_task_id = 1;
}

uint64_t TaskIdUtil::GetCurrentTaskId() {
  if (current_task_id == UINT64_MAX) {
    return g_task_id.fetch_add(1, std::memory_order_relaxed);
  } else {
    return current_task_id;
  }
}

void TaskIdUtil::SetCurrentTaskId(uint64_t task_id) {
  current_task_id = task_id;
}
}  // namespace runtime
}  // namespace mindspore
