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

#include "runtime/framework/lazy_task_manager.h"

namespace mindspore::runtime {
void LazyTaskManager::Init(const std::function<void()> &execute_all) {
  execute_all_ = execute_all;
  inited_ = true;
}

void LazyTaskManager::Reset() {
  ClearAllResources();
  execute_all_ = nullptr;
  inited_ = false;
}

void LazyTaskManager::ClearAllResources() {
  build_tasks_.clear();
  std::queue<std::shared_ptr<LazyTask>> empty;
  std::swap(launch_tasks_, empty);
}

void LazyTaskManager::ExecuteRemainingTasks() {
  if (!executing_) {
    ExecuteGuard guard;
    if (execute_all_ != nullptr) {
      execute_all_();
    }
  }
}
}  // namespace mindspore::runtime
