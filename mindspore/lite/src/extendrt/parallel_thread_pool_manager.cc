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

#include "parallel_thread_pool_manager.h"
#include "thread/parallel_threadpool.h"

namespace mindspore {
ParallelThreadPoolManager *ParallelThreadPoolManager::GetInstance() {
  static ParallelThreadPoolManager instance;
  return &instance;
}

void ParallelThreadPoolManager::AddParallelThreadPool(ParallelThreadPool *pool, std::vector<Worker *> workers) {
  std::unique_lock<std::shared_mutex> l(pool_manager_mutex_);
  for (size_t i = 0; i < workers.size(); i++) {
    auto worker = static_cast<ParallelWorker *>(workers[i]);
    pool_workers_[pool].push_back(worker);
  }
  return;
}

ParallelThreadPool *ParallelThreadPoolManager::GetFreePool(ParallelTask *task) {
  std::shared_lock<std::shared_mutex> l(pool_manager_mutex_);
  if (!has_idle_pool_) {
    return nullptr;
  }
  for (auto &item : pool_workers_) {
    auto &pool = item.first;
    if (pool->IsIdlePool()) {
      auto &workers = item.second;
      for (size_t i = 0; i < workers.size() - remaining_thread_num_; i++) {
        workers[i]->ActivateByOtherPoolTask(task);
      }
      return pool;
    }
  }
  return nullptr;
}

void ParallelThreadPoolManager::ResetParallelThreadPoolManager(ParallelThreadPool *pool) {
  std::unique_lock<std::shared_mutex> l(pool_manager_mutex_);
  pool_workers_.erase(pool);
}

ParallelThreadPoolManager::~ParallelThreadPoolManager() {
  std::unique_lock<std::shared_mutex> l(pool_manager_mutex_);
  pool_workers_.clear();
}
}  // namespace mindspore
