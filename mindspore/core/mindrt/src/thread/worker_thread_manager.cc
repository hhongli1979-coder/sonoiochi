/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "thread/worker_thread_manager.h"
#include "src/common/log_util.h"
#include "common/log_adapter.h"
#include "thread/parallel_threadpool.h"

namespace mindspore {
WorkerThreadManager *WorkerThreadManager::GetInstance() {
  static WorkerThreadManager instance;
  return &instance;
}

int WorkerThreadManager::GetThreadPoolID() { return worker_num_; }

void WorkerThreadManager::AddWorkerThreadPool(ParallelThreadPool *thread_pool, int thread_pool_id) {
  worker_thread_pool_[thread_pool_id] = thread_pool;
  free_worker_id_.insert(thread_pool_id);
  return;
}

bool WorkerThreadManager::ActivateOtherPoolWorker(ParallelTask *task, int thread_pool_id) {
  auto pool = this->worker_thread_pool_[thread_pool_id];
  pool->RunParallel(task);
  pool->ActOtherTask();
  return true;
}
bool WorkerThreadManager::ActPool(int thread_pool_id) {
  auto pool = this->worker_thread_pool_[thread_pool_id];
  pool->SetHasOtherTask(false);
  pool->ActOtherTask();
  return true;
}

bool WorkerThreadManager::GetOtherTask() {
  // 进入空闲状态的 线程池 主动唤醒其他 线程池(线程池中有任务阻塞）
  for (auto pool_pair : worker_thread_pool_) {
    auto pool = pool_pair.second;
    if (pool->GetIsBusyThreadPool(pool_pair.first)) {
      return true;
    }
  }
  return false;
}

}  // namespace mindspore
