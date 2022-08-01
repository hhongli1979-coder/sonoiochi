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

#ifndef MINDSPORE_CORE_MINDRT_RUNTIME_WORKER_THREAD_MANAGER_H_
#define MINDSPORE_CORE_MINDRT_RUNTIME_WORKER_THREAD_MANAGER_H_
#include "thread/threadpool.h"
#include <unordered_map>
#include <set>

namespace mindspore {
struct ParallelTask;
class ParallelThreadPool;
class WorkerThreadManager {
 public:
  static WorkerThreadManager *GetInstance();
  ~WorkerThreadManager() = default;

  void AddWorkerThreadPool(ParallelThreadPool *thread_pool, int thread_pool_id);
  int GetThreadPoolID();

  bool ActivateOtherPoolWorker(ParallelTask *task, int thread_pool_id);
  bool GetOtherTask();
  bool ActPool(int thread_pool_id);

 private:
  WorkerThreadManager() = default;

 private:
  // worker id <=> thread pool
  std::unordered_map<int, ParallelThreadPool *> worker_thread_pool_;
  std::set<int> free_worker_id_;
  int worker_num_ = 0;
};
}  // namespace mindspore

#endif