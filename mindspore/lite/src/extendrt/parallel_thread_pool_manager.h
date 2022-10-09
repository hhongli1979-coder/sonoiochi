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

#ifndef MINDSPORE_LITE_SRC_PARALLEL_THREAD_POOL_MANAGER_H_
#define MINDSPORE_LITE_SRC_PARALLEL_THREAD_POOL_MANAGER_H_

#include <queue>
#include <vector>
#include <mutex>
#include <atomic>
#include <shared_mutex>
#include <unordered_map>
#include <condition_variable>

namespace mindspore {
class ParallelThreadPool;
struct ParallelTask;
class ParallelWorker;
class Worker;
class ParallelThreadPoolManager {
 public:
  static ParallelThreadPoolManager *GetInstance();

  ~ParallelThreadPoolManager();

  void AddParallelThreadPool(ParallelThreadPool *pool, std::vector<Worker *> workers);

  bool ActivateOtherPoolWorker(ParallelTask *task, std::vector<ParallelWorker *> free_workers, int index);

  ParallelThreadPool *GetFreePool(ParallelTask *task);

  void SetHasIdlePool(bool is_idle) { has_idle_pool_ = is_idle; }

  void ResetParallelThreadPoolManager(ParallelThreadPool *pool);

  void SetEnable(bool flag) { enable_ = flag; }

  bool GetEnable() { return enable_; }

  void SetRemainingThreadNum(int remaining_thread_num) { remaining_thread_num_ = remaining_thread_num; }

 private:
  ParallelThreadPoolManager() = default;

 private:
  std::unordered_map<ParallelThreadPool *, std::vector<ParallelWorker *>> pool_workers_;
  std::shared_mutex pool_manager_mutex_;
  std::atomic_bool has_idle_pool_ = true;
  bool enable_ = false;
  int remaining_thread_num_ = 0;
};

}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_PARALLEL_THREAD_POOL_MANAGER_H_
