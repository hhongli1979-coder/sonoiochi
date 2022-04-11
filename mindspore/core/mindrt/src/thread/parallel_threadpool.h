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

#ifndef MINDSPORE_CORE_MINDRT_RUNTIME_PARALLEL_THREADPOOL_H_
#define MINDSPORE_CORE_MINDRT_RUNTIME_PARALLEL_THREADPOOL_H_

#include <queue>
#include <vector>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include "thread/actor_threadpool.h"

namespace mindspore {
typedef struct ParallelTask : public Task {
  ParallelTask() : Task(nullptr, nullptr) {}
  std::atomic_int started{0};
  int task_num;
  std::atomic_bool valid = false;
  std::atomic_bool get = false;
} ParallelTask;
class ParallelThreadPool;
class ParallelWorker : public Worker {
 public:
  explicit ParallelWorker(ThreadPool *pool, size_t index) : Worker(pool, index) {}
  void CreateThread() override;
  bool RunLocalKernelTask() override;
  ~ParallelWorker() override {
    {
      std::lock_guard<std::mutex> _l(mutex_);
      alive_ = false;
    }
    pool_->ActiveWorkers();
    if (thread_.joinable()) {
      thread_.join();
    }
    pool_ = nullptr;
  }

 protected:
  void WaitUntilActive() override;

 private:
  void Run();
  bool RunQueueActorTask();
};

class ParallelThreadPool : public ActorThreadPool {
 public:
  // create ThreadPool that contains actor thread and kernel thread
  static ParallelThreadPool *CreateThreadPool(size_t actor_thread_num, size_t all_thread_num, BindMode bind_mode);

  static ParallelThreadPool *CreateThreadPool(size_t actor_thread_num, size_t all_thread_num,
                                              const std::vector<int> &core_list);
  ~ParallelThreadPool() override {
    for (auto &worker : workers_) {
      delete worker;
      worker = nullptr;
    }
    workers_.clear();
    for (auto &task : tasks_) {
      delete task;
      task = nullptr;
    }
    tasks_.clear();
  }
  void ActiveWorkers() override { pool_cond_var_.notify_all(); }

  int ParallelLaunch(const Func &func, Content content, int task_num) override;

  void PushActorToQueue(ActorBase *actor) override {
    if (!actor) {
      return;
    }
    {
#ifdef USE_HQUEUE
      while (!actor_queue_.Enqueue(actor)) {
      }
#else
      std::lock_guard<std::mutex> _l(actor_mutex_);
      actor_queue_.push(actor);
#endif
    }
    THREAD_DEBUG("actor[%s] enqueue success", actor->GetAID().Name().c_str());
    ActiveWorkers();
  }

  inline bool RunTaskOnce(int start, int end);

  bool RunParallel();

  inline std::condition_variable &pool_cond_var() { return pool_cond_var_; }
  // pool_cond_var_ is directly used instead of pool_cond_var(), because it can improve performance in multithreading.
  std::condition_variable pool_cond_var_;

 private:
  ParallelThreadPool() {}
  int CreateParallelThreads(size_t actor_thread_num, size_t all_thread_num, const std::vector<int> &core_list);

  std::atomic_int task_start_ = 0;
  std::atomic_int task_end_ = 0;
  std::vector<ParallelTask *> tasks_;
};
}  // namespace mindspore
#endif  // MINDSPORE_CORE_MINDRT_RUNTIME_PARALLEL_THREADPOOL_H_
