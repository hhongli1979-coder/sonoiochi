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
#include <shared_mutex>
#include <condition_variable>
#include "thread/actor_threadpool.h"

namespace mindspore {
typedef struct ParallelTask : public Task {
  ParallelTask() : Task(nullptr, nullptr) {}
  std::atomic_int started{0};
  volatile int task_num = 0;
  std::atomic_bool valid = false;
  std::atomic_bool occupied = false;
} ParallelTask;
class ParallelThreadPool;
class ParallelWorker : public Worker {
 public:
  explicit ParallelWorker(ThreadPool *pool, size_t index) : Worker(pool, index) {
    parallel_pool_ = reinterpret_cast<ParallelThreadPool *>(pool_);
  }
  void CreateThread() override;
  bool RunLocalKernelTask() override;
  bool RunOtherPoolTask();
  void DoOtherPoolTask(ParallelTask *p_task);
  void ActivateByOtherPoolTask(ParallelTask *task = nullptr);

  ~ParallelWorker() override;

 protected:
  void WaitUntilActive() override;

 private:
  void Run();
  bool RunQueueActorTask();
  ParallelThreadPool *parallel_pool_{nullptr};
  bool wait_do_other_task_{true};
  std::mutex other_task_mutex_;
  ParallelTask *other_task_ = nullptr;
  std::condition_variable cv_other_task_;
};

class ParallelThreadPool : public ActorThreadPool {
 public:
  static ParallelThreadPool *CreateThreadPool(size_t actor_thread_num, size_t all_thread_num,
                                              const std::vector<int> &core_list, BindMode bind_mode);
  ~ParallelThreadPool() override;

  void AllActiveWorkers();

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
    size_t size = workers_.size() > tasks_size_ ? tasks_size_ : workers_.size();
    for (size_t i = 0; i < size; i++) {
      workers_[i]->Active();
      static_cast<ParallelWorker *>(workers_[i])->ActivateByOtherPoolTask(nullptr);
    }
  }

  inline bool RunTaskOnce(int start, int end);

  bool RunParallel();

  size_t tasks_size() const { return tasks_size_; }

  bool IsIdlePool();

  size_t GetThreadPoolId() { return thread_pool_id_; }

  bool SetFreePoolIdForBusyPool(ParallelWorker *free_worker, ParallelThreadPool *free_pool);

 private:
  ParallelThreadPool() {}
  int CreateParallelThreads(size_t actor_thread_num, size_t all_thread_num, const std::vector<int> &core_list);

  std::atomic_int tasks_start_ = 0;
  std::atomic_int tasks_end_ = 0;
  ParallelTask *tasks_;
  size_t tasks_size_ = 0;
  size_t thread_pool_id_ = -1;
  volatile std::atomic_bool is_busy_thread_pool_ = false;
};

class ParallelThreadPoolManager {
 public:
  static ParallelThreadPoolManager *GetInstance();

  ~ParallelThreadPoolManager();

  void AddParallelThreadPool(ParallelThreadPool *pool, std::vector<Worker *> workers);

  bool ActivateOtherPoolWorker(ParallelTask *task, std::vector<ParallelWorker *> free_workers, int index);

  ParallelThreadPool *GetFreePool(ParallelTask *task);

  void SetHasIdlePool(bool is_idle) { has_idle_pool_ = is_idle; }

  void ResetParallelThreadPoolManager(ParallelThreadPool *pool);

 private:
  ParallelThreadPoolManager() = default;

 private:
  std::unordered_map<ParallelThreadPool *, std::vector<ParallelWorker *>> pool_workers_;
  std::shared_mutex pool_manager_mutex_;
  std::atomic_bool has_idle_pool_ = true;
};

}  // namespace mindspore
#endif  // MINDSPORE_CORE_MINDRT_RUNTIME_PARALLEL_THREADPOOL_H_
