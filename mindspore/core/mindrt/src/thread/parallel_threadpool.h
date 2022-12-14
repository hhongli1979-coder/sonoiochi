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
typedef struct Distributor {
  int started = 0;
  int task_num = 0;
} Distributor;
typedef struct ParallelTask : public Task {
  ParallelTask() : Task(nullptr, nullptr) {}
  std::atomic<Distributor> distributor;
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
  ~ParallelWorker() override {
    {
      std::lock_guard<std::mutex> _l(mutex_);
      alive_ = false;
    }
    cond_var_.notify_one();
    if (thread_.joinable()) {
      thread_.join();
    }
    pool_ = nullptr;
    parallel_pool_ = nullptr;
  }

 protected:
  void WaitUntilActive() override;

 private:
  void RunLocalKernel();
  void RunAsyncTask();
  bool RunQueueActorTask();
  ParallelThreadPool *parallel_pool_{nullptr};
};
typedef struct {
  std::vector<ParallelBase *> *async_queue_;
  std::mutex *mutex_;
  std::vector<ParallelBase *> *tasks_content_;
} AsyncTaskContent;

class ParallelThreadPool : public ActorThreadPool {
 public:
  static ParallelThreadPool *CreateThreadPool(size_t actor_thread_num, size_t all_thread_num,
                                              const std::vector<int> &core_list, BindMode bind_mode);
  ~ParallelThreadPool() override {
    MS_LOG(INFO) << "free parallel thread pool.";
    // wait until actor queue is empty
    bool terminate = false;
    int count = 0;
    do {
      {
#ifdef USE_HQUEUE
        terminate = actor_queue_.Empty();
#else
        std::lock_guard<std::mutex> _l(actor_mutex_);
        terminate = actor_queue_.empty();
#endif
      }
      if (!terminate) {
        ActiveWorkers();
        std::this_thread::yield();
      }
    } while (!terminate && count++ < kMaxCount);
    MS_LOG(INFO) << "Wait for all worker to delete.";
    for (auto &worker : workers_) {
      delete worker;
      worker = nullptr;
    }
    MS_LOG(INFO) << "delete workers.";
    workers_.clear();

    if (tasks_) {
      delete[] tasks_;
      tasks_ = nullptr;
    }
    if (async_tasks_) {
      delete[] async_tasks_;
      async_tasks_ = nullptr;
    }
    if (async_tasks_content_) {
      for (int i = 0; i < async_tasks_size_; i++) {
        delete[] async_tasks_content_[i].tasks_content_;
      }
      delete[] async_tasks_content_;
      async_tasks_content_ = nullptr;
    }
    tasks_size_ = 0;
  }
  int ParallelLaunch(const Func &func, Content content, int task_num) override;
  int AsyncParallelLaunch(std::vector<ParallelBase *> *kernels, bool swap) override;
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
    int size = static_cast<int>(workers_.size()) > tasks_size_ ? tasks_size_ : workers_.size();
    for (int i = 0; i < size; i++) {
      workers_[i]->Active();
    }
  }

  inline bool RunTaskOnce(int start, int end);

  bool RunLocalParallel();
  bool RunAsyncTask(std::vector<ParallelBase *> *rec_tmp);
  size_t tasks_size() const { return tasks_size_; }

 private:
  ParallelThreadPool() {}
  int CreateParallelThreads(size_t actor_thread_num, size_t all_thread_num, const std::vector<int> &core_list);

  std::atomic_int tasks_start_ = 0;
  std::atomic_int tasks_end_ = 0;

  ParallelTask *async_tasks_;
  AsyncTaskContent *async_tasks_content_;
  std::vector<ParallelBase *> async_queue_;

  std::vector<ParallelBase *> *async_tasks_queue_;
  std::mutex async_queue_mutex_;
  std::atomic_int async_tasks_end_ = 0;
  std::atomic_int async_is_empty_ = 0;
  int async_tasks_size_ = 0;

  ParallelTask *tasks_;
  int tasks_size_ = 0;
};
}  // namespace mindspore
#endif  // MINDSPORE_CORE_MINDRT_RUNTIME_PARALLEL_THREADPOOL_H_
