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

#include "mindrt/src/thread/threadpool.h"
#include <unistd.h>
#include <algorithm>
#include "mindrt/src/thread/core_affinity.h"

#if __GLIBC__ == 2 && __GLIBC_MINOR__ < 30
#include <sys/syscall.h>
#define gettid() syscall(SYS_gettid)
#endif

namespace mindspore {

#define THREAD_ERROR_IF_NULL(ptr) \
  do {                            \
    if ((ptr) == nullptr) {       \
      return THREAD_ERROR;        \
    }                             \
  } while (0)

#define THREAD_RETURN_IF_NULL(ptr) \
  do {                             \
    if ((ptr) == nullptr) {        \
      return;                      \
    }                              \
  } while (0)

constexpr int kInValidIndex = -1;

ThreadPool::~ThreadPool() {
  THREAD_INFO("deconstruct ThreadPool");
  {
    std::unique_lock<std::mutex> lock(actor_mutex_);
    actor_cond_var_.wait(lock, [this]() { return actor_queue_.empty(); });
    THREAD_INFO("actor queue is empty");
  }
  int id = 0;
  printf("=========%d\n", id);
  exit_ = true;
  alive_ = false;
  actor_cond_var_.notify_all();
  THREAD_INFO("join threads...");
  for (auto &worker : workers_) {
    sem_post(&worker->sem);
    // worker->cond.notify_all();
    THREAD_INFO("thread[%d] join wait...", id);
    if (worker->thread.joinable()) {
      THREAD_INFO("thread[%d] join wait_______", id);
      worker->thread.join();
      THREAD_INFO("thread[%d] join", id++);
    }
    sem_destroy(&worker->sem);
    delete worker;
    worker = nullptr;
  }
  THREAD_INFO("deconstruct ThreadPool success");
  workers_.clear();
}

ThreadPool::ThreadPool(size_t actor_thread_num, size_t kernel_thread_num) {
  // verify the validity of thread num
  config_ = {actor_thread_num, kernel_thread_num};
  size_t config_num = actor_thread_num * kernel_thread_num;
  size_t core_num = std::thread::hardware_concurrency();
  thread_num_ = std::min(config_num, core_num);
  CreateThreads();
}

void ThreadPool::CreateThreads() {
  std::lock_guard<std::mutex> lock(pool_mutex_);
  for (size_t i = 0; i < thread_num_; ++i) {
    Worker *worker = new (std::nothrow) Worker();
    THREAD_RETURN_IF_NULL(worker);
    worker->type = i < config_.actor_thread_num_ ? kActorThread : kKernelThread;
    worker->thread = std::thread(&ThreadPool::ThreadAsyncRun, this, i);
    sem_init(&worker->sem, 0, 0);
    workers_.push_back(worker);
    THREAD_INFO("create thread[%lu] success", i);
  }
  start_cond_.notify_all();
}

void ThreadPool::ThreadAsyncRun(int thread_id) {
  {
    std::unique_lock<std::mutex> lock(pool_mutex_);
    start_cond_.wait(lock, [this]() { return workers_.size() == thread_num_; });
  }
  Worker *worker = workers_[thread_id];
  while (alive_) {
    THREAD_INFO("thread[%d] running", thread_id);
    if (worker->type == kKernelThread) {
      //      // try unlock mutex early
      //      std::unique_lock<std::mutex> lock(worker->mutex);
      //      THREAD_INFO("thread[%d] wait condition...", thread_id);
      //      worker->cond.wait(lock, [&]() { return worker->task || exit_; });
      //      THREAD_INFO("thread[%d] wait end", thread_id);
      //      if (exit_) {
      //        THREAD_INFO("exit kernel thread[%d]", gettid());
      //        return;
      //      }
      if (sem_trywait(&worker->sem)) {
        continue;
      }
      // sem_wait(&worker->sem);
      Task *task = worker->task;
      task->status = task->func(task->content, task->task_id);
      THREAD_INFO("thread[%d][%d] run task success", thread_id, gettid());
      worker->task = nullptr;
      worker->idle = true;
#ifdef ENABLE_ACTOR
    } else if (worker->type == kActorThread) {
      THREAD_INFO("thread[%d] try lock actor...", thread_id);
      std::unique_lock<std::mutex> lock(actor_mutex_);
      THREAD_INFO("thread[%d] wait actor...", thread_id);
      actor_cond_var_.wait(lock, [&]() { return !actor_queue_.empty() || exit_; });
      if (exit_) {
        THREAD_INFO("exit actor thread[%d]", gettid());
        return;
      }
      auto actor = actor_queue_.front();
      actor_queue_.pop();
      THREAD_INFO("run actor[%d] task...", gettid());
      // update return status from async future
      actor->Run();
      THREAD_INFO("thread[%d][%d] run actor success", thread_id, gettid());
      actor_cond_var_.notify_one();
#endif
    }
  }
}

int ThreadPool::ParallelLaunch(const Func &func, Contend contend, int task_num) {
  THREAD_INFO("parallel launch");
  // distribute tasks to the KernelThread and the idle ActorThread,
  // if the task num is greater than the KernelThread num
  if (task_num > thread_num_) {
    THREAD_ERROR("distribute tasks failed");
    return THREAD_ERROR;
  }
  int task_id = 0;
  std::vector<int> assigned;
  while (task_id < task_num - 1) {
    int thread_id = FindIdleWorker();
    if (thread_id == kInValidIndex) {
      continue;
    }
    assigned.push_back(thread_id);
    THREAD_INFO("assign task to thread[%d]", thread_id);
    auto worker = workers_[thread_id];
    // std::lock_guard<std::mutex> lock(worker->mutex);
    worker->task = new (std::nothrow) Task(func, contend, task_id);
    THREAD_ERROR_IF_NULL(worker->task);
    worker->idle = false;
    // worker->cond.notify_all();
    sem_post(&worker->sem);
    task_id++;
  }
  func(contend, task_num - 1);
  // synchronization
  for (const int thread_id : assigned) {
    auto worker = workers_[thread_id];
    while (!worker->idle) {
      std::this_thread::yield();
    }
    THREAD_INFO("thread[%d] end", thread_id);
  }
  return THREAD_OK;
}

void ThreadPool::EnqueReadyActor(const ActorReference &actor) {
  {
    std::lock_guard<std::mutex> lock(actor_mutex_);
    actor_queue_.push(actor);
    THREAD_INFO("enqueue success");
  }
  actor_cond_var_.notify_one();
  THREAD_INFO("notify one enqueue success");
}

int ThreadPool::FindIdleWorker() const {
  for (int i = config_.actor_thread_num_; i < thread_num_; ++i) {
    auto worker = workers_[i];
    if (worker->idle && worker->task == nullptr) {
      return i;
    }
  }
  return kInValidIndex;
}

size_t ThreadPool::IdleThreadNum() const {
  size_t num = 0;
  // find thread which status is idle
  return num;
}

int ThreadPool::SetCpuAffinity(BindMode bind_mode) {
  return CoreAffinity::GetInstance()->BindThreads(workers_, bind_mode);
}

int ThreadPool::SetCpuAffinity(const std::vector<int> &core_list) {
  return CoreAffinity::GetInstance()->BindThreads(workers_, core_list);
}
}  // namespace mindspore
