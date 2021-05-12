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

namespace mindspore {

constexpr int kDefaultSpinCount = 30000;

ThreadPool::~ThreadPool() {
  alive_ = false;
  DestructThreads();
}

void ThreadPool::DestructThreads() {
  for (auto &worker : workers_) {
    sem_post(&worker->sem);
    if (worker->thread.joinable()) {
      worker->thread.join();
    }
    sem_destroy(&worker->sem);
    delete worker;
    worker = nullptr;
  }
  THREAD_INFO("deconstruct threads success");
  workers_.clear();
}

int ThreadPool::CreateThreads(size_t thread_num) {
  std::lock_guard<std::mutex> lock(pool_mutex_);
  size_t core_num = std::thread::hardware_concurrency();
  thread_num_ = std::min(thread_num, core_num);
  if (thread_num_ <= 0) {
    return THREAD_ERROR;
  }
  for (size_t i = 0; i < thread_num_; ++i) {
    Worker *worker = new (std::nothrow) Worker();
    THREAD_ERROR_IF_NULL(worker);
    worker->type = i < inter_thread_num_ ? kActorThread : kKernelThread;
    worker->thread = std::thread(&ThreadPool::ThreadAsyncRun, this, i);
    sem_init(&worker->sem, 0, 0);
    workers_.push_back(worker);
    THREAD_INFO("create thread[%zu] success", i);
  }
  start_cond_.notify_all();
  return THREAD_OK;
}

void ThreadPool::KernelThreadRun(Worker *worker) const {
  if (sem_trywait(&worker->sem) == THREAD_OK) {
    Task *task = worker->task;
    if (task == nullptr) {
      return;
    }
    task->status = task->func(task->content, ++task->task_id);
    ++task->finished;
    worker->task = nullptr;
    worker->idle = true;
  } else {
    std::this_thread::yield();
    worker->spin++;
    if (worker->spin >= kDefaultSpinCount) {
      worker->spin = 0;
      sem_wait(&worker->sem);
      sem_post(&worker->sem);
    }
  }
}

void ThreadPool::ThreadAsyncRun(size_t thread_id) {
  {
    std::unique_lock<std::mutex> lock(pool_mutex_);
    start_cond_.wait(lock, [this]() { return workers_.size() == thread_num_; });
  }
  Worker *worker = workers_[thread_id];
  THREAD_RETURN_IF_NULL(worker);
  while (alive_) {
    KernelThreadRun(worker);
  }
}

int ThreadPool::ParallelLaunch(const Func &func, Contend contend, int task_num) {
  // distribute tasks to the KernelThread and the idle ActorThread,
  // if the task num is greater than the KernelThread num
  int task_id = 0;
  Task *task = new (std::nothrow) Task(func, contend, 0, 0);
  THREAD_ERROR_IF_NULL(task);
  while (task_id < task_num - 1) {
    Worker *worker = FindIdleWorker();
    if (worker == nullptr) {
      continue;
    }
    worker->task = task;
    worker->idle = false;
    sem_post(&worker->sem);
    task_id++;
  }
  int ret = task->func(task->content, 0);
  if (ret != THREAD_OK) {
    return THREAD_ERROR;
  }
  ++task->finished;
  // synchronization
  // wait until the finished is equal to task_num
  while (task->finished != task_num) {
    std::this_thread::yield();
  }
  delete task;
  return THREAD_OK;
}

Worker *ThreadPool::FindIdleWorker() const {
  for (int i = inter_thread_num_; i < thread_num_; ++i) {
    auto worker = workers_[i];
    if (worker->idle && worker->task == nullptr) {
      return worker;
    }
  }
  return nullptr;
}

int ThreadPool::SetCpuAffinity(BindMode bind_mode) {
  if (workers_.empty()) {
    return THREAD_ERROR;
  }
  return CoreAffinity::GetInstance()->BindThreads(workers_, bind_mode);
}

int ThreadPool::SetCpuAffinity(const std::vector<int> &core_list) {
  if (workers_.empty()) {
    return THREAD_ERROR;
  }
  return CoreAffinity::GetInstance()->BindThreads(workers_, core_list);
}

ThreadPool *ThreadPool::CreateThreadPool(size_t thread_num, BindMode bind_mode) {
  ThreadPool *pool = new (std::nothrow) ThreadPool();
  if (pool == nullptr) {
    return nullptr;
  }
  int ret = pool->CreateThreads(thread_num);
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  ret = CoreAffinity::GetInstance()->InitBindCoreId(thread_num, bind_mode);
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  return pool;
}
}  // namespace mindspore
