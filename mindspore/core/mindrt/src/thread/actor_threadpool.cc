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
#ifndef _MSC_VER
#include <sched.h>
#include <unistd.h>
#endif
#include "thread/actor_threadpool.h"
#include "thread/core_affinity.h"
#include "src/lite_mindrt.h"

namespace mindspore {
constexpr size_t MAX_READY_ACTOR_NR = 4096;
void ActorWorker::CreateThread() { thread_ = std::thread(&ActorWorker::RunWithSpin, this); }

void ActorWorker::RunWithSpin() {
  SetAffinity();
#if !defined(__APPLE__) && !defined(SUPPORT_MSVC)
  static std::atomic_int index = {0};
  (void)pthread_setname_np(pthread_self(), ("ActorThread_" + std::to_string(index++)).c_str());
#endif
#ifdef PLATFORM_86
  // Some CPU kernels need set the flush zero mode to improve performance.
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
  while (alive_) {
    // only run either local KernelTask or PoolQueue ActorTask
    if (RunLocalKernelTask() ||RunQueueActorTask()) {
      spin_count_ = 0;
    } else {
      spin_count_++;
      std::this_thread::yield();
    }
    if (spin_count_ > max_spin_count_) {
      std::unique_lock<std::mutex> _l(mutex_);
      pool_->cond_var_.wait(_l);
      spin_count_ = 1;
    }
  }
}

bool ActorWorker::RunLocalKernelTask() {
  bool ret=false;
  auto p_task = pool_->tasks_[pool_->last_task_num_];
  if(p_task->vaild) {
    int e_i = p_task->started;
    while(e_i < p_task->task_num) {
      int set_i = e_i + 1;
      if (p_task->started.compare_exchange_strong(e_i, set_i)) {
        p_task->status |= p_task->func(p_task->content, set_i - 1, 0, 0);
        (void)++p_task->finished;
        ret = true;
      }
      e_i = p_task->started;
    }
  }
  if(!ret){
    auto task_arr = pool_->tasks_;
    for(size_t i=0; i<max_worker_num_;i++){
      if(task_arr[i]->vaild) {
        pool_->last_task_num_ = i;
        p_task = task_arr[i];
        int e_i = p_task->started;
        while(e_i < p_task->task_num) {
          int set_i = e_i + 1;
          if (p_task->started.compare_exchange_strong(e_i, set_i)) {
            p_task->status |= p_task->func(p_task->content, set_i - 1, 0, 0);
            (void)++p_task->finished;
            ret = true;
          }
          e_i = p_task->started;
        }
      }
    }
  }

  return ret;
}

bool ActorWorker::RunQueueActorTask() {
  if (pool_ == nullptr) {
    return false;
  }

  auto actor = reinterpret_cast<ActorThreadPool *>(pool_)->PopActorFromQueue();
  if (actor == nullptr) {
    return false;
  }
  actor->Run();
  return true;
}

bool ActorWorker::ActorActive() {
  if (status_ != kThreadIdle) {
    return false;
  }
  {
    std::lock_guard<std::mutex> _l(mutex_);
    active_num_++;
    status_ = kThreadBusy;
  }
  cond_var_.notify_one();
  return true;
}

ActorThreadPool::~ActorThreadPool() {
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
      for (auto &worker : workers_) {
        worker->Active();
      }
      std::this_thread::yield();
    }
  } while (!terminate && count++ < kMaxCount);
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
#ifdef USE_HQUEUE
  actor_queue_.Clean();
#endif
}

ActorBase *ActorThreadPool::PopActorFromQueue() {
#ifdef USE_HQUEUE
  return actor_queue_.Dequeue();
#else
  std::lock_guard<std::mutex> _l(actor_mutex_);
  if (actor_queue_.empty()) {
    return nullptr;
  }
  auto actor = actor_queue_.front();
  actor_queue_.pop();
  return actor;
#endif
}

void ActorThreadPool::PushActorToQueue(ActorBase *actor) {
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
  // active one idle actor thread if exist
  cond_var_.notify_all();
}

int ActorThreadPool::ParallelLaunch(const Func &func, Content content, int task_num) {
  // if single thread, run master thread
  if (task_num <= 1) {
    for (int i = 0; i < task_num; ++i) {
      int ret = func(content, i, 0, 1);
      if (ret != 0) {
        return ret;
      }
    }
    return THREAD_OK;
  }

  // distribute task to the KernelThread and the idle ActorThread,
  // if the task num is greater than the KernelThread num
  ActorWorker *curr = reinterpret_cast<ActorWorker *>(CurrentWorker());
  if(curr==nullptr){
    printf("\n\nerr : get curr worker.");
    return THREAD_ERROR;
  }
  auto p_task = tasks_[curr->worker_id_];
  p_task->vaild = false;
  p_task->func=func;
  p_task->content=content;
  p_task->task_num=0;
  p_task->started=1;
  p_task->finished =1;
  p_task->task_num=task_num;
  p_task->vaild = true;
  last_task_num_ = curr->worker_id_;
  cond_var_.notify_all();

  //DistributeTask(&task, task_num, curr);
  // synchronization
  // wait until the finished is equal to task_num
  p_task->status |= p_task->func(p_task->content, 0, 0, 0);

  int e_i = p_task->started;
  while(e_i < p_task->task_num) {
    int set_i = e_i + 1;
    if (p_task->started.compare_exchange_strong(e_i, set_i)) {
      p_task->status |= p_task->func(p_task->content, set_i - 1, 0, 0);
      (void)++p_task->finished;
    }
    e_i = p_task->started;
  }
  p_task->vaild=false;
  while (p_task->finished != task_num) {
    if (curr->RunLocalKernelTask() == false) {//待测试一次返回
      std::this_thread::yield();
      //待测试睡眠
    }
  }

  // check the return value of task
  if (p_task->status != THREAD_OK) {
    return THREAD_ERROR;
  }
  return THREAD_OK;
}

int ActorThreadPool::CreateThreads(size_t actor_thread_num, size_t all_thread_num, const std::vector<int> &core_list) {
#ifdef USE_HQUEUE
  if (actor_queue_.Init(MAX_READY_ACTOR_NR) != true) {
    THREAD_ERROR("init actor queue failed.");
    return THREAD_ERROR;
  }
#endif
  if (affinity_ != nullptr) {
    affinity_->SetCoreId(core_list);
  }
  max_worker_num_ = actor_thread_num_ = all_thread_num;
  for (size_t i = 0; i < actor_thread_num_; ++i) {
    std::lock_guard<std::mutex> _l(pool_mutex_);
    auto task = new (std::nothrow)Task(nullptr, nullptr);
    THREAD_ERROR_IF_NULL(task);
    task->task_id = i;
    tasks_.push_back(task);
  }
  for (size_t i = 0; i < actor_thread_num_; ++i) {
    std::lock_guard<std::mutex> _l(pool_mutex_);
    auto worker = new (std::nothrow) ActorWorker(this, i);
    THREAD_ERROR_IF_NULL(worker);
    worker->max_worker_num_=all_thread_num;
    worker->InitWorkerMask(core_list, workers_.size());
    worker->CreateThread();
    workers_.push_back(worker);
    THREAD_INFO("create actor thread[%zu]", i);
  }
  return THREAD_OK;
}

ActorThreadPool *ActorThreadPool::CreateThreadPool(size_t actor_thread_num, size_t all_thread_num, BindMode bind_mode) {
  ActorThreadPool *pool = new (std::nothrow) ActorThreadPool();
  if (pool == nullptr) {
    return nullptr;
  }

  auto ret = pool->InitAffinityInfo();
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  auto core_list = pool->affinity_->GetCoreId(all_thread_num, bind_mode);

  ret = pool->CreateThreads(actor_thread_num, all_thread_num, core_list);
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }

  return pool;
}

ActorThreadPool *ActorThreadPool::CreateThreadPool(size_t actor_thread_num, size_t all_thread_num,
                                                   const std::vector<int> &core_list) {
  ActorThreadPool *pool = new (std::nothrow) ActorThreadPool();
  if (pool == nullptr) {
    return nullptr;
  }
  int ret = pool->InitAffinityInfo();
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  ret = pool->CreateThreads(actor_thread_num, all_thread_num, core_list);
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }

  return pool;
}

ActorThreadPool *ActorThreadPool::CreateThreadPool(size_t thread_num) {
  ActorThreadPool *pool = new (std::nothrow) ActorThreadPool();
  if (pool == nullptr) {
    return nullptr;
  }
  int ret = pool->CreateThreads(thread_num, thread_num, {});
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  return pool;
}
}  // namespace mindspore
