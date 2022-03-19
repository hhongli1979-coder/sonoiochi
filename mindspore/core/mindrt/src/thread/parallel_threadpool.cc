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
#ifndef _MSC_VER
#include <sched.h>
#include <unistd.h>
#endif
#include "thread/parallel_threadpool.h"
#include "thread/core_affinity.h"

namespace mindspore {
constexpr int kActorParallelThreshold = 5;

void ParallelWorker::CreateThread() { thread_ = std::thread(&ParallelWorker::Run, this); }

void ParallelWorker::Run() {
  SetAffinity();
#if !defined(__APPLE__) && !defined(SUPPORT_MSVC)
  (void)pthread_setname_np(pthread_self(), ("ParallelThread_" + std::to_string(worker_id_)).c_str());
#endif
#ifdef PLATFORM_86
  // Some CPU kernels need set the flush zero mode to improve performance.
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
  while (alive_) {
    // only run either local KernelTask or PoolQueue ActorTask
    if (RunLocalKernelTask() || RunQueueActorTask()) {
      spin_count_ = 0;
    } else {
      if (++spin_count_ > max_spin_count_) {
        WaitUntilActive();
        spin_count_ = 0;
      } else {
        std::this_thread::yield();
      }
    }
  }
}

void ParallelWorker::WaitUntilActive() {
  std::unique_lock<std::mutex> _l(mutex_);
  if (alive_) {
    reinterpret_cast<ParallelThreadPool *>(pool_)->pool_cond_var_.wait(_l);
  }
}

bool ParallelWorker::RunLocalKernelTask() { return reinterpret_cast<ParallelThreadPool *>(pool_)->RunParallel(); }

bool ParallelWorker::RunQueueActorTask() {
  if (worker_id_ < pool_->actor_thread_num()) {
    auto actor = reinterpret_cast<ParallelThreadPool *>(pool_)->PopActorFromQueue();
    if (actor == nullptr) {
      return false;
    }
    actor->Run();
    return true;
  }
  return false;
}

inline bool ParallelThreadPool::RunTaskOnce(int start, int end) {
  bool find = false;
  ParallelTask *p_task;
  for (int i = start; i < end; i++) {
    if (tasks_[i]->valid) {
      if (i != start) {
        task_start_ = i;
      }
      int finish = 0;
      p_task = tasks_[i];
      int e_i = p_task->started;
      while (e_i < p_task->task_num) {
        if (p_task->started.compare_exchange_strong(e_i, e_i + 1)) {
          p_task->status |= p_task->func(p_task->content, e_i, 0, 0);
          find = true;
          e_i = p_task->started;
          finish++;
        }
      }
      if (find) {
        p_task->valid = false;
        p_task->finished += finish;
        break;
      }
    }
  }
  return find;
}

bool ParallelThreadPool::RunParallel() {
  bool ret = false, find;
  int max_num = actor_thread_num_;
  if (max_num < kActorParallelThreshold) {
    ParallelTask *p_task;
    do {
      find = false;
      for (int i = 0; i < max_num; i++) {
        if (tasks_[i]->valid) {
          int finish = 0;
          p_task = tasks_[i];
          int e_i = p_task->started;
          while (e_i < p_task->task_num) {
            if (p_task->started.compare_exchange_strong(e_i, e_i + 1)) {
              p_task->status |= p_task->func(p_task->content, e_i, 0, 0);
              find = true;
              e_i = p_task->started;
              finish++;
            }
          }
          if (find) {
            p_task->valid = false;
            p_task->finished += finish;
            break;
          }
        }
      }
      ret = ret || find;
    } while (find);
  } else {
    do {
      int start = task_start_;
      int end = task_end_;
      find = false;
      if (start < end) {
        find = RunTaskOnce(start, end);
      } else if (start != end) {
        find = RunTaskOnce(start, max_num);
        if (find == false) {
          find = RunTaskOnce(0, end);
        }
      }
      ret = ret || find;
    } while (find);
  }
  return ret;
}

int ParallelThreadPool::ParallelLaunch(const Func &func, Content content, int task_num) {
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
  size_t task_index;
  bool ex;
  size_t max_task_num = actor_thread_num_;

  for (task_index = task_end_; task_index < max_task_num; task_index++) {
    ex = false;
    if (tasks_[task_index]->get.compare_exchange_strong(ex, true)) {
      task_end_ = task_index + 1;
      break;
    }
  }
  if (task_index >= max_task_num) {
    for (task_index = 0; task_index < max_task_num; task_index++) {
      ex = false;
      if (tasks_[task_index]->get.compare_exchange_strong(ex, true)) {
        task_end_ = task_index + 1;
        break;
      }
    }
    if (task_index >= max_task_num) {
      return THREAD_ERROR;
    }
  }

  auto p_task = tasks_[task_index];
  p_task->valid.store(false);
  p_task->func = func;
  p_task->content = content;
  p_task->started = 1;
  p_task->finished = 1;
  p_task->task_num = task_num;
  p_task->valid.store(true);
  ActiveWorkers();

  p_task->status |= p_task->func(p_task->content, 0, 0, 0);

  int e_i = p_task->started;
  while (e_i < p_task->task_num) {
    if (p_task->started.compare_exchange_strong(e_i, e_i + 1)) {
      p_task->status |= p_task->func(p_task->content, e_i, 0, 0);
      (void)++p_task->finished;
      e_i = p_task->started;
    }
  }
  p_task->valid = false;
  while (p_task->finished != task_num) {
    if (!RunParallel()) {
      std::this_thread::yield();
    }
  }
  p_task->get = false;
  // check the return value of task
  if (p_task->status != THREAD_OK) {
    return THREAD_ERROR;
  }
  return THREAD_OK;
}

int ParallelThreadPool::CreateParallelThreads(size_t actor_thread_num, size_t all_thread_num,
                                              const std::vector<int> &core_list) {
  if (actor_thread_num > all_thread_num) {
    THREAD_ERROR("thread num is invalid");
    return THREAD_ERROR;
  }
  if (ActorQueueInit() != THREAD_OK) {
    return THREAD_ERROR;
  }
  if (affinity_ != nullptr) {
    affinity_->SetCoreId(core_list);
  }
  size_t core_num = std::thread::hardware_concurrency();
  THREAD_INFO("ThreadInfo, Actor: [%zu], All: [%zu], CoreNum: [%zu]", actor_thread_num, all_thread_num, core_num);
  actor_thread_num_ = actor_thread_num < core_num ? actor_thread_num : core_num;
  all_thread_num = all_thread_num < core_num ? all_thread_num : core_num;
  for (size_t i = 0; i < actor_thread_num_; ++i) {
    std::lock_guard<std::mutex> _l(pool_mutex_);
    auto task = new (std::nothrow) ParallelTask();
    THREAD_ERROR_IF_NULL(task);
    tasks_.push_back(task);
  }

  return ThreadPool::CreateThreads<ParallelWorker>(all_thread_num, core_list);
}

ParallelThreadPool *ParallelThreadPool::CreateThreadPool(size_t actor_thread_num, size_t all_thread_num,
                                                         BindMode bind_mode) {
  ParallelThreadPool *pool = new (std::nothrow) ParallelThreadPool();
  if (pool == nullptr) {
    return nullptr;
  }

  auto ret = pool->InitAffinityInfo();
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  auto core_list = pool->affinity_->GetCoreId(all_thread_num, bind_mode);

  ret = pool->CreateParallelThreads(actor_thread_num, all_thread_num, core_list);
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }

  return pool;
}

ParallelThreadPool *ParallelThreadPool::CreateThreadPool(size_t actor_thread_num, size_t all_thread_num,
                                                         const std::vector<int> &core_list) {
  ParallelThreadPool *pool = new (std::nothrow) ParallelThreadPool();
  if (pool == nullptr) {
    return nullptr;
  }
  int ret = pool->InitAffinityInfo();
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  ret = pool->CreateParallelThreads(actor_thread_num, all_thread_num, core_list);
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  return pool;
}
}  // namespace mindspore
