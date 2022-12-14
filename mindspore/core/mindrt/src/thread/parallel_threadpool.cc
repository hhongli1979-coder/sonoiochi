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

void ParallelWorker::CreateThread() {
  if (worker_id_ < parallel_pool_->tasks_size()) {
    thread_ = std::thread(&ParallelWorker::RunAsyncTask, this);
  } else {
    thread_ = std::thread(&ParallelWorker::RunLocalKernel, this);
  }
}

void ParallelWorker::RunAsyncTask() {
  if (!core_list_.empty()) {
    SetAffinity();
  }
#if !defined(__APPLE__) && !defined(SUPPORT_MSVC)
  (void)pthread_setname_np(pthread_self(), ("ParallelThread_" + std::to_string(worker_id_)).c_str());
#endif
#ifdef PLATFORM_86
  // Some CPU kernels need set the flush zero mode to improve performance.
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
  std::vector<ParallelBase *> tmp_tasks;
  tmp_tasks.reserve(500);
  while (alive_) {
    if (parallel_pool_->RunAsyncTask(&tmp_tasks) || RunLocalKernelTask() || RunQueueActorTask()) {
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

void ParallelWorker::RunLocalKernel() {
  if (!core_list_.empty()) {
    SetAffinity();
  }
#if !defined(__APPLE__) && !defined(SUPPORT_MSVC)
  (void)pthread_setname_np(pthread_self(), ("ParallelThread_" + std::to_string(worker_id_)).c_str());
#endif
#ifdef PLATFORM_86
  // Some CPU kernels need set the flush zero mode to improve performance.
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
  while (alive_) {
    if (RunLocalKernelTask()) {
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
  cond_var_.wait(_l, [&] { return active_num_ > 0 || !alive_; });
  if (active_num_ > 0) {
    active_num_--;
  }
}

bool ParallelWorker::RunLocalKernelTask() { return parallel_pool_->RunLocalParallel(); }

bool ParallelWorker::RunQueueActorTask() {
  if (worker_id_ < parallel_pool_->tasks_size()) {
    auto actor = parallel_pool_->PopActorFromQueue();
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
    if (tasks_[i].valid) {
      if (i != start) {
        tasks_start_ = i;
      }
      int finish = 0;
      p_task = &tasks_[i];
      Distributor expected_index = p_task->distributor;
      while (expected_index.started < expected_index.task_num) {
        if (p_task->distributor.compare_exchange_strong(expected_index,
                                                        {expected_index.started + 1, expected_index.task_num})) {
          p_task->status |= p_task->func(p_task->content, expected_index.started, 0, 0);
          find = true;
          expected_index = p_task->distributor;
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

bool ParallelThreadPool::RunAsyncTask(std::vector<ParallelBase *> *rec_tmp) {
  if (async_is_empty_ < 0) {
    return false;
  }
  bool ret = false;
  bool find;
  ParallelTask *p_task;
  while (1) {
    do {
      find = false;
      for (int i = 0; i < async_tasks_size_; i++) {
        if (async_tasks_[i].valid) {
          int finish = 0;
          p_task = &async_tasks_[i];
          Distributor expected_index = p_task->distributor;
          while (expected_index.started < expected_index.task_num) {
            if (p_task->distributor.compare_exchange_strong(expected_index,
                                                            {expected_index.started + 1, expected_index.task_num})) {
              p_task->status |= p_task->func(p_task->content, expected_index.started, 0, 0);
              find = true;
              expected_index = p_task->distributor;
              finish++;
            }
          }
          if (find) {
            p_task->valid = false;
            auto finish_num = p_task->finished.fetch_add(finish);
            if ((finish_num + finish) == expected_index.task_num) {
              async_tasks_[i].occupied = false;
            }
          }
        }
      }
      ret = ret || find;
    } while (find);

    rec_tmp->clear();
    {
      std::lock_guard<std::mutex> _l(async_queue_mutex_);
      rec_tmp->swap(async_queue_);
    }

    if (rec_tmp->empty()) {
      (void)--async_is_empty_;
      break;
    } else {
      AsyncParallelLaunch(rec_tmp, true);
    }
  }
  return ret;
}

bool ParallelThreadPool::RunLocalParallel() {
  bool ret = false;
  bool find;
  int max_num = static_cast<int>(tasks_size_);
  if (max_num < kActorParallelThreshold) {
    ParallelTask *p_task;
    do {
      find = false;
      for (int i = 0; i < max_num; i++) {
        if (tasks_[i].valid) {
          int finish = 0;
          p_task = &tasks_[i];
          Distributor expected_index = p_task->distributor;
          while (expected_index.started < expected_index.task_num) {
            if (p_task->distributor.compare_exchange_strong(expected_index,
                                                            {expected_index.started + 1, expected_index.task_num})) {
              p_task->status |= p_task->func(p_task->content, expected_index.started, 0, 0);
              find = true;
              expected_index = p_task->distributor;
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
      int start = tasks_start_;
      int end = tasks_end_;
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

int ParallelThreadPool::AsyncParallelLaunch(std::vector<ParallelBase *> *kernels, bool swap) {
  int count = kernels->size();
  if (count == 0) {
    return THREAD_OK;
  }

  int task_index;
  bool expected;
  do {
    task_index = async_tasks_end_.fetch_add(1);
    if (task_index >= (async_tasks_size_)) {
      task_index = 0;
      async_tasks_end_ = 0;
    }
    expected = false;
  } while (!async_tasks_[task_index].occupied.compare_exchange_strong(expected, true));

  if (swap) {
    async_tasks_queue_[task_index].clear();
    async_tasks_queue_[task_index].swap(*kernels);
    kernels = &async_tasks_queue_[task_index];
  }
  int kernel_thread_num = 2 * tasks_size_;
  int thread_num = count < kernel_thread_num ? count : kernel_thread_num;
  int once_compute_size = (count + thread_num - 1) / thread_num;
  int task_num = (count + once_compute_size - 1) / once_compute_size;

  auto func = [once_compute_size, count, kernels](void *content, int task_id, float, float) {
    int start = task_id * once_compute_size;
    int end = (start + once_compute_size) > count ? count : (start + once_compute_size);
    auto tasks_content = reinterpret_cast<AsyncTaskContent *>(content);
    std::vector<ParallelBase *> *kernel_vector = &tasks_content->tasks_content_[task_id];
    kernel_vector->clear();
    for (int i = start; i < end; ++i) {
      (*kernels)[i]->Run(kernel_vector);
    }
    {
      std::lock_guard<std::mutex> _l(*tasks_content->mutex_);
      tasks_content->async_queue_->reserve(tasks_content->async_queue_->size() + kernel_vector->size());
      std::copy(kernel_vector->begin(), kernel_vector->end(), std::back_inserter(*tasks_content->async_queue_));
    }
    return THREAD_OK;
  };

  async_tasks_[task_index].func = func;
  async_tasks_[task_index].content = &async_tasks_content_[task_index];
  async_tasks_[task_index].finished = 0;
  async_tasks_[task_index].distributor = {0, task_num};
  async_tasks_[task_index].valid.store(true);
  async_is_empty_ = tasks_size_;
  ActiveWorkers();
  return THREAD_OK;
}

int ParallelThreadPool::ParallelLaunch(const Func &func, Content content, int task_num) {
  // if single thread, run master thread
  if (task_num <= 1) {
    return SyncRunFunc(func, content, 0, task_num);
  }

  // distribute task to the KernelThread and the idle ActorThread,
  // if the task num is greater than the KernelThread num
  size_t task_index;
  bool expected;
  size_t max_task_num = tasks_size_;

  for (task_index = static_cast<size_t>(tasks_end_); task_index < max_task_num; task_index++) {
    expected = false;
    if (tasks_[task_index].occupied.compare_exchange_strong(expected, true)) {
      tasks_end_ = static_cast<int>(task_index + 1);
      break;
    }
  }
  if (task_index >= max_task_num) {
    for (task_index = 0; task_index < max_task_num; task_index++) {
      expected = false;
      if (tasks_[task_index].occupied.compare_exchange_strong(expected, true)) {
        tasks_end_ = static_cast<int>(task_index + 1);
        break;
      }
    }
    if (task_index >= max_task_num) {
      return SyncRunFunc(func, content, 0, task_num);
    }
  }

  ParallelTask *p_task = &tasks_[task_index];
  p_task->valid.store(false);
  p_task->func = func;
  p_task->content = content;
  p_task->finished = 1;
  p_task->distributor = {1, task_num};
  p_task->valid.store(true);
  ActiveWorkers();

  p_task->status |= p_task->func(p_task->content, 0, 0, 0);

  Distributor expected_index = p_task->distributor;
  while (expected_index.started < task_num) {
    if (p_task->distributor.compare_exchange_strong(expected_index, {expected_index.started + 1, task_num})) {
      p_task->status |= p_task->func(p_task->content, expected_index.started, 0, 0);
      (void)++p_task->finished;
      expected_index = p_task->distributor;
    }
  }
  p_task->valid = false;
  while (p_task->finished < task_num) {
    if (!RunLocalParallel()) {
      std::this_thread::yield();
    }
  }
  p_task->occupied = false;
  // check the return value of task
  if (p_task->status != THREAD_OK) {
    return THREAD_ERROR;
  }
  return THREAD_OK;
}

int ParallelThreadPool::CreateParallelThreads(size_t actor_thread_num, size_t all_thread_num,
                                              const std::vector<int> &core_list) {
  if (actor_thread_num == 0) {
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
  all_thread_num = all_thread_num < core_num ? all_thread_num : core_num;
  actor_thread_num_ = actor_thread_num < all_thread_num ? actor_thread_num : all_thread_num;
  size_t tasks_size = actor_thread_num;

  tasks_ = new (std::nothrow) ParallelTask[tasks_size]();
  THREAD_ERROR_IF_NULL(tasks_);

  async_tasks_size_ = tasks_size + 1;
  async_tasks_ = new (std::nothrow) ParallelTask[async_tasks_size_]();
  THREAD_ERROR_IF_NULL(async_tasks_);

  async_tasks_content_ = new (std::nothrow) AsyncTaskContent[async_tasks_size_]();
  THREAD_ERROR_IF_NULL(async_tasks_content_);
  async_queue_.reserve(500);
  async_tasks_queue_ = new (std::nothrow) std::vector<ParallelBase *>[async_tasks_size_]();
  THREAD_ERROR_IF_NULL(async_tasks_queue_);
  for (int i = 0; i < async_tasks_size_; i++) {
    async_tasks_queue_[i].reserve(500);
    async_tasks_content_[i].async_queue_ = &async_queue_;
    async_tasks_content_[i].mutex_ = &async_queue_mutex_;
    auto tmp = new (std::nothrow) std::vector<ParallelBase *>[tasks_size * 2]();
    THREAD_ERROR_IF_NULL(tmp);
    async_tasks_content_[i].tasks_content_ = tmp;
    for (size_t j = 0; j < tasks_size * 2; j++) {
      tmp[j].reserve(500);
    }
  }
  tasks_size_ = tasks_size;
  if (TaskQueuesInit(all_thread_num) != THREAD_OK) {
    return THREAD_ERROR;
  }
  return ThreadPool::CreateThreads<ParallelWorker>(all_thread_num, core_list);
}

ParallelThreadPool *ParallelThreadPool::CreateThreadPool(size_t actor_thread_num, size_t all_thread_num,
                                                         const std::vector<int> &core_list, BindMode bind_mode) {
  std::lock_guard<std::mutex> lock(create_thread_pool_muntex_);
  ParallelThreadPool *pool = new (std::nothrow) ParallelThreadPool();
  if (pool == nullptr) {
    return nullptr;
  }
  int ret = pool->InitAffinityInfo();
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  if (core_list.empty()) {
    ret = pool->CreateParallelThreads(actor_thread_num, all_thread_num,
                                      pool->affinity_->GetCoreId(all_thread_num, bind_mode));
  } else {
    ret = pool->CreateParallelThreads(actor_thread_num, all_thread_num, core_list);
  }
  if (ret != THREAD_OK) {
    delete pool;
    return nullptr;
  }
  return pool;
}
}  // namespace mindspore
