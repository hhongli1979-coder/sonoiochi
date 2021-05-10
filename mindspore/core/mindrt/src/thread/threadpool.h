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

#ifndef MINDSPORE_CORE_MINDRT_RUNTIME_THREADPOOL_H_
#define MINDSPORE_CORE_MINDRT_RUNTIME_THREADPOOL_H_

#include <semaphore.h>
#include <vector>
#include <memory>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <new>

#define ENABLE_ACTOR
#ifdef ENABLE_ACTOR
#include <queue>
#include "actor/actor.h"
#endif

namespace mindspore {

#define THREAD_POOL_DEBUG
#ifdef THREAD_POOL_DEBUG
#include <stdio.h>
#define THREAD_INFO(content, args...) \
  { printf("[INFO] %s|%d: " #content "\r\n", __func__, __LINE__, ##args); }
#define THREAD_ERROR(content, args...) \
  { printf("[ERROR] %s|%d: " #content "\r\n", __func__, __LINE__, ##args); }
#else
#define THREAD_INFO(content, args...)
#define THREAD_ERROR(content, args...)
#endif

typedef struct ThreadPoolConfig {
  size_t actor_thread_num_{0};
  size_t kernel_thread_num_{0};
} ThreadPoolConfig;

enum ThreadRet { THREAD_OK = 0, THREAD_ERROR = 1 };
enum ThreadType { kActorThread = 0, kKernelThread = 1 };

enum BindMode {
  Power_NoBind = 0,  // free schedule
  Power_Middle = 1,
  Power_Higher = 2,
};

using Func = int (*)(void *arg, int);
using Contend = void *;

typedef struct Task {
  Task(Func f, Contend c, int id) : func(f), content(c), task_id(id) {}
  Func func;
  Contend content;
  size_t task_id;
  int status{0};  // return status, RET_OK
} Task;

typedef struct Worker {
  std::thread thread;
  std::atomic_int type{kActorThread};
  std::atomic_bool idle{true};

  std::mutex mutex;
  std::condition_variable cond;
  Task *task{nullptr};
} Worker;

class ThreadPool {
 public:
  explicit ThreadPool(size_t actor_thread_num, size_t kernel_thread_num);
  virtual ~ThreadPool();

  // set bind mode of each thread
  int SetCpuAffinity(const std::vector<int> &core_list);
  int SetCpuAffinity(BindMode bind_mode);

  size_t thread_num() const { return thread_num_; }
  size_t IdleThreadNum() const;

  int ParallelLaunch(const Func &func, Contend contend, int task_num);

#ifdef ENABLE_ACTOR
  void EnqueReadyActor(const ActorReference &actor);
#endif

 private:
  void ThreadAsyncRun(int thread_id);
  void CreateThreads();

  int FindIdleWorker() const;

  // get the specified thread through the index
  std::mutex pool_mutex_;
  std::condition_variable start_cond_;
  std::vector<Worker *> workers_;

#ifdef ENABLE_ACTOR
  std::mutex actor_mutex_;
  std::condition_variable actor_cond_var_;
  std::queue<ActorReference> actor_queue_;
#endif

  size_t thread_num_{1};
  std::atomic_bool alive_{true};
  std::atomic_bool exit_{false};

  ThreadPoolConfig config_;
};

}  // namespace mindspore

#endif  // MINDSPORE_CORE_MINDRT_RUNTIME_THREADPOOL_H_
