/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef PREDICT_SRC_RUNTIME_THREAD_POOL_H_
#define PREDICT_SRC_RUNTIME_THREAD_POOL_H_

#include <pthread.h>
#include "common_c/ms_atomic.h"
#include "csrc/runtime/runtime_api.h"
#include "ms_collection.h"

namespace mindspore {
namespace predict_c {
#ifndef CPU_SET
const int CPU_SETSIZE = 1024;
#define __NCPUBITS (8 * sizeof(uint64_t))
typedef struct {
  uint64_t __bits[CPU_SETSIZE / __NCPUBITS];
} cpu_set_t;

#define CPU_SET_LOCAL(cpu, cpusetp) ((cpusetp)->__bits[(cpu) / __NCPUBITS] |= (1UL << ((cpu) % __NCPUBITS)))
#endif

constexpr int kSingleThreadMaxTask = 2;
using TvmEnv = TVMParallelGroupEnv;
typedef  int(*WorkFun)(int, TvmEnv *, void *);
using TaskParam = struct Param {
  void *cdata = nullptr;
  TvmEnv *tvmParam = nullptr;
};
using ThreadPoolTask = struct {
  WorkFun func = nullptr;
  TaskParam param;
};
enum AffinityMode : int { BIG_CORE = 1, MID_CORE = -1, NO_BIND = 0 };
const uint32_t MAX_CORE_NUM = 128;

struct LiteQueue {
  LiteQueue() = default;
  ~LiteQueue() = default;
  bool Enqueue(ThreadPoolTask *task);
  bool Dequeue(ThreadPoolTask **out);

  size_t taskSize = {0};
  ms_atomic_int head = MS_ATOMIC_VAL_INIT(0);
  ms_atomic_int tail = MS_ATOMIC_VAL_INIT(0);
  ThreadPoolTask *buffer[kSingleThreadMaxTask]{};
};

struct LiteThreadBind {
  LiteThreadBind() = default;
  ~LiteThreadBind() = default;
  void InitSortedCpuId();
  bool Bind(bool ifBind, int numThreads, bool master);
  bool BindMasterThread(bool bindFlag, int mode);
  bool BindThreads(bool bindFlag);
  bool SetCPUBind(pthread_t threadId, cpu_set_t *cpuSet);

  AffinityMode bindModel = MID_CORE;
  int bigCore = 0;
  int midCore = 0;

  pthread_t threads[MAX_CORE_NUM];
  int numThreads = 0;
  unsigned int sortedCpuIds[MAX_CORE_NUM];
  int numSortedCpuIds = 0;
};

struct ThreadPool {
  ThreadPool();
  virtual ~ThreadPool();
  static ThreadPool *GetInstance();
  bool LaunchWork(WorkFun worker, void *cdata, int numTask);
  void ConfigThreadPool(int mode, int numThreads);
  void ConfigMaxThreadNum(unsigned int num);
  bool BindAllThreads(bool ifBind, int mode, bool master = true);
  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;

  bool SetThreadPool();
  void AddNewThread(int newNums);
  bool SetThreadCpuBind(bool ifBind, int mode, bool master);
  bool AddTask(WorkFun worker, void *cdata, int numTask);
  bool DistributeTask(ThreadPoolTask *task);
  void AddRunThread(int num);
  void SubRunThread(int num);
  bool CheckResult();

  pthread_mutex_t poolMutex = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_t queueLock = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t queueReady = PTHREAD_COND_INITIALIZER;
  bool exitRun = false;

  int curThreadNums = 1;
  int curThreadRunNums = 1;
  int configThreadNums = 1;
  int configBindMode = -1;

  struct ThreadEntry {
    bool active = false;
    pthread_t id = -1;
    LiteQueue* que = nullptr;
    ThreadPool* pool = nullptr;
    int index = -1;
  };
  ThreadEntry entries[MAX_CORE_NUM];
  int numEntries = 0;
  LiteThreadBind threadBind;
};

}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_RUNTIME_THREAD_POOL_H_
