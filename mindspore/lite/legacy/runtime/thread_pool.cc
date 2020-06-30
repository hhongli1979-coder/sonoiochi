/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "csrc/runtime/thread_pool.h"
#include "common_c/mslog.h"
#include <pthread.h>

#ifdef MS_COMPILE_IOS
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/machine.h>
#endif  // MS_COMPILE_IOS

#ifdef MS_USE_ARM
#include <stdatomic.h>
#else
#include <atomic>
using namespace std;
#endif

namespace mindspore {
namespace predict_c {
constexpr int kDefaultBigCount = 2;
constexpr int kDefaultMidCount = 2;
constexpr int kSmallCpuNum = 4;
constexpr int kBigMidCpuNum = 4;
constexpr int kDefaultThreadNum = 1;
constexpr uint32_t KDefaultSpinCount = 300000;
static unsigned int kDefaultMaxThreadNums = 8;
static unsigned int localMaxThreadNums = 1;


bool LiteQueue::Enqueue(ThreadPoolTask *task) {
  const int tailIndex = ms_atomic_load_explicit(&tail, memory_order_relaxed);
  // queue full
  auto next = (tailIndex + 1) % kSingleThreadMaxTask;

  if (next == ms_atomic_load_explicit(&head, memory_order_acquire)) {
    return false;
  }
  buffer[tailIndex] = task;
  ms_atomic_store_explicit(&tail, next, memory_order_release);
  taskSize += 1;
  return true;
}

bool LiteQueue::Dequeue(ThreadPoolTask **out) {
  if (taskSize == 0) {
    return false;
  }
  // queue empty

  const int headIndex = ms_atomic_load_explicit(&head, memory_order_relaxed);
  if (headIndex == ms_atomic_load_explicit(&tail, memory_order_acquire)) {
    return false;
  }
  *out = buffer[headIndex];
  ms_atomic_store_explicit(&head, (headIndex + 1) % kSingleThreadMaxTask, memory_order_release);
  return true;
}

bool LiteThreadBind::Bind(bool ifBind, int numThreads, bool master) {
  if (master) {
    if (!BindMasterThread(ifBind, bindModel)) {
      MS_LOGE("bind msater thread failed");
      return false;
    }
    MS_LOGD("bind master thread successful");
  }
  if (numThreads > numSortedCpuIds) {
    MS_LOGE("thread num %d is larger than cores %d in the system", numThreads, numSortedCpuIds);
    return true;
  }

  if (!BindThreads(ifBind)) {
    MS_LOGE("action %d thread failed", ifBind);
    return false;
  }
  MS_LOGD("action %d thread successful", ifBind);
  return true;
}

static int GetCoreNum() {
  return sysconf(_SC_NPROCESSORS_ONLN);
};

void LiteThreadBind::InitSortedCpuId() {
  // mate10(970)|p20(970): 4big, 4small
  // mate20(980)|p30(980)|mate30(990): 2big, 2mid, 4small
  // note: p30's core 7 not allowed to be bind
#ifdef MS_COMPILE_IOS
  size_t len = sizeof(numCores);
  sysctlbyname("hw.ncpu", &numCores, &len, NULL, 0);
  numCores = numCores > 1 ? numCores : 1;
#else
  int numCores = GetCoreNum();
#endif  // MS_COMPILE_IOS
  if (numCores < kBigMidCpuNum) {
    bigCore = 0;
    midCore = numCores;
  } else {
    bigCore = kDefaultBigCount;
    midCore = kDefaultMidCount;
  }

  for (int i = 0; i < numCores; i++) {
    sortedCpuIds[i] = numCores - 1 - i;
  }
  numSortedCpuIds = numCores;

  if (numCores > kSmallCpuNum) {
    numSortedCpuIds = bigCore + midCore;
  }
}

bool LiteThreadBind::BindMasterThread(bool bindFlag, int mode) {
  cpu_set_t cpuSet;
#ifndef CPU_SET
  (void)memset(&cpuSet, 0, sizeof(cpu_set_t));
#else
  CPU_ZERO(&cpuSet);
#endif

  if (bindFlag) {
    size_t cpuIndex;
    if (mode == MID_CORE) {
      cpuIndex = numSortedCpuIds - 1;
    } else {
      cpuIndex = 0;
    }
#ifndef CPU_SET
    CPU_SET_LOCAL(sortedCpuIds[cpuIndex], &cpuSet);
#else
    CPU_SET(sortedCpuIds[cpuIndex], &cpuSet);
#endif
  } else {
    for (int i = 0; i < numSortedCpuIds; i++) {
#ifndef CPU_SET
      CPU_SET_LOCAL(sortedCpuIds[i], &cpuSet);
#else
      CPU_SET(sortedCpuIds[i], &cpuSet);
#endif
    }
  }

  if (!SetCPUBind(pthread_self(), &cpuSet)) {
    MS_LOGE("do master bind failed. mode: %d", mode);
    return false;
  }
  return true;
}

bool LiteThreadBind::BindThreads(bool bindFlag) {
  if (bindFlag && bindModel != NO_BIND) {
    size_t bindNums = MIN(numSortedCpuIds, numThreads);
    cpu_set_t cpuSet;
    size_t coreIndex;
    for (size_t i = 0; i < bindNums; ++i) {
#ifndef CPU_SET
      (void)memset(&cpuSet, 0, sizeof(cpu_set_t));
#else
      CPU_ZERO(&cpuSet);
#endif
      if (bindModel == MID_CORE) {
        coreIndex = numSortedCpuIds - 2 - i;
      } else {
        coreIndex = i + 1;
      }
#ifndef CPU_SET
      CPU_SET_LOCAL(sortedCpuIds[coreIndex], &cpuSet);
#else
      CPU_SET(sortedCpuIds[coreIndex], &cpuSet);
#endif
      if (!SetCPUBind(threads[i], &cpuSet)) {
        MS_LOGE("do SetCPUBind failed");
        return false;
      }
    }
  } else {
    // unbind
    cpu_set_t cpuSet;
#ifndef CPU_SET
    (void)memset(&cpuSet, 0, sizeof(cpu_set_t));
#else
    CPU_ZERO(&cpuSet);
#endif
    for (auto coreId : sortedCpuIds) {
#ifndef CPU_SET
      CPU_SET_LOCAL(coreId, &cpuSet);
#else
      CPU_SET(coreId, &cpuSet);
#endif
    }
    for (size_t i = 0; i < numThreads; ++i) {
      if (!SetCPUBind(threads[i], &cpuSet)) {
        MS_LOGE("do SetCPUBind failed");
        return false;
      }
    }
  }
  return true;
}

bool LiteThreadBind::SetCPUBind(pthread_t threadId, cpu_set_t *cpuSet) {
#if defined(__ANDROID__)
#if __ANDROID_API__ >= 21
  int ret = sched_setaffinity(pthread_gettid_np(threadId), sizeof(cpu_set_t), cpuSet);
  if (ret != 0) {
    MS_LOGE("bind thread %ld to cpu failed.ERROR %d", threadId, ret);
  }
#endif
#else
#ifdef __APPLE__
  MS_LOGE("not bind thread to apple's cpu.");
  return false;
#else
  int ret = pthread_setaffinity_np(threadId, sizeof(cpuSet), cpuSet);
  if (ret != 0) {
    MS_LOGE("bind thread %ld to cpu failed.ERROR %d", threadId, ret);
    return false;
  }
#endif  //__APPLE__
#endif
  return true;
}

bool ThreadPool::SetThreadPool() {
  LockGuard Lock(&poolMutex);
  if (configThreadNums <= 0) {
    MS_LOGW("numThreads %d, must be greater than 0", configThreadNums);
    configThreadNums = curThreadRunNums;
  }
  if (localMaxThreadNums <= 0) {
    localMaxThreadNums = 1;
  } else if (localMaxThreadNums > kDefaultMaxThreadNums) {
    localMaxThreadNums = kDefaultMaxThreadNums;
  }
  if (configThreadNums > kDefaultMaxThreadNums) {
    configThreadNums = kDefaultMaxThreadNums;
  }
  int addNum = 0;
  if (configThreadNums > kDefaultMaxThreadNums) {
    addNum = configThreadNums - curThreadRunNums;
  } else if (localMaxThreadNums > curThreadNums) {
    addNum = localMaxThreadNums - curThreadNums;
  }
  AddNewThread(addNum);
  if (curThreadRunNums > localMaxThreadNums) {
    SubRunThread(localMaxThreadNums);
  } else {
    AddRunThread(localMaxThreadNums);
  }
  MS_LOGD("configThreadNums=%d, curThreadNums=%d, curThreadRunNums =%d, localMaxThreadNums=%d", configThreadNums,
          curThreadNums, curThreadRunNums, localMaxThreadNums);
  return true;
}

void *ThreadRun(void *data) {
  ThreadPool::ThreadEntry* ent = (ThreadPool::ThreadEntry*)data;
  ThreadPoolTask *task = nullptr;
  uint32_t spin_count = 0;
  while (ent->pool->exitRun) {
    while (ent->active) {
      if (ent->que->Dequeue(&task)) {

        for (int i = ent->index + 1; i < task->param.tvmParam->num_task; i += ent->pool->curThreadRunNums) {
          task->func(i, task->param.tvmParam, task->param.cdata);
        }

        ent->que->taskSize -= 1;
        spin_count = 0;
      } else {
        ++spin_count;
      }
      if (spin_count == KDefaultSpinCount) {
        ent->active = false;
        ent->pool->curThreadRunNums--;
        spin_count = 0;
        break;
      }

    }
    pthread_mutex_lock(&ent->pool->queueLock);
    pthread_cond_wait(&ent->pool->queueReady, &ent->pool->queueLock);
    pthread_mutex_unlock(&ent->pool->queueLock);
  }

  return (void*)0;
}  // namespace predict_c

void ThreadPool::AddNewThread(int newNums) {
  for (int i = curThreadNums - 1, j = 0; j < newNums; ++i, ++j) {
    ThreadEntry* entry = &entries[numEntries];
    entry->active = new ms_atomic_bool();
    entry->active = true;
    entry->que = new LiteQueue();
    entry->index = i;
    entry->pool = this;
    pthread_create(&entry->id, NULL, ThreadRun, entry);
    numEntries++;
  }
  curThreadNums += newNums;
  curThreadRunNums += newNums;
  MS_LOGD("add %d thread", newNums);
}

bool ThreadPool::SetThreadCpuBind(bool ifBind, int mode, bool master) {
  if (curThreadRunNums <= 0) {
    MS_LOGE("no threads need to be bind, totalThreadNum : %d", curThreadRunNums);
    return false;
  }
  threadBind.InitSortedCpuId();
  threadBind.numThreads = 0;
  threadBind.bindModel = static_cast<AffinityMode>(mode);
  if (!threadBind.Bind(ifBind, curThreadRunNums, master)) {
    MS_LOGE("bind failed");
    return false;
  }
  return true;
}

bool ThreadPool::AddTask(WorkFun worker, void *cdata, int numTask) {
  if (numTask <= 0) {
    numTask = curThreadRunNums;
  }
  TvmEnv env{};
  env.num_task = numTask;

  // single task, run master thread
  if (curThreadRunNums <= 1) {
    for (int i = 0; i < numTask; ++i) {
      worker(i, &env, cdata);
    }
    return CheckResult();
  }
  ThreadPoolTask task;
  task.func = worker;
  task.param.cdata = cdata;
  task.param.tvmParam = &env;
  return DistributeTask(&task);
}

bool ThreadPool::DistributeTask(ThreadPoolTask *task) {
  int numTask = task->param.tvmParam->num_task;
  MS_LOGD("numTask = %d, curThreadRunNums = %d", numTask, curThreadRunNums);
  bool kSuccFlag;
  auto size = MIN(curThreadRunNums, numTask);
  for (int i = 0; i < size - 1; ++i) {
    do {
      kSuccFlag = true;
      if (!entries[i].que->Enqueue(task)) {
        kSuccFlag = false;
      }
    } while (!kSuccFlag);
  }
  // master thread
  for (int i = 0; i < task->param.tvmParam->num_task; i += curThreadRunNums) {
    task->func(i, task->param.tvmParam, task->param.cdata);
  }

  kSuccFlag = false;
  while (!kSuccFlag) {
    kSuccFlag = true;
    for (int i = 0; i < curThreadRunNums - 1; ++i) {
      if (entries[i].que->taskSize != 0) {
        kSuccFlag = false;
        break;
      }
    }
  }
  MS_LOGD("finish %d task successful", numTask);
  return CheckResult();
}

void ThreadPool::AddRunThread(int num) {
  MS_LOGD("num=%d, curThreadRunNums=%d", num, curThreadRunNums);
  int activeNums = num - curThreadRunNums;
  if (activeNums <= 0 || numEntries < (num - 1)) {
    return;
  }
  for (int i = 0; i < (num - 1); ++i) {
    entries[i].active = true;
  }

  pthread_cond_broadcast(&queueReady);
  curThreadRunNums = num;
}

void ThreadPool::SubRunThread(int num) {
  MS_LOGD("num=%d, curThreadRunNums=%d", num, curThreadRunNums);
  int deactiveNums = curThreadRunNums - num;
  if (deactiveNums <= 0) {
    return;
  }
  for (int i = num - 1, j = 0; j < deactiveNums; ++i, ++j) {
    entries[i].active = false;
  }
  curThreadRunNums = num;
}

bool ThreadPool::CheckResult() {
  //TODO
  return true;
}

bool ThreadPool::LaunchWork(WorkFun worker, void *cdata, int numTask) {
  if (!SetThreadPool()) {
    return false;
  }
  return AddTask(worker, cdata, numTask);
}

bool ThreadPool::BindAllThreads(bool ifBind, int mode, bool master) {
  if (!SetThreadPool()) {
    return false;
  }
  return SetThreadCpuBind(ifBind, mode, master);
}

void ThreadPool::ConfigThreadPool(int mode, int numThreads) {
  configBindMode = mode;
  configThreadNums = numThreads;
}

void ThreadPool::ConfigMaxThreadNum(unsigned int num) { localMaxThreadNums = num; }

ThreadPool *ThreadPool::GetInstance() {
  static ThreadPool instance;
  return &instance;
}

ThreadPool::ThreadPool() {
  // init
}

ThreadPool::~ThreadPool() {
  curThreadRunNums = numEntries + 1;
  exitRun = true;
  SubRunThread(kDefaultThreadNum);
  pthread_cond_broadcast(&queueReady);

  for(int i = 0; i < numEntries; i++){
    pthread_join(entries[i].id, NULL);
    delete entries[i].que;
  }
  numEntries = 0;
}
}  // namespace mindspore
}  // namespace mindspore
