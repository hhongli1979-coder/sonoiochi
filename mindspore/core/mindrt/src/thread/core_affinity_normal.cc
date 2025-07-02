/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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

#include "thread/core_affinity.h"
#include <string.h>
#include <cstdlib>
#include <string>
#include <algorithm>
#ifdef MS_COMPILE_IOS
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/machine.h>
#endif  // MS_COMPILE_IOS
#include "thread/threadpool.h"

namespace mindspore {
std::vector<int> CoreAffinity::GetCoreId(size_t thread_num, BindMode bind_mode) const {
  std::vector<int> bind_id;
#if defined(__linux__)
  if (core_num_ != sorted_id_.size()) {
    THREAD_ERROR("init sorted core id failed");
    return bind_id;
  }
  if (bind_mode == Power_Higher) {
    for (size_t i = 0; i < thread_num; ++i) {
      bind_id.push_back(sorted_id_[i % core_num_]);
    }
  } else if (bind_mode == Power_Middle) {
    for (size_t i = 0; i < thread_num; ++i) {
      bind_id.push_back(sorted_id_[(i + higher_num_) % core_num_]);
    }
  } else {
    return bind_id;
  }
#endif
  return bind_id;
}

#if defined(__linux__)
int CoreAffinity::SetAffinity(const pthread_t &thread_id, cpu_set_t *cpu_set) {
#ifdef __ANDROID__
#if __ANDROID_API__ >= 21
  THREAD_INFO("thread: %d, mask: %lu", pthread_gettid_np(thread_id), cpu_set->__bits[0]);
  int ret = sched_setaffinity(pthread_gettid_np(thread_id), sizeof(cpu_set_t), cpu_set);
  if (ret != THREAD_OK) {
    THREAD_ERROR("bind thread %d to cpu failed. ERROR %d", pthread_gettid_np(thread_id), ret);
    return THREAD_ERROR;
  }
#endif
#else
  int ret = pthread_setaffinity_np(thread_id, sizeof(cpu_set_t), cpu_set);
  if (ret != THREAD_OK) {
    THREAD_ERROR("set thread: %lu to cpu failed", thread_id);
    return THREAD_ERROR;
  }
#endif  // __ANDROID__
  return THREAD_OK;
}
#endif  // __linux__

int CoreAffinity::FreeScheduleThreads(const std::vector<Worker *> &workers) {
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  for (int i : bind_id_) {
    CPU_SET(i, &mask);
  }
  for (auto worker : workers) {
    int ret = SetAffinity(worker->handle(), &mask);
    if (ret != THREAD_OK) {
      return THREAD_ERROR;
    }
  }
#endif  // __linux__
  return THREAD_OK;
}

int CoreAffinity::BindThreadsToCoreList(const std::vector<Worker *> &workers) {
#if defined(__linux__)
  if (bind_id_.empty()) {
    THREAD_INFO("bind id is empty, it will not bind thread");
    return THREAD_OK;
  }
  size_t window = bind_id_.size();
  size_t thread_num = workers.size();
  for (size_t i = 0; i < thread_num; ++i) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(bind_id_[i % window], &mask);
    // affinity mask determines the CPU core which it is eligible to run
    int ret = SetAffinity(workers[i]->handle(), &mask);
    if (ret != THREAD_OK) {
      return THREAD_ERROR;
    }
    THREAD_INFO("set thread[%zu] affinity to core[%d] success", i, bind_id_[i % window]);
    workers[i]->set_frequency(core_freq_[bind_id_[i]]);
  }
#endif  // __linux__
  return THREAD_OK;
}

int CoreAffinity::BindProcess(BindMode bind_mode) {
#if defined(__linux__)
  if (bind_id_.empty()) {
    // initializes bind id before bind currently process
    THREAD_ERROR("bind id is empty");
    return THREAD_ERROR;
  }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (bind_mode != Power_NoBind) {
    CPU_SET(bind_id_.front(), &mask);
  } else {
    for (int id : bind_id_) {
      CPU_SET(id, &mask);
    }
  }
  return SetAffinity(pthread_self(), &mask);
#else
  return THREAD_OK;
#endif  // __linux__
}
}  // namespace mindspore
