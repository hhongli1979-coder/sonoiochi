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
#ifndef _MSC_VER
#include <sched.h>
#include <unistd.h>
#endif
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <sstream>
#include "thread/threadpool.h"
#include "thread/core_affinity.h"

namespace mindspore {
void Worker::SetAffinity() {
  int ret = sched_setaffinity(gettid(), sizeof(cpu_set_t), &mask_);
  if (ret != THREAD_OK) {
    THREAD_ERROR("bind thread %d to cpu failed. ERROR %d", gettid(), errno);
  }
  return;
}

#if defined(__linux__)
void ThreadPool::ThreadPoolSetAffinity(const std::vector<pthread_t> &threads) {
  auto thread_num = threads.size();
  MS_LOG(INFO) << "Start to bind core for actor thread for [" << thread_num << "] threads.";
}

void ThreadPool::APIThreadPoolSetAffinity(const const std::vector<pthread_t> &threads, const std::vector<int> &cpu_list,
                                          const std::string actor_thread_fix_bind) {
  auto thread_num = threads.size();
  MS_LOG(INFO) << "Start to bind core for actor thread for [" << thread_num << "] threads.";
}
#endif
}  // namespace mindspore
