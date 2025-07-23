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
void Worker::SetAffinity() { return; }

#if defined(__linux__)
void ThreadPool::ThreadPoolSetAffinity(const std::vector<pthread_t> &threads) {
  MS_LOG(ERROR) << "Call not implemented function.";
  MINDRT_EXIT("Not implemented error");
}

void ThreadPool::APIThreadPoolSetAffinity(const std::vector<pthread_t> &threads, const std::vector<int> &cpu_list,
                                          const std::string actor_thread_fix_bind) {
  MS_LOG(ERROR) << "Call not implemented function.";
  MINDRT_EXIT("Not implemented error");
}
#endif

void Worker::InitWorkerMask(const std::vector<int> &core_list, const size_t workers_size) {
  core_list_ = core_list;
  return;
}

int ThreadPool::InitAffinityInfo() {
  server_cpu_frequence = CoreAffinity::GetServerFrequency() / 1000.0f;  // 1GHz = 1000MHz

  return THREAD_OK;
}
}  // namespace mindspore
