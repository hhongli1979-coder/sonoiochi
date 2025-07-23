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
#include <memory>
#ifndef _MSC_VER
#include <sched.h>
#include <unistd.h>
#endif
#include "thread/actor_threadpool.h"
#include "thread/core_affinity.h"

namespace mindspore {
#if defined(__linux__)
int ActorThreadPool::GetActorWorkerThreads(std::vector<pthread_t> *threads) const {
#if !defined(__ANDROID__)
  if (threads == nullptr) {
    THREAD_ERROR("The input parameter threads is nullptr.");
    return THREAD_ERROR;
  }
  size_t actor_num = actor_thread_num();
  size_t count = 0;
  for (auto &worker : workers_) {
    if (dynamic_cast<ActorWorker *>(worker) == nullptr) {
      continue;
    }

    threads->push_back(worker->handle());
    count++;

    if (count == actor_num) {
      break;
    }
  }

  return THREAD_OK;
#else
  THREAD_ERROR("Not implemented error.");
  return THREAD_ERROR;
#endif
}
#endif
}  // namespace mindspore
