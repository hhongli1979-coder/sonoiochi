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
std::vector<int> parse_cpu_list(const std::string &cpu_str) {
  std::vector<int> cpus;
  std::stringstream ss(cpu_str);
  std::string item;

  while (std::getline(ss, item, ',')) {
    cpus.push_back(std::stoi(item));
  }
  return cpus;
}

void Worker::SetAffinity() {
#ifdef _WIN32
  SetWindowsSelfAffinity(core_id_);
#elif defined(__ANDROID__)
  int ret = sched_setaffinity(gettid(), sizeof(cpu_set_t), &mask_);
  if (ret != THREAD_OK) {
    THREAD_ERROR("bind thread %d to cpu failed. ERROR %d", gettid(), errno);
  }
  return;
#else
#if !defined(__APPLE__) && !defined(_MSC_VER)
  THREAD_INFO("Worker pthread_setaffinity_np, mask %s", MaskToStr(&mask_));
  int ret = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &mask_);
  if (ret != THREAD_OK) {
    THREAD_ERROR("bind thread %lu to cpu failed. ERROR %d", pthread_self(), errno);
  }
  return;
#endif
#endif
}

void ThreadPool::ThreadPoolSetAffinity(size_t thread_num) {
  MS_LOG(INFO) << "Start to bind core for actor thread for [" << thread_num << "] threads.";
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__APPLE__) && !defined(_MSC_VER) && !defined(_WIN32)
  auto env_runtime_reserved = std::getenv("CONFIG_BIND_RUNTIME_LIST");
  if (env_runtime_reserved == nullptr) {
    return;
  }

  MS_LOG(WARNING) << "Start to bind core base on CONFIG_BIND_RUNTIME_LIST.";

  std::vector<int> cpu_list = parse_cpu_list(std::string(env_runtime_reserved));
  if (cpu_list.empty()) {
    MS_LOG(WARNING) << "Cpu list is empty, bind core is not enabled.";
    return;
  }
  int ret;
  auto env_enable_fix = std::getenv("ACTOR_THREAD_FIX_BIND");
  if (env_enable_fix != nullptr && (std::string(env_enable_fix) == "false" || std::string(env_enable_fix) == "False")) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

    for (const auto &cpu_id : cpu_list) {
      CPU_SET(static_cast<size_t>(cpu_id), &cpuset);
    }

    for (size_t i = 0; i < thread_num; i++) {
      ret = pthread_setaffinity_np(workers_[i]->handle(), sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list << " for thread " << workers_[i]->thread_id();
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list << " for thread " << workers_[i]->thread_id();
      }
    }
  } else if (env_enable_fix != nullptr && (std::string(env_enable_fix) == "cluster")) {
    int cpus_per_thread = cpu_list.size() / thread_num;
    int offset = 0;

    for (size_t i = 0; i < thread_num; i++) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      std::vector<int> sub_list(cpu_list.begin() + offset, cpu_list.begin() + offset + cpus_per_thread);
      for (const auto &cpu_id : sub_list) {
        CPU_SET(static_cast<size_t>(cpu_id), &cpuset);
      }
      ret = pthread_setaffinity_np(workers_[i]->handle(), sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << sub_list << " for thread " << workers_[i]->thread_id();
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << sub_list << " for thread " << workers_[i]->thread_id();
      }
      offset += cpus_per_thread;
    }
  } else {
    for (size_t i = 0; i < thread_num; i++) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(cpu_list[i % cpu_list.size()], &cpuset);

      ret = pthread_setaffinity_np(workers_[i]->handle(), sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list[i % cpu_list.size()] << " for thread "
                        << workers_[i]->thread_id();
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list[i % cpu_list.size()] << " for thread "
                        << workers_[i]->thread_id();
      }
    }
  }
#endif
}

void ThreadPool::APIThreadPoolSetAffinity(const size_t thread_num, const std::vector<int> &cpu_list,
                                          const std::string actor_thread_fix_bind) {
  MS_LOG(INFO) << "Start to bind core for actor thread for [" << thread_num << "] threads.";
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__APPLE__) && !defined(_MSC_VER) && !defined(_WIN32)
  int ret;
  if (!actor_thread_fix_bind.empty() &&
      (std::string(actor_thread_fix_bind) == "true" || std::string(actor_thread_fix_bind) == "True")) {
    for (size_t i = 0; i < thread_num; i++) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(cpu_list[i % cpu_list.size()], &cpuset);

      ret = pthread_setaffinity_np(workers_[i]->handle(), sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list[i % cpu_list.size()] << " for thread "
                        << workers_[i]->thread_id();
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list[i % cpu_list.size()] << " for thread "
                        << workers_[i]->thread_id();
      }
    }
  } else if (!actor_thread_fix_bind.empty() && (std::string(actor_thread_fix_bind) == "cluster")) {
    int cpus_per_thread = cpu_list.size() / thread_num;
    int offset = 0;

    for (size_t i = 0; i < thread_num; i++) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      std::vector<int> sub_list(cpu_list.begin() + offset, cpu_list.begin() + offset + cpus_per_thread);
      for (const auto &cpu_id : sub_list) {
        CPU_SET(static_cast<size_t>(cpu_id), &cpuset);
      }
      ret = pthread_setaffinity_np(workers_[i]->handle(), sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << sub_list << " for thread " << workers_[i]->thread_id();
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << sub_list << " for thread " << workers_[i]->thread_id();
      }
      offset += cpus_per_thread;
    }
  } else {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

    for (const auto &cpu_id : cpu_list) {
      CPU_SET(static_cast<size_t>(cpu_id), &cpuset);
    }

    for (size_t i = 0; i < thread_num; i++) {
      ret = pthread_setaffinity_np(workers_[i]->handle(), sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list << " for thread " << workers_[i]->thread_id();
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list << " for thread " << workers_[i]->thread_id();
      }
    }
  }
#endif
}
}  // namespace mindspore
