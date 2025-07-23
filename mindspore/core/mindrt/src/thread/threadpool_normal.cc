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
#if !defined(__ANDROID__) && !defined(__APPLE__) && !defined(_MSC_VER) && !defined(_WIN32)
std::string MaskToStr(const cpu_set_t *mask) {
  std::stringstream ss;
  size_t cpu_num = static_cast<size_t>(sysconf(_SC_NPROCESSORS_ONLN));
  for (size_t i = 0; i < cpu_num; i++) {
    ss << (CPU_ISSET(i, mask) ? "1" : "0");
  }
  return ss.str();
}
#endif

void Worker::SetAffinity() {
#ifdef _WIN32
  SetWindowsSelfAffinity(core_id_);
#else
#ifdef __ANDROID__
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
#endif
}

std::vector<int> parse_cpu_list(const std::string &cpu_str) {
  std::vector<int> cpus;
  std::stringstream ss(cpu_str);
  std::string item;

  while (std::getline(ss, item, ',')) {
    cpus.push_back(std::stoi(item));
  }
  return cpus;
}

#if defined(__linux__)
void ThreadPool::ThreadPoolSetAffinity(const std::vector<pthread_t> &threads) {
#if !defined(__ANDROID__)
  auto thread_num = threads.size();
  MS_LOG(INFO) << "Start to bind core for actor thread for [" << thread_num << "] threads.";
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
      ret = pthread_setaffinity_np(threads[i], sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list << " for thread " << threads[i];
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list << " for thread " << threads[i];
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
      ret = pthread_setaffinity_np(threads[i], sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << sub_list << " for thread " << threads[i];
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << sub_list << " for thread " << threads[i];
      }
      offset += cpus_per_thread;
    }
  } else {
    for (size_t i = 0; i < thread_num; i++) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(cpu_list[i % cpu_list.size()], &cpuset);

      ret = pthread_setaffinity_np(threads[i], sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list[i % cpu_list.size()] << " for thread " << threads[i];
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list[i % cpu_list.size()] << " for thread " << threads[i];
      }
    }
  }
#else
  MS_LOG(ERROR) << "Call not implemented function.";
  MINDRT_EXIT("Not implemented error");
#endif
}

void ThreadPool::APIThreadPoolSetAffinity(const std::vector<pthread_t> &threads, const std::vector<int> &cpu_list,
                                          const std::string actor_thread_fix_bind) {
#if !defined(__ANDROID__)
  auto thread_num = threads.size();
  MS_LOG(INFO) << "Start to bind core for actor thread for [" << thread_num << "] threads.";
  int ret;
  if (!actor_thread_fix_bind.empty() &&
      (std::string(actor_thread_fix_bind) == "true" || std::string(actor_thread_fix_bind) == "True")) {
    for (size_t i = 0; i < thread_num; i++) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(cpu_list[i % cpu_list.size()], &cpuset);

      ret = pthread_setaffinity_np(threads[i], sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list[i % cpu_list.size()] << " for thread " << threads[i];
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list[i % cpu_list.size()] << " for thread " << threads[i];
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
      ret = pthread_setaffinity_np(threads[i], sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << sub_list << " for thread " << threads[i];
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << sub_list << " for thread " << threads[i];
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
      ret = pthread_setaffinity_np(threads[i], sizeof(cpu_set_t), &cpuset);
      if (ret != 0) {
        MS_LOG(WARNING) << "Fail to bind core to " << cpu_list << " for thread " << threads[i];
      } else {
        MS_LOG(WARNING) << "Success to bind core to " << cpu_list << " for thread " << threads[i];
      }
    }
  }
#else
  MS_LOG(ERROR) << "Call not implemented function.";
  MINDRT_EXIT("Not implemented error");
#endif
}
#endif

void Worker::InitWorkerMask(const std::vector<int> &core_list, const size_t workers_size) {
  core_list_ = core_list;
#ifdef _WIN32
  static uint32_t windows_core_index = 0;
  core_id_ = windows_core_index++;
#elif defined(__linux__)
  if (core_list.empty()) {
    return;
  }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (core_list.size() > 0) {
    CPU_SET(core_list[workers_size % core_list.size()], &mask);
  }
  this->set_mask(mask);
#endif
  return;
}

int ThreadPool::InitAffinityInfo() {
#if defined(_WIN32) || defined(__linux__)
  affinity_ = new (std::nothrow) CoreAffinity();
  THREAD_ERROR_IF_NULL(affinity_);
  int ret = affinity_->InitHardwareCoreInfo();
  if (ret != THREAD_OK) {
    delete affinity_;
    affinity_ = nullptr;
    return THREAD_ERROR;
  }
#endif

  server_cpu_frequence = CoreAffinity::GetServerFrequency() / 1000.0f;  // 1GHz = 1000MHz

  return THREAD_OK;
}
}  // namespace mindspore
