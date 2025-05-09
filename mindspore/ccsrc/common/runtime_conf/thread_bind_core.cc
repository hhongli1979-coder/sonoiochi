/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "include/common/runtime_conf/thread_bind_core.h"

#ifdef __linux__
#define BIND_CORE
#include <sched.h>
#include <stdlib.h>
#include <pthread.h>
#include <unistd.h>
#endif
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <algorithm>
#include <sstream>
#include <nlohmann/json.hpp>

#include "utils/ms_utils.h"
#include "utils/ms_context.h"
#include "utils/log_adapter.h"
#include "utils/file_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/distributed_meta.h"
#include "include/common/runtime_conf/runtime_conf.h"

namespace mindspore {
namespace runtime {
namespace {
constexpr char kMainThread[] = "main";
constexpr char kPynativeThread[] = "pynative";
constexpr char kRunTimeThread[] = "runtime";
constexpr char kDataThread[] = "minddata";
constexpr int kMainCoreIdx = 0;
constexpr int kRuntimeCoreIdxStart = 1;
constexpr int kRuntimeCoreIdxEnd = 6;
constexpr int kPynativeCoreIdxStart = 1;
constexpr int kPynativeCoreIdxEnd = 5;
constexpr int kDataCoreIdxStart = 6;
constexpr int kMinimumCorePerProcess = 7;
}  // namespace

uint32_t get_device_id() {
  uint32_t logical_device_id = MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  std::string env_visible_device = common::GetEnv("ASCEND_RT_VISIBLE_DEVICES");
  uint32_t physical_device_id;
  if (env_visible_device.empty()) {
    physical_device_id = logical_device_id;
  } else {
    std::vector<uint32_t> list_visible_device;
    std::stringstream ss(env_visible_device);
    std::string item;
    while (std::getline(ss, item, ',')) {
      list_visible_device.push_back(std::stoi(item));
    }
    std::sort(list_visible_device.begin(), list_visible_device.end());
    physical_device_id = list_visible_device[logical_device_id];
  }
  MS_LOG(INFO) << "The physical device id for this process to bind thread core is " << physical_device_id;
  return physical_device_id;
}

void ThreadBindCore::enable_thread_bind_core(const std::vector<int> &available_cpu_list) {
  if (is_enable_thread_bind_core_) {
    MS_LOG(WARNING)
      << "Thead bind core has already been enabled and will be implemented based on the first binding policy.";
    return;
  }
  cpu_bind_core_policy_ = available_cpu_list;
  is_enable_with_policy = false;
  is_enable_thread_bind_core_ = true;
}

void ThreadBindCore::enable_thread_bind_core_with_policy(const BindCorePolicy &bind_core_policy) {
  if (is_enable_thread_bind_core_) {
    MS_LOG(WARNING)
      << "Thead bind core has already been enabled and will be implemented based on the first binding policy.";
    return;
  }
  process_bind_core_policy_ = bind_core_policy;
  is_enable_with_policy = true;
  is_enable_thread_bind_core_ = true;
}

bool ThreadBindCore::parse_thread_bind_core_policy(const kBindCoreModule &module_name, uint32_t device_id) {
  auto it = thread_bind_core_policy_.find(module_name);
  if (it != thread_bind_core_policy_.end()) {
    return true;
  }

  auto runtime_conf_instance = RuntimeConf::GetInstance();
  MS_EXCEPTION_IF_NULL(runtime_conf_instance);
  bool enable_batch_launch_kernel = runtime_conf_instance->IsKernelLaunchGroupConfigured();
  uint32_t group_launch_thread_num = 0;
  if (enable_batch_launch_kernel) {
    group_launch_thread_num = runtime_conf_instance->group_launch_thread_num();
  }
  // Record remaining core excluding mian, runtime, pynative module.
  std::vector<int> remaining_core_list;

  // When automatically enable bind core, device_target CPU and GPU won't bind core based on device to numa affinity.
  if (!is_enable_with_policy) {
    uint32_t local_rank_size = DistributedMeta::GetInstance()->local_rank_size();
    uint32_t local_rank_id = DistributedMeta::GetInstance()->local_rank_id();
    uint32_t core_per_process = cpu_bind_core_policy_.size() / local_rank_size;
    if (core_per_process < IntToUint(kMinimumCorePerProcess) + group_launch_thread_num) {
      MS_LOG(WARNING)
        << "CPU can be assigned to each process is less than 7, thread bind core function is not enabled.";
      return false;
    }
    uint32_t group_start_core_id = local_rank_id * core_per_process;
    std::vector<int> available_core =
      std::vector<int>(cpu_bind_core_policy_.begin() + group_start_core_id,
                       cpu_bind_core_policy_.begin() + group_start_core_id + core_per_process);

    thread_bind_core_policy_[kBindCoreModule::kMAIN] = {available_core[kMainCoreIdx]};
    thread_bind_core_policy_[kBindCoreModule::kRUNTIME] =
      std::vector<int>(available_core.begin() + kRuntimeCoreIdxStart, available_core.begin() + kRuntimeCoreIdxEnd);
    thread_bind_core_policy_[kBindCoreModule::kPYNATIVE] =
      std::vector<int>(available_core.begin() + kPynativeCoreIdxStart, available_core.begin() + kPynativeCoreIdxEnd);

    remaining_core_list = std::vector<int>(available_core.begin() + kDataCoreIdxStart, available_core.end());
  } else {
    if (process_bind_core_policy_.find(device_id) == process_bind_core_policy_.end()) {
      MS_LOG(WARNING) << "Bind core policy does not include the physical device_id of this process, thread bind core "
                         "function is not enabled. ";
      return false;
    }
    thread_bind_core_policy_[kBindCoreModule::kMAIN] = process_bind_core_policy_[device_id][kMainThread];
    thread_bind_core_policy_[kBindCoreModule::kRUNTIME] = process_bind_core_policy_[device_id][kRunTimeThread];
    thread_bind_core_policy_[kBindCoreModule::kPYNATIVE] = process_bind_core_policy_[device_id][kPynativeThread];

    remaining_core_list = process_bind_core_policy_[device_id][kDataThread];
  }

  // Allocate core resource for minddata, runtime batch launch.
  if (SizeToUint(remaining_core_list.size()) <= group_launch_thread_num) {
    MS_LOG(WARNING) << "The current process does not have enough thread resources for CPU affinity binding, thread "
                       "bind core function is not enabled.";
    thread_bind_core_policy_.clear();
    return false;
  }
  thread_bind_core_policy_[kBindCoreModule::kMINDDATA] =
    std::vector<int>(remaining_core_list.begin(), remaining_core_list.end() - group_launch_thread_num);
  thread_bind_core_policy_[kBindCoreModule::kBATCHLAUNCH] =
    std::vector<int>(remaining_core_list.end() - group_launch_thread_num, remaining_core_list.end());

  return true;
}

std::vector<int> ThreadBindCore::get_thread_bind_core_list(const kBindCoreModule &module_name) {
  if (!is_enable_thread_bind_core_) {
    MS_LOG(EXCEPTION) << "Cannot get thread bind core list for this module: " << module_name
                      << ", if 'set_cpu_affinity' is turned off.";
  }
  std::lock_guard<std::mutex> locker(mtx_);

  auto status_it = thread_bind_core_status_.find(module_name);
  if (status_it != thread_bind_core_status_.end() && status_it->second) {
    MS_LOG(INFO) << "This module: " << module_name
                 << " has already been assigned a bind core list: " << thread_bind_core_policy_[module_name];
    return thread_bind_core_policy_[module_name];
  }

  uint32_t device_id = get_device_id();
  bool res = parse_thread_bind_core_policy(module_name, device_id);
  if (!res) {
    return {};
  }

  auto it = thread_bind_core_policy_.find(module_name);
  if (it == thread_bind_core_policy_.end()) {
    MS_LOG(INFO) << "This module: " << module_name << " has no bind core policy to be assigned.";
    return {};
  }
  MS_LOG(INFO) << "This module: " << module_name << " is assigned a bind core list: " << it->second;
  thread_bind_core_status_[module_name] = true;
  return it->second;
}

void ThreadBindCore::bind_thread_core(const std::vector<int> &cpu_list) {
#if defined(BIND_CORE)
  if (!is_enable_thread_bind_core_) {
    MS_LOG(EXCEPTION) << "Cannot bind core to this thread if 'set_cpu_affinity' is turned off.";
  }

  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);

  for (const auto &cpu_id : cpu_list) {
    CPU_SET(static_cast<size_t>(cpu_id), &cpuset);
  }

  int result = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
  if (result != 0) {
    MS_LOG(ERROR) << "Failed to bind thread to core list.";
    return;
  }
  MS_LOG(INFO) << "Enable bind core to core list: " << cpu_list;
#endif  // BIND_CORE
}

void ThreadBindCore::bind_thread_core(const std::vector<int> &cpu_list, int64_t thread_or_process_id, bool is_thread) {
#if defined(BIND_CORE)
  if (!is_enable_thread_bind_core_) {
    MS_LOG(EXCEPTION) << "Cannot bind core to this thread if 'set_cpu_affinity' is turned off.";
  }

  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);

  for (const auto &cpu_id : cpu_list) {
    CPU_SET(static_cast<size_t>(cpu_id), &cpuset);
  }

  if (is_thread) {
    MS_LOG(INFO) << "Start binding thread [" << thread_or_process_id << "] to cores";
    int result = pthread_setaffinity_np(static_cast<pthread_t>(thread_or_process_id), sizeof(cpu_set_t), &cpuset);
    if (result != 0) {
      MS_LOG(ERROR) << "Failed to bind thread to core list.";
      return;
    }
    MS_LOG(INFO) << "Enable bind thread [" << thread_or_process_id << "] to core list: " << cpu_list;
  } else {
    MS_LOG(INFO) << "Start binding process [" << thread_or_process_id << "] to cores";
    int result = sched_setaffinity(static_cast<pid_t>(thread_or_process_id), sizeof(cpu_set_t), &cpuset);
    if (result != 0) {
      MS_LOG(ERROR) << "Failed to bind process to core list.";
      return;
    }
    MS_LOG(INFO) << "Enable bind process [" << thread_or_process_id << "] to core list: " << cpu_list;
  }
#endif  // BIND_CORE
}

bool ThreadBindCore::unbind_thread_core(const std::string &thread_name) { return true; }

struct CpuAffinityConfig {
  int mode;
  std::map<std::string, std::vector<int>> device_cores;
  std::map<std::string, std::vector<int>> module_cores;
};

std::vector<int> parse_cpu_range(const std::string &rangeStr) {
  std::vector<int> cores;
  std::string inner = rangeStr.substr(1, rangeStr.size() - 2);
  size_t dashPos = inner.find('-');
  if (dashPos != std::string::npos) {
    int start = std::stoi(inner.substr(0, dashPos));
    int end = std::stoi(inner.substr(dashPos + 1));
    for (int i = start; i <= end; ++i) {
      cores.push_back(i);
    }
  } else {
    std::stringstream ss(inner);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) {
        cores.push_back(std::stoi(item));
      }
    }
  }
  return cores;
}

CpuAffinityConfig parse_cpu_affinity(const std::string &envStr) {
  CpuAffinityConfig config;
  size_t pos = 0;

  // parse mode，first part.
  size_t commaPos = envStr.find(',');
  if (commaPos == std::string::npos) {
    throw std::runtime_error("Invalid SET_CPU_AFFINITY format");
  }

  config.mode = std::stoi(envStr.substr(0, commaPos));
  pos = commaPos + 1;

  // parse device to cpu range，second part.
  size_t braceStart = envStr.find('{', pos);
  size_t braceEnd = envStr.find('}', braceStart);
  if (braceStart == std::string::npos || braceEnd == std::string::npos) {
    throw std::runtime_error("Invalid device section in SET_CPU_AFFINITY");
  }

  std::string deviceSection = envStr.substr(braceStart + 1, braceEnd - braceStart - 1);
  pos = braceEnd + 1;

  std::stringstream deviceSS(deviceSection);
  std::string deviceItem;
  while (std::getline(deviceSS, deviceItem, ',')) {
    size_t colonPos = deviceItem.find(':');
    if (colonPos != std::string::npos) {
      std::string deviceName = deviceItem.substr(0, colonPos);
      std::string rangeStr = deviceItem.substr(colonPos + 1);
      config.device_cores[deviceName] = parse_cpu_range(rangeStr);
    }
  }

  // parse module to cpu index, third part.
  if (pos >= envStr.size() || envStr[pos] != ',') {
    return config;  // 没有模块部分
  }
  pos++;

  braceStart = envStr.find('{', pos);
  braceEnd = envStr.find('}', braceStart);
  if (braceStart == std::string::npos || braceEnd == std::string::npos) {
    return config;
  }

  std::string moduleSection = envStr.substr(braceStart + 1, braceEnd - braceStart - 1);

  std::stringstream moduleSS(moduleSection);
  std::string moduleItem;
  while (std::getline(moduleSS, moduleItem, ',')) {
    size_t colonPos = moduleItem.find(':');
    if (colonPos != std::string::npos) {
      std::string moduleName = moduleItem.substr(0, colonPos);
      std::string rangeStr = moduleItem.substr(colonPos + 1);
      config.module_cores[moduleName] = parse_cpu_range(rangeStr);
    }
  }

  return config;
}

// 打印配置信息
void printConfig(const CpuAffinityConfig &config) {
  std::cout << "Mode: " << config.mode << std::endl;

  std::cout << "\nDevice CPU Affinity:" << std::endl;
  for (const auto &entry : config.device_cores) {
    std::cout << "  " << entry.first << ": [";
    for (size_t i = 0; i < entry.second.size(); ++i) {
      if (i != 0) std::cout << ", ";
      std::cout << entry.second[i];
    }
    std::cout << "]" << std::endl;
  }

  std::cout << "\nModule CPU Affinity:" << std::endl;
  for (const auto &entry : config.module_cores) {
    std::cout << "  " << entry.first << ": [";
    for (size_t i = 0; i < entry.second.size(); ++i) {
      if (i != 0) std::cout << ", ";
      std::cout << entry.second[i];
    }
    std::cout << "]" << std::endl;
  }
}

bool ThreadBindCore::parse_env_thread_bind_core_policy(const kBindCoreModule &module_name, uint32_t device_id) {
  auto it = env_thread_bind_core_policy_.find(module_name);
  if (it != env_thread_bind_core_policy_.end()) {
    return true;
  }

  std::string envStr = common::GetEnv("SET_CPU_AFFINITY");
  if (envStr.empty()) {
    MS_LOG(INFO) << "SET_CPU_AFFINITY environment variable not set, config cpu affinity is not enabled";
    return false;
  }

  try {
    CpuAffinityConfig config = parse_cpu_affinity(envStr);
    printConfig(config);
  } catch (const std::exception &e) {
    MS_LOG(WARNING) << "Error parsing SET_CPU_AFFINITY: " << e.what() << " config cpu affinity is not enabled";
    return false;
  }

  if (process_bind_core_policy_.find(device_id) == process_bind_core_policy_.end()) {
    MS_LOG(WARNING) << "Bind core policy does not include the physical device_id of this process, thread bind core "
                       "function is not enabled. ";
    return false;
  }
  env_thread_bind_core_policy_[kBindCoreModule::kMAIN] = process_bind_core_policy_[device_id][kMainThread];
  env_thread_bind_core_policy_[kBindCoreModule::kRUNTIME] = process_bind_core_policy_[device_id][kRunTimeThread];
  env_thread_bind_core_policy_[kBindCoreModule::kPYNATIVE] = process_bind_core_policy_[device_id][kPynativeThread];

  remaining_core_list = process_bind_core_policy_[device_id][kDataThread];

  // Allocate core resource for minddata, runtime batch launch.
  if (SizeToUint(remaining_core_list.size()) <= group_launch_thread_num) {
    MS_LOG(WARNING) << "The current process does not have enough thread resources for CPU affinity binding, thread "
                       "bind core function is not enabled.";
    env_thread_bind_core_policy_.clear();
    return false;
  }
  env_thread_bind_core_policy_[kBindCoreModule::kMINDDATA] =
    std::vector<int>(remaining_core_list.begin(), remaining_core_list.end() - group_launch_thread_num);
  env_thread_bind_core_policy_[kBindCoreModule::kBATCHLAUNCH] =
    std::vector<int>(remaining_core_list.end() - group_launch_thread_num, remaining_core_list.end());

  return true;
}
}  // namespace runtime
}  // namespace mindspore
