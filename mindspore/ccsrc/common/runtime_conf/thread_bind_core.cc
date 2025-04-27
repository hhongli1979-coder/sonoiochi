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
#include <algorithm>
#include <sstream>
#include <nlohmann/json.hpp>
#include <cctype>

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

std::vector<int> parse_cpu_range(const std::string &range_str) {
  std::vector<int> cpus;
  std::istringstream iss(range_str);
  std::string token;
  while (std::getline(iss, token, ',')) {
    // Trim whitespace
    token.erase(token.begin(), std::find_if(token.begin(), token.end(), [](int ch) { return !std::isspace(ch); }));
    token.erase(std::find_if(token.rbegin(), token.rend(), [](int ch) { return !std::isspace(ch); }).base(),
                token.end());
    if (token.empty()) continue;
    size_t dash_pos = token.find('-');
    if (dash_pos != std::string::npos) {
      int start = std::stoi(token.substr(0, dash_pos));
      int end = std::stoi(token.substr(dash_pos + 1));
      for (int i = start; i <= end; ++i) {
        cpus.push_back(i);
      }
    } else {
      cpus.push_back(std::stoi(token));
    }
  }
  return cpus;
}

std::map<std::string, std::vector<int>> parse_mapping(const std::string &mapping_str) {
  std::map<std::string, std::vector<int>> mapping;
  size_t pos = 0;
  while (pos < mapping_str.size()) {
    // Find key
    size_t colon_pos = mapping_str.find(':', pos);
    if (colon_pos == std::string::npos) break;
    std::string key = mapping_str.substr(pos, colon_pos - pos);
    // Trim key
    key.erase(key.begin(), std::find_if(key.begin(), key.end(), [](int ch) { return !std::isspace(ch); }));
    key.erase(std::find_if(key.rbegin(), key.rend(), [](int ch) { return !std::isspace(ch); }).base(), key.end());
    // Find value
    size_t bracket_open = mapping_str.find('[', colon_pos);
    if (bracket_open == std::string::npos) break;
    size_t bracket_close = mapping_str.find(']', bracket_open);
    if (bracket_close == std::string::npos) break;
    std::string value = mapping_str.substr(bracket_open + 1, bracket_close - bracket_open - 1);
    mapping[key] = parse_cpu_range(value);
    pos = bracket_close + 1;
    // Skip comma if present
    if (pos < mapping_str.size() && mapping_str[pos] == ',') {
      pos++;
      // Skip whitespace after comma
      while (pos < mapping_str.size() && std::isspace(mapping_str[pos])) pos++;
    }
  }
  return mapping;
}

CpuAffinityConfig parse_cpu_affinity(const std::string &env_var) {
  CpuAffinityConfig config;
  size_t pos = 0;
  // Parse mode
  size_t comma_pos = env_var.find(',');
  if (comma_pos == std::string::npos) {
    config.mode = std::stoi(env_var);
    return config;
  }
  config.mode = std::stoi(env_var.substr(0, comma_pos));
  pos = comma_pos + 1;
  // Parse device mapping
  size_t brace_open = env_var.find('{', pos);
  if (brace_open != std::string::npos) {
    size_t brace_close = env_var.find('}', brace_open);
    if (brace_close != std::string::npos) {
      std::string device_str = env_var.substr(brace_open + 1, brace_close - brace_open - 1);
      config.device_to_cpu = parse_mapping(device_str);
      pos = brace_close + 1;
    }
  }
  // Parse module mapping
  brace_open = env_var.find('{', pos);
  if (brace_open != std::string::npos) {
    size_t brace_close = env_var.find('}', brace_open);
    if (brace_close != std::string::npos) {
      std::string module_str = env_var.substr(brace_open + 1, brace_close - brace_open - 1);
      config.module_to_cpu_idx = parse_mapping(module_str);
    }
  }
  return config;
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

void print_config(const CpuAffinityConfig &config) {
  std::cout << "Mode: " << config.mode << std::endl;

  std::cout << "\nDevice to CPU mapping:" << std::endl;
  for (const auto &pair : config.device_to_cpu) {
    std::cout << "  " << pair.first << ": [";
    for (size_t i = 0; i < pair.second.size(); ++i) {
      if (i != 0) std::cout << ", ";
      std::cout << pair.second[i];
    }
    std::cout << "]" << std::endl;
  }

  std::cout << "\nModule to CPU index mapping:" << std::endl;
  for (const auto &pair : config.module_to_cpu_idx) {
    std::cout << "  " << pair.first << ": [";
    for (size_t i = 0; i < pair.second.size(); ++i) {
      if (i != 0) std::cout << ", ";
      std::cout << pair.second[i];
    }
    std::cout << "]" << std::endl;
  }
}

int main() {
  const char *env_var = std::getenv("SET_CPU_AFFINITY");
  if (!env_var) {
    std::cerr << "Environment variable SET_CPU_AFFINITY not set" << std::endl;
    return 1;
  }

  try {
    CpuAffinityConfig config = parse_cpu_affinity(env_var);
    print_config(config);
  } catch (const std::exception &e) {
    std::cerr << "Error parsing SET_CPU_AFFINITY: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
}  // namespace runtime
}  // namespace mindspore
