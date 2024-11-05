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

#include "utils/llm_manager.h"

#include <algorithm>
#include <sstream>
#include <sched.h>
#include <stdlib.h>
#include <pthread.h>
#include <unistd.h>
#include <nlohmann/json.hpp>

#include "utils/ms_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
LLMManager &LLMManager::GetInstance() noexcept {
  static LLMManager instance;
  return instance;
}

tensor::TensorDataPtr LLMManager::get_graph_input(const std::string &name) {
  auto it = graph_inputs_map_.find(name);
  if (it == graph_inputs_map_.end()) {
    return nullptr;
  }
  return it->second;
}

void LLMManager::add_graph_input(const std::string &name, tensor::TensorDataPtr tensor) {
  graph_inputs_map_[name] = tensor;
}

void LLMManager::reset_graph_inputs() { graph_inputs_map_.clear(); }

void LLMManager::add_force_resize_kernel(const std::string &kernel_name) {
  force_resize_kernel_set_.insert(kernel_name);
  force_resize_kernel_ = true;
}

bool LLMManager::need_force_resize(const std::string &kernel_name) {
  if (!force_resize_kernel_) {
    return false;
  }
  auto it = std::find(force_resize_kernel_set_.begin(), force_resize_kernel_set_.end(), kernel_name);
  return it != force_resize_kernel_set_.end();
}

bool LLMManager::bind_thread_core(const std::string &thread_name) {
  auto status_it = thread_bind_status_.find(thread_name);
  if (status_it != thread_bind_status_.end() && status_it->second) {
    // already bind thread, skip
    return true;
  }

  auto it = thread_bind_policy_.find(thread_name);
  if (it == thread_bind_policy_.end()) {
    // no thread bind policy
    MS_LOG(WARNING) << "thread: " << thread_name << " has no bind policy, bind failed";
    return false;
  }

  auto thread_bind_core_offset = it->second;
  // get group size from env
  auto group_core_size = 24;

  if (thread_bind_core_offset > group_core_size) {
    // no thread bind policy
    MS_LOG(WARNING) << "thread: " << thread_name
                    << " policy bind core is out of range, offset: " << thread_bind_core_offset
                    << " group size: " << group_core_size;
    return false;
  }

  auto rank_id = std::stoi(common::GetEnv("RANK_ID", "0"));
  unsigned group_start_core_id = randk_id * group_core_size;
  auto bind_core_id = group_start_core_id + thread_bind_core_offset;

  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);

  CPU_SET(bind_core_id, &cpuset);

  pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

  MS_LOG(INFO) << "bind thread: " << thread_name << " to core: " << bind_core_id;
  thread_bind_status_[thread_name] = true;

  return true;
}

bool LLMManager::unbind_threads(const std::string &thread_name) { return true; }

// get thread_bind_policy_ from env
void LLMManager::get_thread_bind_policy() {
  auto thread_bind_env_str = common::GenEnv("MS_LLM_THREAD_BIND_POLICY");
  if (thread_bind_env_str == "default") {
    thread_bind_policy_["frontend_queue"] = 16;
    thread_bind_policy_["backend_queue"] = 17;
    thread_bind_policy_["launch_queue"] = 18;
    thread_bind_policy_["super_kernel_actor"] = 20;
    thread_bind_policy_["kernel_async_launch_actor"] = 21;
    // thread_bind_policy_ = {
    //   "frontend_queue": 16,
    //   "backend_queue": 17,
    //   "launch_queue": 18,
    //   "super_kernel_actor": 20,
    //   "kernel_async_launch_actor": 21,
    // };
  }

  // custom bind policy
  // auto custom_bind_policy = nlohmann::json::parse(thread_bind_env_str.c_str());
  // for ()
}
}  // namespace mindspore
