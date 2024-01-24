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

#if defined(__aarch64__) && !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__) && !defined(ENABLE_ANDROID)
#include "runtime/pipeline/affinity_tools.h"
#include <sched.h>
#include <string>
#include "utils/numa_interface.h"
#include "utils/ms_context.h"
#include "runtime/hardware/device_context_manager.h"

namespace mindspore {
namespace runtime {
namespace {
uint32_t GetDeviceCount() {
  const auto &context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);

  auto device_name = context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  auto device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_name, device_id});
  MS_EXCEPTION_IF_NULL(device_context);
  device_context->Initialize();
  return device_context->GetDeviceCount();
}

int GetMaxNumaNode(const std::shared_ptr<void> &numa_handle) {
  auto numa_max_node_func = GetNumaAdapterFunc(numa_handle.get(), "numa_max_node");
  if (numa_max_node_func == nullptr) {
    MS_LOG(WARNING) << "Numa api: numa_max_node not found.";
    return 0;
  }
  auto numa_max_node = (int (*)(void))(numa_max_node_func);
  return numa_max_node() + 1;
}

int32_t GetNumaNodeId(const std::shared_ptr<void> &numa_handle) {
  const auto &context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);

  auto device_count = GetDeviceCount();
  if (device_count == 0) {
    MS_LOG(WARNING) << "No device found, skip binding numa";
    return -1;
  }

  auto device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  if (device_id >= device_count) {
    MS_LOG(EXCEPTION) << "Invalid device id " << device_id << " total device count is " << device_count;
  }

  // Get max numa nodes count
  int numa_nodes_num = GetMaxNumaNode(numa_handle);
  if (numa_nodes_num <= 0) {
    MS_LOG(WARNING) << "Get max numa node failed, invalid numa_nodes_num " << numa_nodes_num;
    return -1;
  }

  int32_t numa_node_id = device_id * numa_nodes_num / device_count;
  MS_LOG(INFO) << "Get numa node id " << numa_node_id << ". device_id " << device_id << " device_cout " << device_count
               << " numa_node_max_id " << numa_nodes_num;
  return numa_node_id;
}
}  // namespace
MemoryAffinityTool::MemoryAffinityTool() : numa_handle_(GetNumaAdapterHandle()) {}

void MemoryAffinityTool::BindNuma() const noexcept {
  auto numa_node_id = GetNumaNodeId(numa_handle_);
  if (numa_node_id < 0) {
    MS_LOG(WARNING) << "Get numa node id failed";
    return;
  }

  auto ret = NumaBind(numa_handle_.get(), numa_node_id);
  if (ret != StatusCode::kSuccess) {
    MS_LOG(WARNING) << "Bind numa node failed, ret = " << ret.GetErrDescription();
    return;
  }
  MS_LOG(INFO) << "Bind numa node " << numa_node_id << " success.";
}

void CpuAffinityTool::SetAffinity() const noexcept {
  const auto &context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  auto device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto device_count = GetDeviceCount();
  if (device_count == 0) {
    MS_LOG(DEBUG) << "No device found, skip setting cpu affinity.";
    return;
  }

  auto cpu_count = std::thread::hardware_concurrency();
  if (cpu_count % device_count != 0) {
    MS_LOG(WARNING) << "Total cpu count " << cpu_count << " is not divisible by device_count " << device_count;
    return;
  }

  uint32_t div_count = cpu_count / device_count;
  uint32_t start = cpu_count / device_count * device_id;
  uint32_t end = cpu_count / device_count * device_id + div_count;
  MS_LOG(INFO) << "Set cpu affinity with cpu id [" << start << ", " << end << ")";
  cpu_set_t cpuset;
  // Initialize the CPU set
  CPU_ZERO(&cpuset);
  for (uint32_t i = start; i < end; ++i) {
    CPU_SET(i, &cpuset);
  }
  pid_t pid = getpid();
  // Set the affinity of the PROCESS to the CPU set.
  if (sched_setaffinity(pid, sizeof(cpu_set_t), &cpuset) == -1) {
    MS_LOG(WARNING) << "Set cpu affinity failed";
    return;
  }
  MS_LOG(INFO) << "Set cpu affinity success";
}
}  // namespace runtime
}  // namespace mindspore

#else
#include "runtime/pipeline/affinity_tools.h"
#include <string>
namespace mindspore {
namespace runtime {
MemoryAffinityTool::MemoryAffinityTool() {}
void MemoryAffinityTool::BindNuma() const noexcept {}
void CpuAffinityTool::SetAffinity() const noexcept {}
}  // namespace runtime
}  // namespace mindspore
#endif
