/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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

#include <sstream>
#include <iomanip>
#include "pybind_api/hal/memory_py.h"
#include "runtime/pipeline/pipeline.h"
#include "runtime/hardware/device_context.h"
#include "runtime/hardware/device_context_manager.h"

namespace mindspore {
namespace hal {
namespace {
py::dict CreateEmptyMemoryStats() {
  py::dict memory_stats;
  py::dict commom_mem_pool_stats;
  py::dict persistent_mem_pool_stats;
  memory_stats["total_reserved_memory"] = 0;
  memory_stats["total_allocated_memory"] = 0;
  memory_stats["total_idle_memory"] = 0;
  memory_stats["total_eager_free_memory"] = 0;
  memory_stats["max_reserved_memory"] = 0;
  memory_stats["max_allocated_memory"] = 0;
  commom_mem_pool_stats["block_unit_size"] = 0;
  commom_mem_pool_stats["block_counts"] = 0;
  commom_mem_pool_stats["blocks_info"] =
    std::unordered_map<device::DeviceMemPtr, std::unordered_map<std::string, size_t>>{};
  persistent_mem_pool_stats["block_counts"] = 0;
  persistent_mem_pool_stats["block_unit_size"] = 0;
  persistent_mem_pool_stats["blocks_info"] =
    std::unordered_map<device::DeviceMemPtr, std::unordered_map<std::string, size_t>>{};
  memory_stats["commom_mem_pool_stats"] = commom_mem_pool_stats;
  memory_stats["persistent_mem_pool_stats"] = persistent_mem_pool_stats;
  return memory_stats;
}
}  // namespace

py::dict ConvertMemBlockStat(const device::MemBlockStat &block_stat) {
  py::dict mem_block_stat_dict;
  mem_block_stat_dict["block_stream_id"] = block_stat.block_stream_id;
  mem_block_stat_dict["block_memory_size"] = block_stat.block_memory_size;
  return mem_block_stat_dict;
}

std::string pointer_to_string(void *ptr) {
  std::ostringstream oss;
  oss << "0x" << std::hex << reinterpret_cast<uintptr_t>(ptr);
  return oss.str();
}

py::dict ConvertMemPoolBlock(const device::MemPoolBlock &pool_block) {
  py::dict mem_pool_block_dict;
  mem_pool_block_dict["blocks_unit_size"] = pool_block.blocks_unit_size;
  mem_pool_block_dict["blocks_count"] = pool_block.blocks_count;
  py::dict blocks_stat_map;
  for (const auto &[device_mem_ptr, block_stat] : pool_block.blocks_stat_map) {
    blocks_stat_map[pointer_to_string(device_mem_ptr).c_str()] = ConvertMemBlockStat(block_stat);
  }
  mem_pool_block_dict["blocks_stat_map"] = blocks_stat_map;
  return mem_pool_block_dict;
}

py::dict ConvertMemStatAPI(const device::MemStatAPI &stat_api) {
  py::dict mem_stat_dict;
  mem_stat_dict["total_reserved_mem"] = stat_api.total_reserved_mem;
  mem_stat_dict["total_allocated_mem"] = stat_api.total_allocated_mem;
  mem_stat_dict["total_idle_mem"] = stat_api.total_idle_mem;
  mem_stat_dict["total_eager_free_mem"] = stat_api.total_eager_free_mem;
  mem_stat_dict["max_reserved_mem"] = stat_api.max_reserved_mem;
  mem_stat_dict["max_allocated_mem"] = stat_api.max_allocated_mem;
  mem_stat_dict["commom_mem_pool_stats"] = ConvertMemPoolBlock(stat_api.common_blocks);
  mem_stat_dict["persistent_mem_pool_stats"] = ConvertMemPoolBlock(stat_api.persistent_blocks);
  return mem_stat_dict;
}

py::dict MemoryStats(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
  }

  return ConvertMemStatAPI(device_ctx->device_res_manager_->MemoryStats());
}

size_t MemoryReserved(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
  }

  return device_ctx->device_res_manager_->GetTotalMemStatistics();
}

size_t MemoryAllocated(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
  }

  return device_ctx->device_res_manager_->GetTotalUsedMemStatistics();
}

size_t MaxMemoryReserved(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
  }

  return device_ctx->device_res_manager_->GetReservedMemPeakStatistics();
}

size_t MaxMemoryAllocated(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
  }

  return device_ctx->device_res_manager_->GetUsedMemPeakStatistics();
}

void ResetMaxMemoryReserved(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
    return;
  }

  device_ctx->device_res_manager_->ResetMaxMemoryReserved();
}

void ResetMaxMemoryAllocated(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
    return;
  }

  device_ctx->device_res_manager_->ResetMaxMemoryAllocated();
}

void RegMemory(py::module *m) {
  (void)m->def("_memory_stats", &mindspore::hal::MemoryStats, "Get memory pool's statistics.");
  (void)m->def("_memory_reserved", &mindspore::hal::MemoryReserved, "Get the current memory reserved.");
  (void)m->def("_memory_allocated", &mindspore::hal::MemoryAllocated, "Get the current memory allocated.");
  (void)m->def("_max_memory_reserved", &mindspore::hal::MaxMemoryReserved, "Get the maximum recorded memory reserved.");
  (void)m->def("_max_memory_allocated", &mindspore::hal::MaxMemoryAllocated,
               "Get the maximum recorded memory allocated.");
  (void)m->def("_reset_max_mem_reserved", &mindspore::hal::ResetMaxMemoryReserved,
               "Reset the maximum recorded memory reserved.");
  (void)m->def("_reset_max_mem_allocated", &mindspore::hal::ResetMaxMemoryAllocated,
               "Reset the maximum recorded memory allocated.");
}
}  // namespace hal
}  // namespace mindspore
