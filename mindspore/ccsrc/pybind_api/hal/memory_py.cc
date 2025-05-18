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

#include "pybind_api/hal/memory_py.h"
#include "runtime/pipeline/pipeline.h"
#include "runtime/hardware/device_context.h"
#include "runtime/hardware/device_context_manager.h"

#include <fstream>
#include <vector>
#include <map>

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

py::dict MemoryStats(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(INFO) << "Device context of device " << device_target << " is not created yet.";
    return CreateEmptyMemoryStats();
  }

  // Memory statistics result to be returned.
  py::dict memory_stats;
  py::dict commom_mem_pool_stats;
  py::dict persistent_mem_pool_stats;
  // Peak memory statistics.
  // py::dict peak_mem_stats;

  size_t total_mem_size = device_ctx->device_res_manager_->GetTotalMemStatistics();
  size_t total_used_mem_size = device_ctx->device_res_manager_->GetTotalUsedMemStatistics();
  size_t total_idle_mem_size = device_ctx->device_res_manager_->GetTotalIdleMemStatistics();
  size_t total_eager_free_mem_size = device_ctx->device_res_manager_->GetTotalEagerFreeMemStatistics();
  size_t used_mem_peak_size = device_ctx->device_res_manager_->GetUsedMemPeakStatistics();
  size_t reserved_mem_peak_size = device_ctx->device_res_manager_->GetReservedMemPeakStatistics();
  std::unordered_map<std::string, std::size_t> block_counts_stats =
    device_ctx->device_res_manager_->GetBlockCountsStatistics();
  std::unordered_map<std::string, std::size_t> block_unit_size_stats =
    device_ctx->device_res_manager_->GetBlockUnitSizeStatistics();
  std::unordered_map<device::DeviceMemPtr, std::unordered_map<std::string, size_t>> common_mem_blocks_info =
    device_ctx->device_res_manager_->GetCommonMemBlocksInfoStatistics();
  std::unordered_map<device::DeviceMemPtr, std::unordered_map<std::string, size_t>> persistent_mem_blocks_info =
    device_ctx->device_res_manager_->GetPersistentMemBlocksInfoStatistics();

  memory_stats["total_reserved_memory"] = total_mem_size;
  memory_stats["total_allocated_memory"] = total_used_mem_size;
  memory_stats["total_idle_memory"] = total_idle_mem_size;
  memory_stats["total_eager_free_memory"] = total_eager_free_mem_size;
  memory_stats["max_reserved_memory"] = reserved_mem_peak_size;
  memory_stats["max_allocated_memory"] = used_mem_peak_size;
  commom_mem_pool_stats["block_unit_size"] = block_unit_size_stats["common_mem_pool"];
  commom_mem_pool_stats["block_counts"] = block_counts_stats["common_mem_pool"];
  commom_mem_pool_stats["blocks_info"] = common_mem_blocks_info;
  persistent_mem_pool_stats["block_counts"] = block_counts_stats["persistent_mem_pool"];
  persistent_mem_pool_stats["block_unit_size"] = block_unit_size_stats["persistent_mem_pool"];
  persistent_mem_pool_stats["blocks_info"] = persistent_mem_blocks_info;
  memory_stats["commom_mem_pool_stats"] = commom_mem_pool_stats;
  memory_stats["persistent_mem_pool_stats"] = persistent_mem_pool_stats;
  return memory_stats;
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

size_t EmptyCache(const std::string &device_target) {
  runtime::Pipeline::Get().WaitAll();
  auto device_ctx = device::DeviceContextManager::GetInstance().GetDeviceContext(device_target);
  if (device_ctx == nullptr) {
    MS_LOG(WARNING) << "Device context of device " << device_target << " is not created yet.";
    return -1L;
  }

  return device_ctx->device_res_manager_->EmptyCache();
}

namespace {
std::vector<std::string> split(std::string &s, std::string delimiter) {
  size_t pos_start = 0, pos_end, delim_len = delimiter.length();
  std::string token;
  std::vector<std::string> res;

  while ((pos_end = s.find(delimiter, pos_start)) != std::string::npos) {
    token = s.substr(pos_start, pos_end - pos_start);
    pos_start = pos_end + delim_len;
    res.push_back(token);
  }

  res.push_back(s.substr(pos_start));
  return res;
}

template <typename T>
T parse(std::string &s) {
  std::stringstream sstream(s);
  T ans;
  sstream >> ans;
  return ans;
}

struct MemoryBlock {
  MemoryBlock(std::string &block_string) {
    auto &&elements = split(block_string, ",");
    MS_EXCEPTION_IF_CHECK_FAIL(elements.size() > 10, "Invalid line : " + block_string);
    start_time_stamp = parse<size_t>(elements[0]);
    end_time_stamp = parse<size_t>(elements[1]);
    device_addr = parse<void *>(elements[2]);
    stream_id = parse<uint32_t>(elements[3]);
    size = parse<size_t>(elements[5]);
    actual_peak_mem = parse<size_t>(elements[6]);
    type = parse<std::string>(elements[9]);
  }

  size_t start_time_stamp;
  size_t end_time_stamp;
  void *device_addr;
  uint32_t stream_id;
  size_t size;
  size_t actual_peak_mem;
  std::string type;

  bool IsPersistent() { return type == "ConstantValue" || type == "Weight" || type == "GeConst"; }
};
}  // namespace

struct MemoryReplayProcesser {
  MemoryReplayProcesser() {
    device_context_ = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
      {kAscendDevice, DeviceManagerConf::GetInstance()->device_id()});
  }

  ~MemoryReplayProcesser() = default;

  void operator()(const std::string &file_path) {
    MS_EXCEPTION_IF_NULL(device_context_);
    device_context_->Initialize();
    auto mem_manager = device_context_->device_res_manager_->mem_manager();

    std::ifstream tracker_file(file_path, std::ios::in);
    if (!tracker_file.is_open()) {
      MS_LOG(ERROR) << "Failed to open file: " << file_path;
      return;
    }
    std::string line;
    size_t cur_time_stamp = 0L;
    size_t process_line_no = 0;
    while (std::getline(tracker_file, line)) {
      process_line_no++;
      // Skip title.
      if (process_line_no == 1) {
        continue;
      }
      MemoryBlock block(line);
      MS_EXCEPTION_IF_CHECK_FAIL(block.start_time_stamp >= cur_time_stamp,
                                 "Invalid memory block, line no : " + std::to_string(process_line_no));
      void *addr = mem_manager->MallocMemFromMemPool(block.size, block.stream_id, false, block.IsPersistent());
      // Record and compare peak value.
      size_t cur_peak = mem_manager->GetUsedMemPeakStatistics();
      if (block.actual_peak_mem != cur_peak) {
        MS_LOG(WARNING) << "Process line : " << process_line_no << " block.actual_peak_mem : " << block.actual_peak_mem
                        << " is not equal to cur peak : " << cur_peak << ".";
      }
      to_free_mems_[block.end_time_stamp] = addr;
      cur_time_stamp = block.start_time_stamp;
      for (auto iter = to_free_mems_.begin(); iter != to_free_mems_.end();) {
        if (iter->first > block.start_time_stamp) {
          break;
        }
        mem_manager->FreeMemFromMemPool(iter->second);
        iter = to_free_mems_.erase(iter);
      }
    }
    for (auto iter = to_free_mems_.begin(); iter != to_free_mems_.end();) {
      mem_manager->FreeMemFromMemPool(iter->second);
      iter = to_free_mems_.erase(iter);
    }
  }

 private:
  device::DeviceContext *device_context_;
  std::map<size_t, void *> to_free_mems_;
};

void MemoryReplay(const std::string &file_path) {
  MemoryReplayProcesser memory_replay_processer;
  memory_replay_processer(file_path);
}

void RegMemory(py::module *m) {
  (void)m->def("_memory_stats", &mindspore::hal::MemoryStats, "Get memory pool's statistics.");
  (void)m->def("_reset_max_mem_reserved", &mindspore::hal::ResetMaxMemoryReserved,
               "Reset the maximum recorded memory reserved.");
  (void)m->def("_reset_max_mem_allocated", &mindspore::hal::ResetMaxMemoryAllocated,
               "Reset the maximum recorded memory allocated.");
  (void)m->def("_empty_cache", &mindspore::hal::EmptyCache, "Empty memory pool cache.");
  (void)m->def("_memory_replay", &mindspore::hal::MemoryReplay, py::arg("file_path"), "Memory replay.");
}
}  // namespace hal
}  // namespace mindspore
