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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_MEM_REUSE_MEMORY_CHECKER_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_MEM_REUSE_MEMORY_CHECKER_H_

#include <atomic>
#include <fstream>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <string>
#include <map>
#include <utility>
#include <memory>
#include <thread>
#include <tuple>

#include "utils/log_adapter.h"
#include "include/backend/visible.h"
#include "include/backend/mem_reuse/mem_pool_util.h"

namespace mindspore {
namespace device {
namespace checker {

struct BACKEND_EXPORT Address {
  Address(void *addr, size_t size) : addr_(addr), size_(size) {}

  void *addr_;
  size_t size_;
  uint32_t stream_id_{0};

  std::string ToStr() {
    std::stringstream buffer;
    buffer << addr_ << "#" << size_ << "#" << stream_id_;
    return buffer.str();
  }
};

struct BACKEND_EXPORT CheckerInfo {
  virtual ~CheckerInfo() = default;

  virtual void Dump(std::ofstream &file_stream) = 0;

  virtual std::string InfoType() = 0;

  void SetFileInfo(const std::string &file_name, size_t file_no) {
    file_name_ = file_name;
    file_no_ = file_no;
  }

  std::string file_name_;
  size_t file_no_;
};

struct BACKEND_EXPORT LaunchInfo : public CheckerInfo {
  LaunchInfo(const std::string &kernel_name, uint32_t stream_id, const std::vector<Address *> &inputs,
             const std::vector<Address *> outputs, std::vector<Address *> workspaces)
      : kernel_name_(kernel_name), stream_id_(stream_id), inputs_(inputs), outputs_(outputs), workspaces_(workspaces) {}
  ~LaunchInfo() override = default;

  std::string kernel_name_;
  uint32_t stream_id_;
  std::vector<Address *> inputs_;
  std::vector<Address *> outputs_;
  std::vector<Address *> workspaces_;

  void Dump(std::ofstream &file_stream) override;
  std::string InfoType() override { return "lanunch_info"; }
};

struct BACKEND_EXPORT EventInfo : public CheckerInfo {
  EventInfo(uint32_t stream_id, uint32_t event_type, void *event_ptr)
      : stream_id_(stream_id), event_type_(event_type), event_ptr_(event_ptr) {}
  ~EventInfo() override = default;

  uint32_t stream_id_;
  uint32_t event_type_;  // 0: record, 1: wait
  void *event_ptr_;

  void Dump(std::ofstream &file_stream) override;
  std::string InfoType() override { return "event_info"; }
};

struct BACKEND_EXPORT MemoryInfo : public CheckerInfo {
  MemoryInfo(uint32_t operation_type, Address *addr) : operation_type_(operation_type), addr_(addr) {}
  ~MemoryInfo() override {
    if (addr_ != nullptr) {
      delete addr_;
      addr_ = nullptr;
    }
  }

  uint32_t operation_type_;  // 0: malloc, 1: free;
  Address *addr_;

  void Dump(std::ofstream &file_stream) override;
  std::string InfoType() override { return "memory_info"; }
};

class BACKEND_EXPORT MemoryChecker {
 public:
  ~MemoryChecker();
  static MemoryChecker &GetInstance();
  bool IsEnabled();
  void Init();
  void Clear();

  void TraceLaunchInfo(LaunchInfo *launch_info);
  void TraceMemoryInfo(MemoryInfo *memory_info);
  void TraceEventInfo(EventInfo *event_info);

  void Trace(CheckerInfo *checker_info, const std::string &file_name, size_t file_no);

  bool IsRunning();
  bool IsEmpty();

  std::atomic<size_t> index_;

  memory::mem_pool::Lock lock_;
  bool is_running_ = true;
  std::list<CheckerInfo *> checker_infos_;
  std::thread dump_thread_;
};

bool BACKEND_EXPORT IsEnabled();

#define TRACE(checker_info) MemoryChecker::GetInstance().Trace(checker_info, FILE_NAME, __LINE__);
}  // namespace checker
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_MEM_REUSE_MEMORY_CHECKER_H_
