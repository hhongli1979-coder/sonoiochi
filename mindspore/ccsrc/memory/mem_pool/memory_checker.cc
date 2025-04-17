/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "include/backend/mem_reuse/memory_checker.h"

#include <chrono>
#include <unistd.h>

#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace checker {
void LaunchInfo::Dump(std::ofstream &file_stream) {
  std::stringstream inputs;
  for (auto &input : inputs_) {
    inputs << input->ToStr() << "|";
  }
  std::stringstream outputs;
  for (auto &output : outputs_) {
    outputs << output->ToStr() << "|";
  }
  std::stringstream workspaces;
  for (auto &workspace : workspaces_) {
    workspaces << workspace->ToStr() << "|";
  }
  file_stream << InfoType() << "," << kernel_name_ << "," << stream_id_ << "," << inputs.str() << "," << outputs.str()
              << "," << workspaces.str() << "," << file_name_ << "," << file_no_ << "\n";
}

void EventInfo::Dump(std::ofstream &file_stream) {
  file_stream << InfoType() << "," << stream_id_ << "," << (event_type_ == 0 ? "record" : "wait") << "," << event_ptr_
              << "," << file_name_ << "," << file_no_ << "\n";
}

void MemoryInfo::Dump(std::ofstream &file_stream) {
  file_stream << InfoType() << "," << operation_type_ << "," << addr_->ToStr() << "," << file_name_ << "," << file_no_
              << "\n";
}

MemoryChecker::~MemoryChecker() {
  lock_.lock();
  is_running_ = false;
  lock_.unlock();
  dump_thread_.join();
}

MemoryChecker &MemoryChecker::GetInstance() {
  static MemoryChecker instance;
  static std::once_flag flag;
  std::call_once(flag, [&]() { instance.Init(); });
  return instance;
}

bool MemoryChecker::IsEnabled() { 
  static bool is_enabled = common::GetEnv("MS_ENABLE_MEMORY_CHECKER") == "1";
  return is_enabled;
}

void MemoryChecker::Init() {
  dump_thread_ = std::thread([&]() {
    auto pid = getpid();
    auto dump_path = memory::mem_pool::GeneratePath((size_t)pid, "memory_checker", "dat");
    std::ofstream dump_file(dump_path);
    try {
      while (IsRunning() || !IsEmpty()) {
        lock_.lock();
        auto checker_infos = std::move(checker_infos_);
        lock_.unlock();
        if (checker_infos.empty()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        }
        for (auto &checker_info : checker_infos) {
          checker_info->Dump(dump_file);
        }
        for (auto &checker_info : checker_infos) {
          delete checker_info;
        }
      }
    } catch (...) {
      dump_file.close();
      return;
    }
    dump_file.close();
  });
}

void MemoryChecker::Clear() {}

void MemoryChecker::TraceLaunchInfo(LaunchInfo *launch_info) {
  memory::mem_pool::LockGuard guard(lock_);
  checker_infos_.push_back(launch_info);
}

void MemoryChecker::TraceMemoryInfo(MemoryInfo *memory_info) {
  memory::mem_pool::LockGuard guard(lock_);
  checker_infos_.push_back(memory_info);
}

void MemoryChecker::TraceEventInfo(EventInfo *event_info) {
  memory::mem_pool::LockGuard guard(lock_);
  checker_infos_.push_back(event_info);
}

void MemoryChecker::Trace(CheckerInfo *checker_info, const std::string &file_name, size_t line_no) {
  MS_LOG(INFO) << "Trace : " << checker_info->InfoType() << ", file_name : " << file_name << ", line no :" << line_no
               << ".";
  checker_info->SetFileInfo(file_name, line_no);
  memory::mem_pool::LockGuard guard(lock_);
  checker_infos_.push_back(checker_info);
}

bool MemoryChecker::IsRunning() {
  memory::mem_pool::LockGuard guard(lock_);
  return is_running_;
}

bool MemoryChecker::IsEmpty() {
  memory::mem_pool::LockGuard guard(lock_);
  return checker_infos_.empty();
}

bool IsEnabled() {
  return MemoryChecker::GetInstance().IsEnabled();
}

}  // namespace checker
}  // namespace device
}  // namespace mindspore
