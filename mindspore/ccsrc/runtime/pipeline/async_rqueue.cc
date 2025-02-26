/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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

#include "runtime/pipeline/async_rqueue.h"

#include <utility>
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
#include "include/common/utils/signal_util.h"
#endif
#include "runtime/runtime_conf/thread_bind_core.h"
#include "utils/log_adapter.h"
#include "utils/ms_exception.h"
#include "include/common/profiler.h"

#include "utils/profile.h"

#include <pthread.h>

namespace mindspore {
namespace runtime {
constexpr size_t kThreadNameThreshold = 15;
thread_local kThreadWaitLevel current_level_{kThreadWaitLevel::kLevelUnknown};

AsyncRQueue::~AsyncRQueue() {
  try {
    WorkerJoin();
  } catch (const std::exception &e) {
    MS_LOG(INFO) << "WorkerJoin failed, error msg:" << e.what();
  }
}

void AsyncRQueue::SetThreadName() const {
// Set thread name for gdb debug
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
  (void)pthread_setname_np(pthread_self(), name_.substr(0, kThreadNameThreshold).c_str());
#endif
}

void AsyncRQueue::BindCoreForThread() {
  static auto rt_bind_core_stride_env = common::GetEnv("MS_ENABLE_RT_BIND_CORE_STRIDE");
  size_t stride = 1;
  if (!rt_bind_core_stride_env.empty()) {
    stride = std::stoul(rt_bind_core_stride_env);
  }
  static auto rt_bind_core_offset_env = common::GetEnv("MS_ENABLE_RT_BIND_CORE_OFFSET");
  size_t offset = 0;
  if (!rt_bind_core_offset_env.empty()) {
    offset = std::stoul(rt_bind_core_offset_env);
  }
  static std::map<std::string, int> batch_launch_thread_to_core_idx = {
    {"rt_launch_0", 0}, {"rt_launch_1", 1}, {"rt_launch_2", 2}, {"rt_launch_3", 3}};

  auto &bind_core_manager = ThreadBindCore::GetInstance();
  if (bind_core_manager.is_enable_thread_bind_core_) {
    std::string pre_name = name_.substr(0, 11);
    MS_LOG(INFO) << "Origin thread name: " << name_ << ", pre name: " << pre_name;
    auto iter = batch_launch_thread_to_core_idx.find(pre_name);
    if (iter != batch_launch_thread_to_core_idx.end()) {
      const auto &rt_core_list = bind_core_manager.get_thread_bind_core_list(kBindCoreModule::kMINDDATA);
      if (rt_core_list.empty()) {
        MS_LOG(WARNING) << "Failed to bind thread core as no available core assigned to Pynative threads.";
      } else {
        MS_LOG(WARNING) << "rt core list: " << rt_core_list;
        auto bind_code_index = iter->second * stride + offset;
        std::vector<int> cpu_list = {rt_core_list[bind_code_index]};

        static auto disable_batch_launch_bind_env = common::GetEnv("MS_DISABLE_BATCH_LAUNCH_BIND_CORE");
        if (disable_batch_launch_bind_env != "1") {
          bind_core_manager.bind_thread_core(cpu_list);
          MS_LOG(WARNING) << "The thread: " << name_ << " bind core : " << cpu_list;
        }
      }
      return;
    }

    const auto &core_list = bind_core_manager.get_thread_bind_core_list(kBindCoreModule::kPYNATIVE);
    if (core_list.empty()) {
      MS_LOG(WARNING) << "Failed to bind thread core as no available core assigned to Pynative threads.";
    } else {
      if (const auto it = thread_to_core_idx.find(name_); it != thread_to_core_idx.end()) {
        static auto disable_pynative_bind_env = common::GetEnv("MS_DISABLE_PYNATIVE_BIND_CORE");
        if (disable_pynative_bind_env != "1") {
          bind_core_manager.bind_thread_core({core_list[it->second]});
        }
      }
    }
  }
}

void AsyncRQueue::WorkerLoop() {
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
  // cppcheck-suppress unreadVariable
  SignalGuard sig([](int, siginfo_t *, void *) {
    int this_pid = getpid();
    MS_LOG(WARNING) << "Process " << this_pid << " receive KeyboardInterrupt signal.";
    (void)kill(this_pid, SIGTERM);
  });
#endif

  // Thread init.
  SetThreadName();
  runtime::ProfilerAnalyzer::GetInstance().SetThreadIdToName(std::this_thread::get_id(), name_);
  {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    thread_id_to_wait_level_[std::this_thread::get_id()] = wait_level_;
  }

  BindCoreForThread();

  auto enalbe_rt_thread = common::GetEnv("MS_ENABLE_RT_THREAD_LAUNCH");
  if (name_.find("rt_launch_") != std::string::npos) {
    if (enalbe_rt_thread == "on") {
      if (!affinity_init_) {
        static auto prio_value_env = common::GetEnv("MS_ENABLE_RT_THREAD_PRIORITY");
        int default_value = 99;
        if (!prio_value_env.empty()) {
          default_value = std::stoi(prio_value_env);
        }

        pthread_t tid = pthread_self();

        struct sched_param param;
        int policy;
        auto ret = pthread_getschedparam(tid, &policy, &param);
        if (ret != 0) {
          MS_LOG(ERROR) << "Failed to get sched param for thread: " << name_;
        }
        param.sched_priority = default_value;
        policy = SCHED_RR;
        ret = pthread_setschedparam(tid, policy, &param);
        if (ret != 0) {
          MS_LOG(ERROR) << "Failed to set sched param for thread: " << name_;
        }

        MS_LOG(WARNING) << "Set rqueue" << name_ << " priority to " << param.sched_priority;

        affinity_init_ = true;
      }
    }
    if (enalbe_rt_thread == "always") {
      pthread_t tid = pthread_self();

      struct sched_param param;
      int policy;
      auto ret = pthread_getschedparam(tid, &policy, &param);
      if (ret != 0) {
        MS_LOG(ERROR) << "Failed to get sched param for thread: " << name_;
      }
      param.sched_priority = 99;
      policy = SCHED_RR;
      ret = pthread_setschedparam(tid, policy, &param);
      if (ret != 0) {
        MS_LOG(ERROR) << "Failed to set sched param for thread: " << name_;
      }

      MS_LOG(WARNING) << "Set rqueue" << name_ << " priority to " << param.sched_priority;
    }
  }

  while (true) {
    std::shared_ptr<AsyncTask> task = tasks_queue_.Head();

    MS_LOG(DEBUG) << "Get task";
    MS_EXCEPTION_IF_NULL(task);
    if (task->task_type() == kExitTask) {
      tasks_queue_.Dequeue();
      MS_LOG(DEBUG) << "Thread exit";
      return;
    }

    try {
      task->Run();
      tasks_queue_.Dequeue();
    } catch (const std::exception &e) {
      MS_LOG(INFO) << "Run task failed, error msg:" << e.what();
      {
        MsException::Instance().SetException();
        // MsException is unreliable because it gets modified everywhere.
        auto e_ptr = std::current_exception();
        while (!tasks_queue_.IsEmpty()) {
          auto &t = tasks_queue_.Head();
          if (t->task_type() == kExitTask) {
            break;
          }
          t->SetException(e_ptr);
          tasks_queue_.Dequeue();
        }
      }
    }
  }
}

void AsyncRQueue::Push(const AsyncTaskPtr &task) {
  if (disable_multi_thread_) {
    task->Run();
    return;
  }
  if (worker_ == nullptr) {
    worker_ = std::make_unique<std::thread>(&AsyncRQueue::WorkerLoop, this);
  }

  if (current_level_ == kThreadWaitLevel::kLevelUnknown) {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    current_level_ = thread_id_to_wait_level_[std::this_thread::get_id()];
  }

  if (current_level_ >= wait_level_) {
    MS_LOG(EXCEPTION) << "Cannot push task from thread " << current_level_ << " to queue " << wait_level_;
  }
  tasks_queue_.Enqueue(task);
}

bool AsyncRQueue::CanPush() const {
  if (current_level_ == kThreadWaitLevel::kLevelUnknown) {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    current_level_ = thread_id_to_wait_level_[std::this_thread::get_id()];
  }
  return current_level_ < wait_level_;
}

void AsyncRQueue::Wait() {
  if (worker_ == nullptr) {
    return;
  }
  if (current_level_ == kThreadWaitLevel::kLevelUnknown) {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    current_level_ = thread_id_to_wait_level_[std::this_thread::get_id()];
  }

  if (current_level_ >= wait_level_) {
    MS_LOG(DEBUG) << "No need to wait, current level " << current_level_ << " AsyncQueue name " << name_;
    // Only need to wait the low level thread.
    return;
  }

  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kWait, name_, false,
                                     false);

  MS_LOG(DEBUG) << "Start to wait thread " << name_;
  while (!tasks_queue_.IsEmpty()) {
  }
  MsException::Instance().CheckException();
  MS_LOG(DEBUG) << "End to wait thread " << name_;
}

bool AsyncRQueue::Empty() { return tasks_queue_.IsEmpty(); }

void AsyncRQueue::Clear() {
  {
    if (tasks_queue_.IsEmpty()) {
      return;
    }

    ClearTaskWithException();

    // Avoid to push task after WorkerJoin.
    if (worker_ != nullptr && worker_->joinable()) {
      auto task = std::make_shared<WaitTask>();
      tasks_queue_.Enqueue(task);
    }
  }
  // There is still one task in progress
  Wait();
}

void AsyncRQueue::Reset() {
  {
    if (tasks_queue_.IsEmpty()) {
      return;
    }

    ClearTaskWithException();
    MS_LOG(DEBUG) << "Reset AsyncQueue";
  }
}

void AsyncRQueue::ClearTaskWithException() {
  while (!tasks_queue_.IsEmpty()) {
    auto &t = tasks_queue_.Head();
    t->SetException(std::make_exception_ptr(std::runtime_error("Clean up tasks that are not yet running")));
    tasks_queue_.Dequeue();
  }
}

void AsyncRQueue::WorkerJoin() {
  try {
    if (worker_ == nullptr) {
      return;
    }
    // Avoid worker thread join itself which will cause deadlock
    if (worker_->joinable() && worker_->get_id() != std::this_thread::get_id()) {
      {
        auto task = std::make_shared<ExitTask>();
        tasks_queue_.Enqueue(task);
        MS_LOG(DEBUG) << "Push exit task and notify all";
      }
      worker_->join();
      MS_LOG(DEBUG) << "Worker join finish";
      MsException::Instance().CheckException();
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "WorkerJoin failed: " << e.what();
  } catch (...) {
    MS_LOG(ERROR) << "WorkerJoin failed";
  }
}

void AsyncRQueue::ChildAfterForkPre() {
  thread_id_to_wait_level_.clear();
  current_level_ = kThreadWaitLevel::kLevelUnknown;
}

void AsyncRQueue::ChildAfterFork() {
  MS_LOG(DEBUG) << "AsyncQueue " << name_ << " reinitialize after fork";
  if (worker_ != nullptr) {
    MS_LOG(DEBUG) << "Release and recreate worker_.";
    (void)worker_.release();
    worker_ = nullptr;
  }
  MS_LOG(DEBUG) << "AsyncQueue " << name_ << " reinitialize after fork done.";
}

void AsyncRQueue::SetSpin(bool spin) {
  tasks_queue_.set_spin(spin);
  MS_LOG(INFO) << "Thread " << name_ << " is set spin to " << spin;
}
}  // namespace runtime
}  // namespace mindspore
