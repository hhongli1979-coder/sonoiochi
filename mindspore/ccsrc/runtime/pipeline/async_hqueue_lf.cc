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

#include "runtime/pipeline/async_hqueue_lf.h"

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
#include "include/common/utils/signal_util.h"
#endif
#include "utils/log_adapter.h"
#include "utils/ms_exception.h"
#include "debug/profiler/profiler.h"

namespace mindspore {
namespace runtime {
#ifndef LIKELY
#ifdef _MSC_VER
#define LIKELY(x) (x)
#else
#define LIKELY(x) __builtin_expect(!!(x), 1)
#endif
#endif

constexpr int32_t kTaskQueueSize = 8192;
constexpr size_t kMaxSpinCount = 300000;
constexpr size_t kThreadNameThreshold = 15;

void AsyncHqueueLF::SetThreadName() const {
// Set thread name for gdb debug
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
  (void)pthread_setname_np(pthread_self(), name_.substr(0, kThreadNameThreshold).c_str());
#endif
}

AsyncHqueueLF::~AsyncHqueueLF() {
  try {
    WorkerJoin();
  } catch (const std::exception &e) {
    MS_LOG(INFO) << "WorkerJoin failed, error msg:" << e.what();
  }
}

void AsyncHqueueLF::WorkerLoop() {
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
  // cppcheck-suppress unreadVariable
  SignalGuard sig([](int, siginfo_t *, void *) {
    int this_pid = getpid();
    MS_LOG(WARNING) << "Process " << this_pid << " receive KeyboardInterrupt signal.";
    (void)kill(this_pid, SIGTERM);
  });
#endif

  SetThreadName();
  runtime::ProfilerAnalyzer::GetInstance().SetThreadIdToName(std::this_thread::get_id(), name_);

  while (alive_) {
    auto *task = tasks_queue_.front();
    if (task == nullptr) {
      return;
    }

    try {
      (*task)();
      tasks_queue_.pop();
    } catch (const std::exception &e) {
      MS_LOG(INFO) << "Run task failed, error msg:" << e.what();
      {
        MsException::Instance().SetException();
        // MsException is unreliable because it gets modified everywhere.
        // auto e_ptr = std::current_exception();
        while (!tasks_queue_.empty()) {
          // auto &t = tasks_queue_.Head();
          // if (t->task_type() == kExitTask) {
          //   break;
          // }
          // t->SetException(e_ptr);
          tasks_queue_.pop();
        }
      }
    }
    // cppcheck-suppress unreadVariable
    // if (LIKELY(!tasks_queue_.Empty())) {
    //   auto task = tasks_queue_.Dequeue();
    //   // cppcheck-suppress unreadVariable
    //   if (LIKELY(task != nullptr)) {
    //     // cppcheck-suppress unreadVariable
    //     if (LIKELY(!stop_)) {
    //       // try {
    //       // task->Run();
    //       (*task)();
    //       // } catch (const std::exception &e) {
    //       //   MS_LOG(INFO) << "Grad queue catch excption: " << e.what();
    //       //   e_ptr_ = std::current_exception();
    //       //   stop_ = true;
    //       // }
    //     }
    //     delete task;
    //     spin_count_ = 0;
    //   }
    //   continue;
    // } else {
    //   // if (spin_count_ == 0) {
    //   //   status_.store(kThreadIdle);
    //   // }
    //   // ++spin_count_;
    // }

    // if (spin_count_ == kMaxSpinCount) {
    //   //   std::unique_lock<std::mutex> lock(task_mutex_);
    //   //   status_.store(kThreadIdle);
    //   //   task_cond_var_->wait(lock, [this]() { return !tasks_queue_.Empty() || !alive_; });
    //   spin_count_ = 0;
    // }
    // else {
    //   std::this_thread::yield();
    // }
  }
}

void AsyncHqueueLF::Init() {
  if (init_) {
    return;
  }

  // if (task_cond_var_ == nullptr) {
  //   task_cond_var_ = std::make_unique<std::condition_variable>();
  // }

  worker_ = std::make_unique<std::thread>(&AsyncHqueueLF::WorkerLoop, this);
  init_ = true;
}

void AsyncHqueueLF::Wait() {
  if (worker_ == nullptr) {
    return;
  }
  if (worker_->get_id() == std::this_thread::get_id()) {
    return;
  }
  ProfilerRecorder profiler(ProfilerModule::kRuntime, ProfilerEvent::kWaitTaskFinish, name_);
  while (!tasks_queue_.empty()) {
  }
  // MsException::Instance().CheckException();
}

void AsyncHqueueLF::Clear() {
  // if (status_.load() == kThreadIdle) {
  //   return;
  // }
  // stop_ = true;
  // Wait();
  // stop_ = false;
}

bool AsyncHqueueLF::Empty() { return tasks_queue_.empty(); }

std::thread::id AsyncHqueueLF::thread_id() const {
  MS_EXCEPTION_IF_NULL(worker_);
  return worker_->get_id();
}

void AsyncHqueueLF::WorkerJoin() {
  if (worker_ == nullptr) {
    return;
  }
  Wait();
  {
    // cppcheck-suppress unreadVariable
    // std::lock_guard<std::mutex> lock(task_mutex_);
    alive_ = false;
    tasks_queue_.close();
  }
  // task_cond_var_->notify_one();

  if (worker_->joinable()) {
    worker_->join();
  }
}

void AsyncHqueueLF::ChildAfterFork() {
  MS_LOG(DEBUG) << "AsyncHqueueLF reinitialize after fork.";
  // if (task_cond_var_ != nullptr) {
  //   MS_LOG(DEBUG) << "Release and recreate task_cond_var_.";
  //   (void)task_cond_var_.release();
  //   task_cond_var_ = std::make_unique<std::condition_variable>();
  // }
  if (worker_ != nullptr) {
    MS_LOG(DEBUG) << "Release and recreate worker_.";
    (void)worker_.release();
    worker_ = std::make_unique<std::thread>(&AsyncHqueueLF::WorkerLoop, this);
  }
  MS_LOG(DEBUG) << "AsyncHqueueLF reinitialize after fork done.";
}

void AsyncHqueueLF::ParentBeforeFork() {
  // if (task_cond_var_ != nullptr) {
  //   (void)task_cond_var_.release();
  //   task_cond_var_ = std::make_unique<std::condition_variable>();
  // }
  if (worker_ != nullptr) {
    MS_LOG(DEBUG) << "Release and recreate worker_.";
    (void)worker_.release();
    worker_ = std::make_unique<std::thread>(&AsyncHqueueLF::WorkerLoop, this);
  }
}

}  // namespace runtime
}  // namespace mindspore
