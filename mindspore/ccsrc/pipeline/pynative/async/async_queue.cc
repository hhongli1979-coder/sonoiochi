/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/async/async_queue.h"

#include "utils/log_adapter.h"
#include "utils/ms_exception.h"

namespace mindspore {
namespace pynative {
namespace async {
AsyncQueue::AsyncQueue() { worker_ = std::make_shared<std::thread>(&AsyncQueue::WorkerLoop, this); }

AsyncQueue::~AsyncQueue() { WorkerJoin(); }

void AsyncQueue::WorkerLoop() {
  while (true) {
    std::shared_ptr<Task> task;
    {
      MS_LOG(DEBUG) << "Wait task in queue";
      std::unique_lock<std::mutex> lock(task_mutex_);
      task_cond_var_.wait(lock, [this]() { return !tasks_.empty(); });
      task = tasks_.front();
    }

    MS_LOG(DEBUG) << "Get task";
    MS_EXCEPTION_IF_NULL(task);
    if (task->task_type() == kOpExitTask) {
      MS_LOG(DEBUG) << "Thread exit";
      return;
    }

    try {
      task->Run();
      std::unique_lock<std::mutex> lock(task_mutex_);
      if (!tasks_.empty()) {
        tasks_.pop();
      }

      if (tasks_.empty()) {
        MS_LOG(DEBUG) << "Task queue empty";
        task_cond_var_.notify_all();
      }
    } catch (const std::exception &e) {
      MS_LOG(ERROR) << "Run task failed, error msg:" << e.what();
      {
        std::unique_lock<std::mutex> lock(task_mutex_);
        std::queue<std::shared_ptr<Task>> empty;
        std::swap(tasks_, empty);
        MsException::Instance().SetException();
        task_cond_var_.notify_all();
      }
    }
  }
}

void AsyncQueue::Push(const std::shared_ptr<Task> &task) {
  std::lock_guard<std::mutex> lock(task_mutex_);
  tasks_.push(task);
  task_cond_var_.notify_all();
}

void AsyncQueue::Pop() {
  std::lock_guard<std::mutex> lock(task_mutex_);
  tasks_.pop();
}

void AsyncQueue::Wait() {
  std::unique_lock<std::mutex> lock(task_mutex_);
  task_cond_var_.wait(lock, [this]() { return tasks_.empty(); });
  MsException::Instance().CheckException();
}

void AsyncQueue::Reset() {
  std::lock_guard<std::mutex> lock(task_mutex_);
  std::queue<std::shared_ptr<Task>> empty;
  std::swap(tasks_, empty);
}

void AsyncQueue::WorkerJoin() {
  try {
    // Avoid worker thread join itself which will cause deadlock
    if (worker_->joinable() && worker_->get_id() != std::this_thread::get_id()) {
      {
        std::lock_guard<std::mutex> lock(task_mutex_);
        auto task = std::make_shared<ExitTask>();
        tasks_.push(task);
        task_cond_var_.notify_all();
        MS_LOG(DEBUG) << "Push exit task and notify all";
      }
      worker_->join();
      MS_LOG(DEBUG) << "Worker join finish";
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "WorkerJoin failed: " << e.what();
  } catch (...) {
    MS_LOG(ERROR) << "WorkerJoin failed";
  }
}
}  // namespace async
}  // namespace pynative
}  // namespace mindspore