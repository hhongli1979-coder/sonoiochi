/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "runtime/op_builder/op_lazy_builder.h"

namespace mindspore::runtime {
OpLazyBuilder::OpLazyBuilder() { worker_ = std::make_shared<std::thread>(&OpLazyBuilder::WorkerLoop, this); }

OpLazyBuilder::~OpLazyBuilder() {
  try {
    WorkerJoin();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "WorkerJoin failed: " << e.what();
  } catch (...) {
    MS_LOG(ERROR) << "WorkerJoin failed";
  }
}

void OpLazyBuilder::Register(const std::function<void()> &callback) {
  execute_callback_ = callback;
  registered_ = true;
}

void OpLazyBuilder::Reset() {
  ClearAllResources();
  execute_callback_ = nullptr;
  registered_ = false;
}

void OpLazyBuilder::ClearAllResources() {
  op_build_tasks_.clear();
  std::queue<std::shared_ptr<OpTask>> empty;
  std::swap(op_run_tasks_, empty);
}

void OpLazyBuilder::ExecuteRemainingTasks() {
  if (!executing_) {
    ExecuteGuard guard;
    if (execute_callback_ != nullptr) {
      execute_callback_();
      Wait();
    }
  }
}

void OpLazyBuilder::PushOpBuildTask(const std::shared_ptr<OpBuildTask> &op_build_task) {
  op_build_tasks_.push_back(op_build_task);
  MS_LOG(DEBUG) << "Push build task, notify";
}

void OpLazyBuilder::PushOpRunTask(const std::shared_ptr<OpTask> &op_run_task) {
  std::lock_guard<std::mutex> lock(task_mutex_);
  op_run_tasks_.push(op_run_task);
  task_cond_var_.notify_all();
  MS_LOG(DEBUG) << "Push run task, notify";
}

void OpLazyBuilder::PopOpRunTask() {
  std::lock_guard<std::mutex> lock(task_mutex_);
  op_run_tasks_.pop();
  task_cond_var_.notify_all();
}

void OpLazyBuilder::ClearOpBuildTasks() {
  for (auto &task : op_build_tasks_) {
    task->SetBuildReady(true);
  }
  op_build_tasks_.clear();
  MS_LOG(DEBUG) << "Clear build task, notify";
}

bool OpLazyBuilder::QueueEmpty() {
  std::lock_guard<std::mutex> lock(task_mutex_);
  return op_run_tasks_.empty() && op_build_tasks_.empty();
}

bool OpLazyBuilder::QueueFull() {
  std::lock_guard<std::mutex> lock(task_mutex_);
  return op_build_tasks_.size() > kMaxQueueSize;
}

void OpLazyBuilder::WorkerLoop() {
  while (true) {
    std::shared_ptr<OpTask> task;
    {
      MS_LOG(DEBUG) << "Start to wait lock";
      std::unique_lock<std::mutex> lock(task_mutex_);
      task_cond_var_.wait(lock, [this](){ return !op_run_tasks_.empty(); });
      MS_LOG(DEBUG) << "Wait end";
      task = op_run_tasks_.front();
    }
    MS_LOG(DEBUG) << "Get task";
    MS_EXCEPTION_IF_NULL(task);
    if (task->task_type() == kExitTask) {
      MS_LOG(DEBUG) << "Thread exit";
      return;
    }
    try {
      task->Run();
      MS_LOG(DEBUG) << "task Run finish";
      {
        std::unique_lock<std::mutex> lock(task_mutex_);
        op_run_tasks_.pop();
      }
      if (op_run_tasks_.empty()) {
        MS_LOG(DEBUG) << "task queue empty, notify";
        task_cond_var_.notify_all();
      }
    } catch (const std::exception &e) {
      MS_LOG(ERROR) << "Run lazy task failed";
      MsException::Instance().SetException();
    }
  }
}

void OpLazyBuilder::WorkerJoin() {
  // Avoid worker thread join itself which will cause deadlock
  if (worker_->joinable() && worker_->get_id() != std::this_thread::get_id()) {
    {
      std::lock_guard<std::mutex> lock(task_mutex_);
      auto task = std::make_shared<ExitOpTask>();
      op_run_tasks_.push(task);
      task_cond_var_.notify_all();
      MS_LOG(DEBUG) << "Push exit task and notify all";
    }
    worker_->join();
  }
}

void OpLazyBuilder::Wait() {
  std::unique_lock<std::mutex> lock(task_mutex_);
  task_cond_var_.wait(lock, [this]() { return op_run_tasks_.empty(); });
  MS_LOG(DEBUG) << "Wait all task finish";
}

void OpRunTask::Run() {
  auto build_status = future_.get();
  if (!build_status) {
    MS_LOG(EXCEPTION) << "Op build failed, no need to launch.";
  }
  MS_EXCEPTION_IF_NULL(run_);
  run_(context_);
}
}  // namespace mindspore::runtime
