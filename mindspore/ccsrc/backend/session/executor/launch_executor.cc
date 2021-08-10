//
// Created by jojo on 2021/7/23.
//

#include "backend/session/executor/launch_executor.h"

namespace mindspore {
namespace session {
namespace executor {
void LaunchTask::Run() { func_(unique_build_id_, graph_info_, is_dynamic_shape_, input_tensors_, tensors_mask_, tensor_to_node_); }

LaunchExecutor::LaunchExecutor() { worker_ = std::make_shared<std::thread>(&LaunchExecutor::WorkerLoop, this); }

LaunchExecutor::~LaunchExecutor() { WorkerJoin(); }

void LaunchExecutor::WorkerJoin() {
  // Avoid worker thread join itself which will cause deadlock
  if (worker_->joinable() && worker_->get_id() != std::this_thread::get_id()) {
    {
      std::lock_guard<std::mutex> lock(task_mutex_);
      auto task = std::make_shared<executor::LaunchExitTask>();
      ready_tasks_.push(task);
      task_cond_var_.notify_all();
    }
    worker_->join();
  }
}

// Async Run Task
void LaunchExecutor::RunTask(const std::shared_ptr<Task> &task) {
  {
    std::lock_guard<std::mutex> lock(task_mutex_);
    ready_tasks_.push(task);
    MS_LOG(INFO) << "task pushed, ready_tasks_.size:" << ready_tasks_.size();
  }
  task_cond_var_.notify_all();
}

void LaunchExecutor::WorkerLoop() {
  while (true) {
    std::shared_ptr<Task> task;
    {
      std::unique_lock<std::mutex> lock(task_mutex_);
      task_cond_var_.wait(lock, [this] { return !ready_tasks_.empty(); });
      task = ready_tasks_.front();
    }

    if (task->task_type_ == kExitTask) {
      return;
    }
    MS_LOG(INFO) << "start task->Run";
    try {
      task->Run();
    } catch (std::exception &e) {
      MS_LOG(ERROR) << "catch exception:" << e.what();
      MsException::Instance().SetException();
      return;
    }
    MS_LOG(INFO) << "end task->Run";
    ready_tasks_.pop();
    task_cond_var_.notify_all();
    MS_LOG(INFO) << "loop end, ready_tasks_.size:" << ready_tasks_.size();
  }
}

void LaunchExecutor::WaitAllTaskFinish() {
  {
    MS_LOG(INFO) << "start wait";
    std::unique_lock<std::mutex> lock(task_mutex_);
    task_cond_var_.wait(lock, [this] { return ready_tasks_.empty(); });
    MS_LOG(INFO) << "end wait";
  }
}

ExecutorManager::ExecutorManager() { executor_ = std::make_shared<executor::LaunchExecutor>(); }

ExecutorManager::~ExecutorManager() {}

void ExecutorManager::RunTask(const std::shared_ptr<executor::LaunchTask> &task) {
  executor_->RunTask(task);
}

void ExecutorManager::WaitAllTaskFinish() {
  executor_->WaitAllTaskFinish();
}
}  // namespace executor
}  // namespace session
}  // namespace mindspore
