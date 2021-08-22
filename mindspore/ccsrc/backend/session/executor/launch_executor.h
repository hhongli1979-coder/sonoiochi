//
// Created by jojo on 2021/7/23.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_SESSION_LAUNCH_EXECUTOR_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_SESSION_LAUNCH_EXECUTOR_H_

#include <thread>
#include <memory>
#include <mutex>
#include <queue>
#include <map>
#include <functional>
#include <condition_variable>
#include <utility>

#include "backend/session/kernel_graph.h"
#include "backend/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace session {
namespace executor {
enum TaskType { kLaunchTask, kExitTask };

class Task {
 public:
  Task() = default;
  virtual ~Task() = default;
  virtual void Run() = 0;
  TaskType task_type_{kLaunchTask};
};

class LaunchExitTask : public Task {
 public:
  LaunchExitTask() { task_type_ = kExitTask; };
  ~LaunchExitTask() override = default;
  void Run() override {}
};

class LaunchTask : public Task {
 public:
  LaunchTask(size_t unique_build_id, std::string graph_info, bool is_dynamic_shape,
             std::vector<tensor::TensorPtr> input_tensors,
             std::vector<int64_t> tensors_mask,
             std::map<tensor::TensorPtr, session::KernelWithIndex> tensor_to_node,
             std::function<void(size_t unique_build_id, const std::string &graph_info, bool is_dynamic_shape,
                                const std::vector<tensor::TensorPtr> &input_tensors,
                                const std::vector<int64_t> &tensors_mask,
                                const std::map<tensor::TensorPtr, session::KernelWithIndex> &tensor_to_node)>
             func)
      : unique_build_id_(unique_build_id),
        graph_info_(std::move(graph_info)),
        is_dynamic_shape_(is_dynamic_shape),
        input_tensors_(std::move(input_tensors)),
        tensors_mask_(std::move(tensors_mask)),
        tensor_to_node_(std::move(tensor_to_node)),
        func_(std::move(func)) {};
  ~LaunchTask() override = default;
  void Run() override;

 private:
  size_t unique_build_id_;
  std::string graph_info_;
  bool is_dynamic_shape_;
  std::vector<tensor::TensorPtr> input_tensors_;
  std::vector<int64_t> tensors_mask_;
  std::map<tensor::TensorPtr, session::KernelWithIndex> tensor_to_node_;
  std::function<void(size_t unique_build_id, const std::string &graph_info, bool is_dynamic_shape,
                     const std::vector<tensor::TensorPtr> &input_tensors,
                     const std::vector<int64_t> &tensors_mask,
                     const std::map<tensor::TensorPtr, session::KernelWithIndex> &tensor_to_node)>
      func_;
};

class LaunchExecutor {
 public:
  LaunchExecutor();
  ~LaunchExecutor();
  void WorkerLoop();
  void WorkerJoin();
  void WaitAllTaskFinish();
  void RunTask(const std::shared_ptr<Task> &task);

 private:
  std::queue<std::shared_ptr<Task>> ready_tasks_;
  std::shared_ptr<std::thread> worker_;
  std::mutex task_mutex_;
  std::condition_variable task_cond_var_;
};

class ExecutorManager {
 public:
  static ExecutorManager &GetInstance() {
    static ExecutorManager instance;
    return instance;
  }

  void RunTask(const std::shared_ptr<executor::LaunchTask> &task);
  void WaitAllTaskFinish();

 private:
  ExecutorManager();
  ~ExecutorManager();

  std::shared_ptr<LaunchExecutor> executor_;
};
}  // namespace executor
}  // namespace session
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_SESSION_LAUNCH_EXECUTOR_H_
