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
enum TaskType { kLaunchTask, kExitTask };

class Task {
 public:
  Task() = default;
  virtual ~Task() = default;
  virtual void Run() = 0;
  TaskType task_type_{kLaunchTask};
};

class ExitTask : public Task {
 public:
  ExitTask() { task_type_ = kExitTask; };
  ~ExitTask() override = default;
  void Run() override {}
};

class LaunchTask : public Task {
 public:
  LaunchTask(std::string graph_info, OpRunInfo *op_run_info, std::vector<tensor::TensorPtr> *input_tensors,
             VectorRef *outputs, std::vector<int64_t> tensors_mask,
             std::map<tensor::TensorPtr, session::KernelWithIndex> tensor_to_node,
             std::function<void(const std::string &graph_info, OpRunInfo *op_run_info,
                                std::vector<tensor::TensorPtr> *input_tensors, VectorRef *outputs,
                                const std::vector<int64_t> &tensors_mask,
                                std::map<tensor::TensorPtr, session::KernelWithIndex> tensor_to_node)>
               func)
      : graph_info_(std::move(graph_info)),
        op_run_info_(op_run_info),
        input_tensors_(input_tensors),
        outputs_(outputs),
        tensors_mask_(std::move(tensors_mask)),
        tensor_to_node_(std::move(tensor_to_node)),
        func_(std::move(func)){};
  ~LaunchTask() override = default;
  void Run() override;

 private:
  std::string graph_info_;
  OpRunInfo *op_run_info_;
  std::vector<tensor::TensorPtr> *input_tensors_;
  VectorRef *outputs_;
  std::vector<int64_t> tensors_mask_;
  std::map<tensor::TensorPtr, session::KernelWithIndex> tensor_to_node_;
  std::function<void(const std::string &graph_info, OpRunInfo *op_run_info,
                     std::vector<tensor::TensorPtr> *input_tensors, VectorRef *outputs,
                     const std::vector<int64_t> &tensors_mask,
                     std::map<tensor::TensorPtr, session::KernelWithIndex> tensor_to_node)>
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
}  // namespace session
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_SESSION_LAUNCH_EXECUTOR_H_
