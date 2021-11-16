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

#ifndef MINDSPORE_MINDSPORE_CCSRC_VM_PYNATIVE_TASK_MANAGER_H_
#define MINDSPORE_MINDSPORE_CCSRC_VM_PYNATIVE_TASK_MANAGER_H_

#include <vector>
#include <memory>
#include <queue>
#include <map>
#include <string>
#include <utility>
#include "backend/session/kernel_graph.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/hardware/device_context.h"
#include "runtime/framework/graph_scheduler.h"

namespace mindspore::runtime {
class RunOpContext {
 public:
  RunOpContext(std::string actor_info, KernelGraphPtr graph, std::vector<session::KernelWithIndex> output_nodes,
               const session::OpRunInfo &op_run_info, device::DeviceContext *device_context,
               runtime::ActorSet *actor_set)
      : actor_info_(std::move(actor_info)),
        graph_(std::move(graph)),
        output_nodes_(std::move(output_nodes)),
        op_run_info_(op_run_info),
        device_context_(device_context),
        actor_set_(actor_set) {}
  ~RunOpContext() = default;

  const std::string &actor_info() const { return actor_info_; }
  const KernelGraphPtr &graph() const { return graph_; }
  const std::vector<session::KernelWithIndex> &output_nodes() const { return output_nodes_; }
  const session::OpRunInfo &op_run_info() const { return op_run_info_; }
  device::DeviceContext *device_context() const { return device_context_; }
  runtime::ActorSet *actor_set() const { return actor_set_; }

 private:
  std::string actor_info_;
  KernelGraphPtr graph_;
  std::vector<session::KernelWithIndex> output_nodes_;
  session::OpRunInfo op_run_info_;
  device::DeviceContext *device_context_;
  runtime::ActorSet *actor_set_;
};

enum LazyTaskType {
  kUnknowTask = 0,
  kBuildTask,
  kLaunchTask,
};

class LazyTask {
 public:
  explicit LazyTask(LazyTaskType type, std::shared_ptr<RunOpContext> context)
      : type_(type), context_(std::move(context)) {}
  virtual ~LazyTask() = default;
  virtual void Run() = 0;
  const std::shared_ptr<RunOpContext> &context() { return context_; }

 protected:
  LazyTaskType type_;
  std::shared_ptr<RunOpContext> context_;
};

class BuildTask : public LazyTask {
 public:
  explicit BuildTask(std::shared_ptr<RunOpContext> context) : LazyTask(LazyTaskType::kBuildTask, std::move(context)) {}
  ~BuildTask() override = default;
  // Parallel build
  void Run() override {}
};

class LaunchTask : public LazyTask {
 public:
  explicit LaunchTask(std::shared_ptr<RunOpContext> context)
      : LazyTask(LazyTaskType::kLaunchTask, std::move(context)) {}
  ~LaunchTask() override = default;
  void Run() override {}
};

class LazyTaskManager {
 public:
  static LazyTaskManager &GetInstance() {
    static LazyTaskManager instance;
    return instance;
  }

  class ExecuteGuard {
   public:
    ExecuteGuard() { LazyTaskManager::GetInstance().executing_ = true; }
    ~ExecuteGuard() { LazyTaskManager::GetInstance().executing_ = false; }
  };

  void Init(const std::function<void()> &execute_all);
  const std::vector<std::shared_ptr<LazyTask>> &GetAllBuildTasks() const { return build_tasks_; }
  const std::queue<std::shared_ptr<LazyTask>> &GetAllLaunchTasks() const { return launch_tasks_; }
  void ClearAllBuildTasks() { build_tasks_.clear(); }
  void Reset();
  void ClearAllResources();
  void ExecuteRemainingTasks();

  void PushBuildTask(const std::shared_ptr<LazyTask> &build_task) { build_tasks_.push_back(build_task); }
  void PushLaunchTask(const std::shared_ptr<LazyTask> &launch_task) { launch_tasks_.push(launch_task); }
  void PopLaunchTask() { launch_tasks_.pop(); }
  [[nodiscard]] bool QueueEmpty() const { return launch_tasks_.empty() && build_tasks_.empty(); }
  [[nodiscard]] bool QueueFull() const {
    return build_tasks_.size() > kMaxQueueSize || launch_tasks_.size() > kMaxQueueSize;
  }
  [[nodiscard]] bool inited() const { return inited_; }

 private:
  LazyTaskManager() = default;
  ~LazyTaskManager() = default;
  DISABLE_COPY_AND_ASSIGN(LazyTaskManager);
  std::vector<std::shared_ptr<LazyTask>> build_tasks_;
  std::queue<std::shared_ptr<LazyTask>> launch_tasks_;
  std::function<void()> execute_all_{nullptr};
  inline static size_t kMaxQueueSize = 100;
  bool executing_{false};
  bool inited_{false};
};
}  // namespace mindspore::runtime
#endif  // MINDSPORE_MINDSPORE_CCSRC_VM_PYNATIVE_TASK_MANAGER_H_
