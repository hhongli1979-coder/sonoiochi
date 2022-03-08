/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_RUN_OP_OP_EXECUTOR_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_RUN_OP_OP_EXECUTOR_H_

#include <vector>
#include <memory>
#include <queue>
#include <map>
#include <string>
#include <set>
#include <utility>
#include "backend/common/session/kernel_graph.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "runtime/hardware/device_context.h"
#include "runtime/graph_scheduler/graph_scheduler.h"
#include "runtime/run_op/op_task.h"

namespace mindspore::runtime {
class OpExecutor {
 public:
  static OpExecutor &GetInstance();

  class ExecuteGuard {
   public:
    ExecuteGuard() { OpExecutor::GetInstance().executing_ = true; }
    ~ExecuteGuard() { OpExecutor::GetInstance().executing_ = false; }
  };

  void Register(const std::function<void()> &callback);
  bool registered() const { return registered_; }

  void PushOpBuildTask(const std::shared_ptr<OpBuildTask> &op_build_task);
  void PushOpRunTask(const std::shared_ptr<OpTask> &op_run_task);
  const std::vector<std::shared_ptr<OpBuildTask>> &GetOpBuildTasks() const { return op_build_tasks_; }
  bool QueueEmpty();
  bool QueueFull();
  void ClearOpBuildTasks();
  void Reset();

  bool ActorInQueue(const std::string &actor_info) const;

  void Wait();
  void WorkerJoin();

 private:
  OpExecutor();
  ~OpExecutor();
  DISABLE_COPY_AND_ASSIGN(OpExecutor);

  void WaitForBuild();
  void WaitForRun();
  void WorkerLoop();
  void ClearRunOpTasks();
  void ClearResources();

  std::vector<std::shared_ptr<OpBuildTask>> op_build_tasks_;
  std::queue<std::shared_ptr<OpTask>> op_run_tasks_;
  std::set<std::string> actor_in_queue_;
  std::function<void()> batch_build_callback_{nullptr};
  inline static size_t kMaxQueueSize = 20;
  bool executing_{false};
  bool registered_{false};
  std::shared_ptr<std::thread> worker_;
  std::mutex task_mutex_;
  std::condition_variable task_cond_var_;
};
}  // namespace mindspore::runtime
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_RUN_OP_OP_EXECUTOR_H_
