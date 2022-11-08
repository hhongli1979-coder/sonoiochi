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


#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_ASYNC_TASK_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_ASYNC_TASK_H_

#include "backend/graph_compiler/backend.h"
#include "backend/common/session/session_basic.h"

namespace mindspore {
namespace pynative {
namespace async {
enum TaskType {
  kUnknownTask = 0,
  kOpRunTask,
  kConstructBpropTask,
  kOpExitTask,
};
class Task {
 public:
  explicit Task(TaskType task_type, const std::string task_name) : task_type_(task_type), task_name_(task_name) {}
  virtual ~Task() = 0;
  virtual void Run() {}

  TaskType task_type() const { return task_type_; }
  const std::string task_name() { return task_name_; }
 private:
  TaskType task_type_;
  const std::string task_name_;
};

class ConstructBpropTask : public Task {
 public:
  ConstructBpropTask(const std::function<void(void)> &task, const std::string task_name) : Task(kConstructBpropTask, task_name), run_task_(task) {}
  void Run() override;
 private:
  std::function<void(void)> run_task_;
  const std::string task_name_;
};

class ExitTask : public Task {
 public:
  ExitTask() : Task(kOpExitTask, "exit task") {}
  ~ExitTask() override = default;
};
}  // namespace async
}  // namespace pynative
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_ASYNC_TASK_H_
