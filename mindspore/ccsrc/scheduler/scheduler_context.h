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
#ifndef MINDSPORE_SCHEDULER_CONTEXT_H
#define MINDSPORE_SCHEDULER_CONTEXT_H

#include <map>
#include <memory>

namespace mindspore {
namespace scheduler {

class SchedulerContext {
 public:
  ~SchedulerContext() = default;
  SchedulerContext(const SchedulerContext &) = delete;
  SchedulerContext &operator=(const SchedulerContext &) = delete;
  static std::shared_ptr<SchedulerContext> GetInstance();

  void enable_distributed_scheduler(bool enabled);
  bool distributed_scheduler_enabled() const { return distributed_scheduler_enabled_; }

  void set_node_type(int node_type);
  int node_type() const { return node_type_; }

 private:
  SchedulerContext() = default;
  static std::shared_ptr<SchedulerContext> inst_context_;
  // not use Distributed scheduler by default
  bool distributed_scheduler_enabled_{false};
  // scheduler node type :0. scheduler,1:worker
  int node_type_{1};
};

}  // namespace scheduler
}  // namespace mindspore
#endif  // MINDSPORE_SCHEDULER_CONTEXT_H
