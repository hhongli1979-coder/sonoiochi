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

#ifndef MINDSPORE_CCSRC_SCHEDULER_LOCAL_SCHEDULER_H_
#define MINDSPORE_CCSRC_SCHEDULER_LOCAL_SCHEDULER_H_

#include <memory>
#include <string>
#include "vm/backend.h"
#include "pipeline/jit/resource.h"

namespace mindspore {
namespace scheduler {
class LocalScheduler {
 public:
  static LocalScheduler *GetInstance() {
    static LocalScheduler scheduler;
    return &scheduler;
  }
  ~LocalScheduler() = default;
  LocalScheduler(const LocalScheduler &) = delete;
  LocalScheduler &operator=(const LocalScheduler &) = delete;

  void LaunchSpecifiedGraph(const std::string &id) const;

 private:
  LocalScheduler() = default;
};

using LocalSchedulerPtr = std::shared_ptr<LocalScheduler>;
}  // namespace scheduler
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_SCHEDULER_LOCAL_SCHEDULER_H_
