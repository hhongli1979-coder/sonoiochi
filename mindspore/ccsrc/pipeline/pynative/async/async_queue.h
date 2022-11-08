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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_ASYNC_ASYNC_QUEUE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_ASYNC_ASYNC_QUEUE_H_

#include <queue>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>

#include "pipeline/pynative/async/task.h"

namespace mindspore {
namespace pynative {
namespace async {
class AsyncQueue {
 public:
  AsyncQueue();
  ~AsyncQueue();

  void Push(const std::shared_ptr<Task> &task);
  void Pop();
  void Wait();
  void Reset();

 private:
  void WorkerLoop();
  void WorkerJoin();

  std::queue<std::shared_ptr<Task>> tasks_;
  std::shared_ptr<std::thread> worker_;
  std::mutex task_mutex_;
  std::condition_variable task_cond_var_;
};
}  // namespace async
}  // namespace pynative
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_ASYNC_ASYNC_QUEUE_H_
