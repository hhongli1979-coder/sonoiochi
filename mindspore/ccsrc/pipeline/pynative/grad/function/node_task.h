/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_NODE_TASK_H
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_NODE_TASK_H

#include <utility>
#include "runtime/pipeline/pipeline.h"
#include "pipeline/pynative/grad/variable.h"

namespace mindspore {
namespace pynative {

namespace autograd {
class FuncGrad;
}  // namespace autograd

struct InputBuffer {
  explicit InputBuffer(size_t size) : value_list_(size) {}
  explicit InputBuffer(ValuePtrList &&value_ptr_list, runtime::AsyncRQueue *async_r_queue)
      : value_list_(std::move(value_ptr_list), async_r_queue_(async_r_queue)) {}
  ValuePtrList value_list_;
  runtime::AsyncRQueue *async_r_queue_;
};

class BackWardRunner {
 public:
  BackWardRunner(autograd::FuncGrad *func_grad, bool is_run_recompute)
      : is_run_recompute_(is_run_recompute), func_grad_(func_grad) {}
  runtime::AsyncRQueue *GetRunQueue();
  void Run(const autograd::BackwardNodePtr &fn, const InputBuffer &input_buffer);

 private:
  void CreateTask(const std::shared_ptr<autograd::Variable> &variable, InputBuffer &&input_buffer);
  bool IsFinish() const;
  bool is_run_recompute_{false};
  size_t queue_index_{0};

  std::mutex mutex_;
  autograd::FuncGrad *func_grad_;
};
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_FUNCTION_NODE_TASK_H
