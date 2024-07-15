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

#include "pipeline/pynative/grad/function/node_task.h"

#include "func_grad.h"
#include "pipeline/pynative/pynative_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace pynative {
runtime::AsyncRQueue *BackWardRunner::GetRunQueue() {
  if (queue_index_ == 0) {
    ++queue_index_;
    return runtime::Pipeline::Get().frontend_stage().get();
  }
  --queue_index_;
  return runtime::Pipeline::Get().bprop_assist_stage().get();
}

bool BackWardRunner::IsFinish() const { return func_grad_->task_num_ == 0; }

void BackWardRunner::CreateTask(const std::shared_ptr<autograd::Variable> &variable, InputBuffer &&input_buffer) {
  auto task = [this, variable, buffer = std::move(input_buffer)]() {
    Run(variable->func_node(), buffer);
    --func_grad_->task_num_;
    if (IsFinish()) {
      func_grad_->async_variable.is_finished_ = true;
      std::unique_lock<std::mutex> lock(func_grad_->async_variable.task_mutex_);
      func_grad_->async_variable.task_cond_var_->notify_one();
      MS_LOG(DEBUG) << "End BackPropagate";
    }
  };
  auto run_queue = input_buffer.async_r_queue_;
  MS_EXCEPTION_IF_NULL(run_queue);
  run_queue->Push(std::make_shared<BackwardTask>(std::move(task), &func_grad_->async_variable));
  ++func_grad_->task_num_;
}

void BackWardRunner::Run(const autograd::BackwardNodePtr &fn, const InputBuffer &input_buffer) {
  MS_EXCEPTION_IF_NULL(fn);
  MS_LOG(DEBUG) << "Begin calculate op: " << fn->name() << " gradients!";
  auto gradient_in = input_buffer.value_list_;
  MS_LOG(DEBUG) << PyNativeAlgo::Common::PrintDebugInfo(gradient_in, "Begin print gradient in: ");
  // If register hook by weight, and weight in recompute cell.So, hook will execute, which is not expect.
  if (!is_run_recompute_) {
    gradient_in = PyNativeAlgo::AutoGrad::CallBackwardHooks(fn->op_output(), &gradient_in);
  }
  auto gradient_out = fn->CallBackward(gradient_in);
  MS_LOG(DEBUG) << PyNativeAlgo::Common::PrintDebugInfo(gradient_out, "Begin print gradient out: ");

  std::lock_guard<std::mutex> lock_guard(mutex_);
  for (size_t i = 0; i < fn->next_edges().size(); ++i) {
    const auto &next_edge = fn->next_edges()[i];
    const auto &last_variable = next_edge.variable;

    // If network not calculate inputs grad, some op will be pruning, we need skip this op.
    if (!last_variable->is_need_grad()) {
      MS_LOG(DEBUG) << "variable is not need grad, " << last_variable->ToString();
      continue;
    }
    const auto &last_fn = last_variable->func_node();
    const auto &last_gradient = gradient_out[i];
    // If last_gradient is None, It represents that this tensor grad is zeros.
    if (last_gradient->isa<None>()) {
      MS_LOG(DEBUG) << last_variable->ToString() << ", its gradient is kNone!";
      continue;
    }
    last_variable->set_is_need_propagate(true);

    // Check if the next edge can be execute
    bool is_ready = false;
    auto it = func_grad_->dependencies_.find(last_fn.get());
    if (it == func_grad_->dependencies_.end()) {
      MS_LOG(EXCEPTION) << "Can not find dependency for " << last_variable->ToString();
    }
    if (--it->second == 0) {
      func_grad_->dependencies_.erase(it);
      is_ready = true;
    }
    const auto not_ready_it = func_grad_->not_ready_.find(last_fn.get());
    if (not_ready_it == func_grad_->not_ready_.end()) {
      // First meet it
      auto run_queue = GetRunQueue();
      InputBuffer new_input_buffer(
        PyNativeAlgo::AutoGrad::PaddingGradientInput(last_gradient, last_fn->output_size(), next_edge.input_index),
        run_queue);
      if (is_ready) {
        CreateTask(last_variable, std::move(new_input_buffer));
      } else {
        func_grad_->not_ready_.emplace(last_fn.get(), new_input_buffer);
      }
    } else {
      auto &saved_input_buffer = not_ready_it->second;
      func_grad_->AccumalateGradient(last_gradient, next_edge.input_index, &saved_input_buffer.value_list_);
      if (is_ready) {
        CreateTask(last_variable, std::move(saved_input_buffer));
      }
    }
  }
}
}  // namespace pynative
}  // namespace mindspore