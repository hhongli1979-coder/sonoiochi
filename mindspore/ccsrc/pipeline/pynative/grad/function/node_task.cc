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
#include "pipeline/pynative/grad/function/func_grad.h"
#include "pipeline/pynative/pynative_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace pynative {
runtime::AsyncRQueue *BackwardRunner::GetRunQueue(bool switch_to_another_thread) {
  if (switch_to_another_thread) {
    return runtime::Pipeline::Get().frontend_stage().get();
  }
  return runtime::Pipeline::Get().bprop_assist_stage().get();
}

bool BackwardRunner::IsFinish() const { return func_grad_->task_num_ == 0; }

void BackwardRunner::CreateTask(const std::shared_ptr<autograd::FuncVariable> &variable, InputBuffer &&input_buffer) {
  auto task = [this, variable, buffer = std::move(input_buffer)]() {
    Run(variable.get(), buffer);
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

void BackwardRunner::Run(autograd::FuncVariable *func_variable, const InputBuffer &input_buffer) {
  MS_EXCEPTION_IF_NULL(func_variable);
  const auto &fn_node = func_variable->func_node();
  MS_LOG(DEBUG) << "Begin calculate op: " << fn_node->name() << " gradients!";
  auto gradient_in = input_buffer.value_list_;
  MS_LOG(DEBUG) << PyNativeAlgo::Common::PrintDebugInfo(gradient_in, "Begin print gradient in: ");
  // If register hook by weight, and weight in recompute cell.So, hook will execute, which is not expect.
  if (!is_run_recompute_) {
    gradient_in = PyNativeAlgo::AutoGrad::CallBackwardHooks(fn_node->op_output(), &gradient_in);
  }
  auto gradient_out = fn_node->CallBackward(gradient_in);
  MS_LOG(DEBUG) << PyNativeAlgo::Common::PrintDebugInfo(gradient_out, "Begin print gradient out: ");

  if (func_variable->is_leaf()) {
    MS_LOG(DEBUG) << "Get leaf node " << func_variable->ToString();
    if (gradient_out.empty() || gradient_out[0]->isa<None>()) {
      MS_LOG(EXCEPTION) << func_variable->ToString() << ", "
                        << (gradient_out.empty() ? "grad is empty" : "grad is kNone");
    }
    auto grad_tensor = gradient_out[0]->cast<tensor::BaseTensorPtr>();
    MS_EXCEPTION_IF_NULL(grad_tensor);
    func_variable->set_grad(grad_tensor);
  }
  PyNativeAlgo::AutoGrad::ReleaseVariableResource(func_variable);

  std::lock_guard<std::mutex> lock_guard(mutex_);
  for (size_t i = 0; i < fn_node->next_edges().size(); ++i) {
    const auto &next_edge = fn_node->next_edges()[i];
    const auto &last_variable = std::dynamic_pointer_cast<autograd::FuncVariable>(next_edge.variable);
    MS_EXCEPTION_IF_NULL(last_variable);

    // If network not calculate inputs grad, some op will be pruning, we need skip this op.
    if (!last_variable->is_need_grad()) {
      MS_LOG(DEBUG) << "func_variable is not need grad, " << last_variable->ToString();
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
    auto it = func_grad_->dependencies_.find(last_variable.get());
    if (it == func_grad_->dependencies_.end()) {
      MS_LOG(EXCEPTION) << "Can not find dependency for " << last_variable->ToString();
    }
    if (--it->second == 0) {
      func_grad_->dependencies_.erase(it);
      is_ready = true;
    }
    const auto not_ready_it = func_grad_->not_ready_.find(last_variable.get());
    if (not_ready_it == func_grad_->not_ready_.end()) {
      // First meet it
      InputBuffer new_input_buffer(
        PyNativeAlgo::AutoGrad::PaddingGradientInput(last_gradient, last_fn->output_size(), next_edge.input_index));
      if (is_ready) {
        // This means that a node with a degree of 0 can be parallel with another thread
        new_input_buffer.async_r_queue_(GetRunQueue(true));
        CreateTask(last_variable, std::move(new_input_buffer));
      } else {
        func_grad_->not_ready_.emplace(last_variable.get(), new_input_buffer);
      }
    } else {
      auto &saved_input_buffer = not_ready_it->second;
      saved_input_buffer.async_r_queue_(GetRunQueue(false));
      func_grad_->AccumalateGradient(last_gradient, next_edge.input_index, &saved_input_buffer.value_list_);
      if (is_ready) {
        CreateTask(last_variable, std::move(saved_input_buffer));
      }
    }
  }
}
}  // namespace pynative
}  // namespace mindspore