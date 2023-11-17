/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "extendrt/graph_executor/default_executor.h"

#include <memory>
#include "extendrt/graph_executor/factory.h"
#include "extendrt/execution_plan.h"
#include "litert/mindrt_executor.h"

namespace mindspore::infer {
DefaultExecutor::DefaultExecutor() {
  name_ = "DefaultExecutor";
  execution_plan_ = nullptr;
}

DefaultExecutor::DefaultExecutor(const std::string &name, std::shared_ptr<abstract::ExecutionPlan> execution_plan) {
  name_ = name;
  execution_plan_ = execution_plan;
  auto infer_execution_plan = std::dynamic_pointer_cast<infer::ExecutionPlan>(execution_plan_);
  if (infer_execution_plan == nullptr) {
    MS_LOG(ERROR) << "FlowExecutor::FlowExecutor Not Supported execution plan is passed";
  } else {
    executor_ = std::make_shared<mindspore::lite::MindrtExecutor>(infer_execution_plan->GetInputsMap(),
                                                                  infer_execution_plan->GetOutputsMap());
  }
}

bool DefaultExecutor::Init() {
  auto infer_execution_plan = std::dynamic_pointer_cast<infer::ExecutionPlan>(execution_plan_);
  if (infer_execution_plan == nullptr) {
    MS_LOG(ERROR) << "Not Supported execution plan is passed";
    return false;
  }
  if (!infer_execution_plan->PrepareKernels()) {
    MS_LOG(ERROR) << "Prepare kernels failed";
    return false;
  }
  return true;
}

Status DefaultExecutor::Prepare() {
  if (!Init()) {
    MS_LOG(ERROR) << "Init executor failed";
    return kLiteError;
  }

  if (executor_ == nullptr) {
    MS_LOG(ERROR) << "FlowExecutor::Prepare executor is nullptr";
    return kLiteError;
  }

  if (execution_plan_ == nullptr) {
    MS_LOG(ERROR) << "FlowExecutor::Prepare execution plan is nullptr";
    return kLiteError;
  }

  // only single sub graph will choose this executor
  MS_ASSERT(execution_plan_->ToKernelList().size() == 1);

  auto sub_graph_kernel = execution_plan_->ToKernelList().at(0);
  if (sub_graph_kernel == nullptr) {
    MS_LOG(ERROR) << "sub graph kernel is nullptr";
    return kLiteNullptr;
  }

  if (sub_graph_kernel->Prepare() != RET_OK) {
    MS_LOG(ERROR) << "sub graph kernel prepare failed";
    return kLiteError;
  }

  return kSuccess;
}

Status DefaultExecutor::Execute() {
  if (executor_ == nullptr) {
    MS_LOG(ERROR) << "FlowExecutor::Execute executor is nullptr";
    return kLiteError;
  }
  if (execution_plan_ == nullptr) {
    MS_LOG(ERROR) << "FlowExecutor::Execute execution plan is nullptr";
    return kLiteError;
  }

  // only single sub graph will choose this executor
  MS_ASSERT(execution_plan_->ToKernelList().size() == 1);

  auto sub_graph_kernel = execution_plan_->ToKernelList().at(0);
  if (sub_graph_kernel == nullptr) {
    MS_LOG(ERROR) << "sub graph kernel is nullptr";
    return kLiteNullptr;
  }

  auto sub_graph_inputs = sub_graph_kernel->in_tensors();
  auto user_inputs = execution_plan_->GetInputs();

  // copy data to sub_graph_inputs
  for (size_t i = 0; i < user_inputs.size(); ++i) {
    auto sub_graph_input = sub_graph_inputs.at(i);
    auto user_input = user_inputs.at(i);

    MS_LOG(ERROR) << "EXECUTOR IN DATA: " << user_input->ToString();

    sub_graph_input->set_data(user_input->data());
  }

  auto sub_graph_outputs = sub_graph_kernel->out_tensors();
  auto user_outputs = execution_plan_->GetOutputs();

  // copy data to sub_graph_inputs
  for (size_t i = 0; i < user_outputs.size(); ++i) {
    auto sub_graph_output = sub_graph_outputs.at(i);
    auto user_output = user_outputs.at(i);

    sub_graph_output->set_data(user_output->data());
  }

  if (sub_graph_kernel->Execute() != RET_OK) {
    MS_LOG(ERROR) << "sub graph kernel prepare failed";
    return kLiteError;
  }

  return kSuccess;
}

int DefaultExecutor::Resize(const std::vector<abstract::Tensor *> &inputs,
                            const std::vector<std::vector<int64_t>> &dims) {
  return RET_OK;
}

static std::shared_ptr<infer::abstract::Executor> DefaultGraphExecutorCreator(
  const std::string &name, std::shared_ptr<infer::abstract::ExecutionPlan> execution_plan) {
  auto graph_executor = std::make_shared<DefaultExecutor>(name, execution_plan);
  return graph_executor;
}
REG_GRAPH_EXECUTOR(kDefaultExecutor, DefaultGraphExecutorCreator);
}  // namespace mindspore::infer
