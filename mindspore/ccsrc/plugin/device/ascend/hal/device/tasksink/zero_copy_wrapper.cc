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

#include "plugin/device/ascend/hal/device/tasksink/zero_copy_wrapper.h"

#include <vector>
#include <map>
#include <algorithm>
#include "runtime/device/kernel_info.h"
#include "external/acl/acl_rt.h"
#include "plugin/device/ascend/hal/device/ge_runtime/model_runner.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "ir/tensor.h"
#include "plugin/device/ascend/hal/device/tasksink/task_generator.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace tasksink {
using TaskPtr = std::shared_ptr<ge::model_runner::Task>;
namespace {
bool IsForwardOutputValueNode(const AnfNodePtr &input) {
  if (input->isa<ValueNode>()) {
    auto value_node = input->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(value_node);
    auto value = value_node->value();
    MS_EXCEPTION_IF_NULL(value);
    if (value->isa<tensor::Tensor>()) {
      auto tensor = value->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(tensor);
      if (tensor->is_forward_output()) {
        return true;
      }
    }
  }
  return false;
}

bool CheckTaskValid(const CNodePtr &node, const std::vector<void *> &args_datas) {
  bool task_valid = true;
  // Check input/output/workspace
  auto input_addrs = TaskGenerator::GetTaskInput(node);
  auto output_addrs = TaskGenerator::GetTaskOutput(node);
  auto workspace_addrs = TaskGenerator::GetTaskWorkspace(node);

  std::vector<AddressPtr> node_addresses;
  std::move(input_addrs.begin(), input_addrs.end(), std::back_inserter(node_addresses));
  std::move(output_addrs.begin(), output_addrs.end(), std::back_inserter(node_addresses));
  std::move(workspace_addrs.begin(), workspace_addrs.end(), std::back_inserter(node_addresses));

  if (node_addresses.size() != args_datas.size()) {
    MS_LOG(ERROR) << "Check failed, Node " << node->UniqueName() << " total addr size " << node_addresses.size()
                  << " is not equal to " << args_datas.size();
    return false;
  }

  for (size_t i = 0; i < node_addresses.size(); ++i) {
    auto node_address = node_addresses[i];
    MS_EXCEPTION_IF_NULL(node_address);
    if (node_address->addr != args_datas[i]) {
      MS_LOG(ERROR) << "Node " << node->UniqueName() << " addr " << node_address->addr << " not equal to addr of task "
                    << args_datas[i];
      task_valid = false;
    }
  }

  return task_valid;
}
}  // namespace

bool ZeroCopyTask::UpdateArgs(void *stream) {
  auto node = anf_node_.lock();
  if (node->isa<Parameter>()) {
    auto kernel_info = dynamic_cast<KernelInfo *>(node->kernel_info());
    MS_EXCEPTION_IF_NULL(kernel_info);
    auto parameter_address = kernel_info->GetOutputAddr(0);
    MS_EXCEPTION_IF_NULL(parameter_address);
    device_ptr_ = parameter_address->GetMutablePtr();
  } else if (node->isa<ValueNode>()) {
    auto value_node = node->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(value_node);
    auto value = value_node->value();
    auto tensor = value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    auto value_node_address = tensor->device_address();
    MS_EXCEPTION_IF_NULL(value_node_address);
    device_ptr_ = value_node_address->GetMutablePtr();
  } else {
    MS_LOG(ERROR) << "Not support update task args for " << node->DebugString();
    return false;
  }

  if (device_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Device address ptr is null, node " << node->DebugString();
    return false;
  }

  if (device_ptr_ == previous_ptr_) {
    MS_LOG(DEBUG) << "No need to update task of " << node->DebugString();
    return true;
  }

  auto ret = aclrtMemcpyAsync(static_cast<uint8_t *>(args_base_) + args_offset_, sizeof(void *), &device_ptr_,
                              sizeof(void *), ACL_MEMCPY_HOST_TO_DEVICE, stream);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Node " << node->DebugString() << " aclrtMemcpy failed, ret " << ret;
    return false;
  }

  previous_ptr_ = device_ptr_;
  MS_LOG(INFO) << "Update task " << task_name_ << " input " << node->DebugString() << " device_ptr " << device_ptr_
               << " success";
  return true;
}

ZeroCopyWrapper ZeroCopyWrapper::GenerateZeroCopyWrapper(const session::KernelGraph &graph) {
  std::vector<ZeroCopyTaskPtr> zero_copy_tasks;

  auto task_lists = ge::model_runner::ModelRunner::Instance().GetTaskList(graph.graph_id());
  std::map<std::string, TaskPtr> op_name_to_task;
  std::transform(task_lists.begin(), task_lists.end(), std::inserter(op_name_to_task, op_name_to_task.end()),
                 [](const TaskPtr &task) { return std::make_pair(task->task_name(), task); });

  auto nodes = graph.execution_order();
  for (auto &node : nodes) {
    if (common::AnfAlgo::IsNonTaskOp(node)) {
      MS_LOG(INFO) << "Skip generate ZeroCopyTask for NonTaskOp " << node->fullname_with_scope();
      continue;
    }
    auto kernel_type = AnfAlgo::GetKernelType(node);
    if (kernel_type != KernelType::TBE_KERNEL && kernel_type != KernelType::AICPU_KERNEL) {
      MS_LOG(INFO) << "Skip generate ZeroCopyTask for " << node->fullname_with_scope();
      continue;
    }

    auto op_name = node->UniqueName();
    auto iter = op_name_to_task.find(op_name);
    if (iter == op_name_to_task.end()) {
      MS_LOG(EXCEPTION) << "Cannot found task of op " << op_name;
    }

    auto task = iter->second;
    MS_EXCEPTION_IF_NULL(task);
    auto input_num = common::AnfAlgo::GetInputTensorNum(node);
    for (size_t i = 0; i < input_num; ++i) {
      auto input_index_in_graph = AnfAlgo::GetInputIndexInGraph(node, i);
      auto input = common::AnfAlgo::GetPrevNodeOutput(node, input_index_in_graph, true).first;
      MS_LOG(INFO) << "Node " << node->fullname_with_scope() << " input is " << input->DebugString();
      if (input->isa<Parameter>() || IsForwardOutputValueNode(input)) {
        zero_copy_tasks.emplace_back(
          std::make_shared<tasksink::ZeroCopyTask>(input, task->Args(), i * sizeof(void *), task->task_name()));
        MS_LOG(INFO) << "Generate ZeroCopyTask for " << node->fullname_with_scope() << " input " << i << " args "
                     << task->Args() << " task_name " << task->task_name();
      }
    }
  }

  return ZeroCopyWrapper(zero_copy_tasks);
}

bool ZeroCopyWrapper::UpdateTaskArgs(void *stream) const {
  for (auto &zero_copy_info : zero_copy_tasks_) {
    if (!zero_copy_info->UpdateArgs(stream)) {
      MS_LOG(ERROR) << "Update task args failed";
      return false;
    }
  }
  return true;
}

bool ZeroCopyWrapper::CheckRtModelValid(const session::KernelGraph &graph) {
  auto graph_id = graph.graph_id();
  auto tasks = ge::model_runner::ModelRunner::Instance().GetTaskList(graph_id);
  std::map<std::string, TaskPtr> op_name_to_task;
  std::transform(tasks.begin(), tasks.end(), std::inserter(op_name_to_task, op_name_to_task.end()),
                 [](const TaskPtr &task) { return std::make_pair(task->task_name(), task); });

  auto nodes = graph.execution_order();
  bool task_valid = true;
  for (const auto &node : nodes) {
    if (common::AnfAlgo::IsNonTaskOp(node)) {
      continue;
    }

    auto unique_name = node->UniqueName();
    if (AnfAlgo::GetKernelType(node) != KernelType::AICPU_KERNEL &&
        AnfAlgo::GetKernelType(node) != KernelType::TBE_KERNEL) {
      MS_LOG(INFO) << "Not aicpu or tbe task " << unique_name << ", skip check";
      continue;
    }

    auto iter = op_name_to_task.find(unique_name);
    if (iter == op_name_to_task.end()) {
      MS_LOG(ERROR) << "Cannot found task of op " << unique_name;
      task_valid = false;
      continue;
    }

    auto task = iter->second;
    if (task->task_name() != unique_name) {
      MS_LOG(ERROR) << "task name " << task->task_name() << " not equal to cnode " << unique_name;
      return false;
    }

    auto task_args = task->Args();
    auto task_size = task->ArgsSize();
    if (task_size == 0) {
      // For example InitDataSet (AiCpu kernel).
      MS_LOG(INFO) << "task name " << task->task_name() << " task_size is 0";
      continue;
    }
    std::vector<void *> args_datas(task_size / sizeof(void *), nullptr);
    if (aclrtMemcpy(args_datas.data(), task_size, task_args, task_size, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtMemcpy failed, task " << task->task_name() << " task_size " << task_size;
      return false;
    }

    if (!CheckTaskValid(node, args_datas)) {
      task_valid = false;
    }
  }
  return task_valid;
}
}  // namespace tasksink
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
