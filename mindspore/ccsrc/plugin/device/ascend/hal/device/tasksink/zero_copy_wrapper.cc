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
bool ZeroCopyInfo::UpdateArgs(void *stream) {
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
  auto task_lists = ge::model_runner::ModelRunner::Instance().GetTaskList(graph.graph_id());
  auto nodes = graph.execution_order();

  std::vector<ZeroCopyInfoPtr> zero_copy_infos;

  size_t task_index = 0;
  for (auto &node : nodes) {
    if (common::AnfAlgo::IsNonTaskOp(node)) {
      continue;
    }
    auto kernel_type = AnfAlgo::GetKernelType(node);
    if (kernel_type != KernelType::TBE_KERNEL && kernel_type != KernelType::AICPU_KERNEL) {
      ++task_index;
      continue;
    }
    auto task = task_lists.at(task_index);
    MS_EXCEPTION_IF_NULL(task);
    if (task->task_name() != node->UniqueName()) {
      MS_LOG(EXCEPTION) << "Generate zero copy task failed, task_name " << task->task_name() << " task_index "
                        << task_index << " node " << node->UniqueName();
    }
    ++task_index;
    auto input_num = common::AnfAlgo::GetInputTensorNum(node);
    for (size_t i = 0; i < input_num; ++i) {
      auto input_index_in_graph = AnfAlgo::GetInputIndexInGraph(node, i);
      auto input = common::AnfAlgo::GetPrevNodeOutput(node, input_index_in_graph, true).first;
      MS_LOG(INFO) << "Node " << node->fullname_with_scope() << " input is " << input->DebugString();
      if (input->isa<Parameter>()) {
        zero_copy_infos.emplace_back(
          std::make_shared<tasksink::ZeroCopyInfo>(input, task->Args(), i * sizeof(void *), task->task_name()));
        MS_LOG(INFO) << "Generate ZeroCopyInfo for " << node->fullname_with_scope() << " input " << i << " args "
                     << task->Args() << " task_name " << task->task_name();
      }
      if (input->isa<ValueNode>()) {
        auto value_node = input->cast<ValueNodePtr>();
        MS_EXCEPTION_IF_NULL(value_node);
        auto value = value_node->value();
        MS_EXCEPTION_IF_NULL(value);
        if (value->isa<tensor::Tensor>()) {
          auto tensor = value->cast<tensor::TensorPtr>();
          MS_EXCEPTION_IF_NULL(tensor);
          if (tensor->is_forward_output()) {
            zero_copy_infos.emplace_back(
              std::make_shared<tasksink::ZeroCopyInfo>(input, task->Args(), i * sizeof(void *), task->task_name()));
            MS_LOG(INFO) << "Generate ZeroCopyInfo for " << node->fullname_with_scope() << " input " << i << " args "
                         << task->Args() << " task_name " << task->task_name();
          }
        }
      }
    }
  }

  return ZeroCopyWrapper(zero_copy_infos);
}

bool ZeroCopyWrapper::UpdateTaskArgs(void *stream) const {
  for (auto &zero_copy_info : zero_copy_infos_) {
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

  auto nodes = graph.execution_order();
  size_t task_index = 0;
  bool task_valid = true;
  for (const auto &node : nodes) {
    if (common::AnfAlgo::IsNonTaskOp(node)) {
      continue;
    }

    auto unique_name = node->UniqueName();
    if (AnfAlgo::GetKernelType(node) != KernelType::AICPU_KERNEL &&
        AnfAlgo::GetKernelType(node) != KernelType::TBE_KERNEL) {
      MS_LOG(DEBUG) << "Not aicpu or tbe task " << unique_name << ", skip check";
      ++task_index;
      continue;
    }

    if (task_index >= tasks.size()) {
      MS_LOG(ERROR) << "task_index is " << task_index << " out of range " << tasks.size();
      return false;
    }
    auto task = tasks.at(task_index);
    if (task->task_name() != unique_name) {
      MS_LOG(ERROR) << "task name " << task->task_name() << " not equal to cnode " << unique_name;
      return false;
    }

    auto task_args = task->Args();
    auto task_size = task->ArgsSize();
    if (task_size == 0) {
      MS_LOG(INFO) << "task name " << task->task_name() << " task_size is 0";
      continue;
    }
    std::vector<void *> host_args(task_size / sizeof(void *), nullptr);
    if (aclrtMemcpy(host_args.data(), task_size, task_args, task_size, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtMemcpy failed, task " << task->task_name() << " task_size " << task_size;
      return false;
    }

    // Check input/output/workspace
    auto input_addrs = TaskGenerator::GetTaskInput(node);
    auto output_addrs = TaskGenerator::GetTaskOutput(node);
    auto workspace_addrs = TaskGenerator::GetTaskWorkspace(node);
    auto node_addrs_size = input_addrs.size() + output_addrs.size() + workspace_addrs.size();
    if (node_addrs_size != host_args.size()) {
      MS_LOG(ERROR) << "Node " << unique_name << " total addr size " << node_addrs_size << " is not equal to "
                    << host_args.size();
      return false;
    }

    size_t host_args_index = 0;
    for (const auto &input_addr : input_addrs) {
      if (host_args.at(host_args_index) != input_addr->addr) {
        MS_LOG(ERROR) << "Node " << unique_name << " input addr " << input_addr->addr << " rtModel task addr "
                      << host_args.at(host_args_index) << " args index " << host_args_index;
        task_valid = false;
      }
      ++host_args_index;
    }

    for (const auto &output_addr : output_addrs) {
      if (host_args.at(host_args_index) != output_addr->addr) {
        MS_LOG(ERROR) << "Node " << unique_name << " output addr " << output_addr->addr << " rtModel task addr "
                      << host_args.at(host_args_index) << " args index " << host_args_index;
        task_valid = false;
      }
      ++host_args_index;
    }

    for (const auto &workspace_addr : workspace_addrs) {
      if (host_args.at(host_args_index) != workspace_addr->addr) {
        MS_LOG(ERROR) << "Node " << unique_name << " output addr " << workspace_addr->addr << " rtModel task addr "
                      << host_args.at(host_args_index) << " args index " << host_args_index;
        task_valid = false;
      }
      ++host_args_index;
    }

    ++task_index;
  }
  return task_valid;
}
}  // namespace tasksink
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
