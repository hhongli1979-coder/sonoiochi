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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_DEVICE_TASKSINK_ZERO_COPY_WRAPPER_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_DEVICE_TASKSINK_ZERO_COPY_WRAPPER_H_

#include <memory>
#include <utility>
#include <string>
#include "ir/anf.h"
#include "runtime/device/device_address.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace tasksink {
// Update the device address in task without copy data.
// Usually we assume that the address in the task is constant.
// If the address of graph input changed, we need to copy data of graph input tensor to the address of the task.
// In fact, when the operator is executed, the real address is obtained from the task args.
// Task args is a secondary pointer, which stores the input address or output address of the operator.
// If we can update the input address in task args, we can avoid data copying.
class ZeroCopyTask {
 public:
  ZeroCopyTask(AnfNodeWeakPtr anf_node, void *args_base, size_t args_offset, std::string task_name)
      : anf_node_(std::move(anf_node)),
        args_base_(args_base),
        args_offset_(args_offset),
        task_name_(std::move(task_name)) {}
  ~ZeroCopyTask() = default;

  // Update the address in task args
  bool UpdateArgs(void *stream);

 private:
  // Parameter or ValueNode
  AnfNodeWeakPtr anf_node_;
  void *args_base_;
  size_t args_offset_;
  std::string task_name_;
  void *device_ptr_{nullptr};
  void *previous_ptr_{nullptr};
};
using ZeroCopyTaskPtr = std::shared_ptr<ZeroCopyTask>;

class ZeroCopyWrapper {
 public:
  explicit ZeroCopyWrapper(std::vector<ZeroCopyTaskPtr> zero_copy_tasks)
      : zero_copy_tasks_(std::move(zero_copy_tasks)) {}
  ~ZeroCopyWrapper() = default;

  static ZeroCopyWrapper GenerateZeroCopyWrapper(const session::KernelGraph &graph);
  static bool CheckRtModelValid(const session::KernelGraph &graph);

  bool UpdateTaskArgs(void *stream) const;

 private:
  std::vector<ZeroCopyTaskPtr> zero_copy_tasks_;
};
}  // namespace tasksink
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_DEVICE_TASKSINK_ZERO_COPY_WRAPPER_H_
