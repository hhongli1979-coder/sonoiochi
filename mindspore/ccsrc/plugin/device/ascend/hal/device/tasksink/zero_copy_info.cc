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

#include "runtime/device/kernel_info.h"
#include "plugin/device/ascend/hal/device/tasksink/zero_copy_info.h"
#include "external/acl/acl_rt.h"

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
}  // namespace tasksink
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
