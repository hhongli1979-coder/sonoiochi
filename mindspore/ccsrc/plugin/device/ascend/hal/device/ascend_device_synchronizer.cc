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

#include "plugin/device/ascend/hal/device/ascend_device_synchronizer.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "include/common/utils/utils.h"
#include "acl/acl_rt.h"
#include "utils/log_adapter.h"
#include "graph/def_types.h"

namespace mindspore {
namespace device {
namespace ascend {
bool AscendDeviceSynchronizer::SyncDeviceToHost(void *host_ptr, const void *device_ptr, size_t size,
                                                const std::string &device_name, uint32_t device_id,
                                                mindspore::Format format, const ShapeVector &shape, size_t stream_id,
                                                const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(host_ptr);
  MS_EXCEPTION_IF_NULL(device_ptr);
  auto stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  if (stream == nullptr) {
    stream = AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
  }
  MS_ERROR_IF_NULL(stream);

  auto ascend_device_context = DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_name, device_id});
  MS_EXCEPTION_IF_NULL(ascend_device_context);
  if (!ascend_device_context->device_res_manager_->BindDeviceToCurrentThread(false)) {
    MS_LOG(WARNING) << "Bind device to current thread failed.";
  }

  auto ret = aclrtMemcpyAsync(host_ptr, size, device_ptr, size, ACL_MEMCPY_DEVICE_TO_HOST, stream);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Call aclrtMemcpyAsync device to host failed, the error num[" << ret << "]";
    return false;
  }

  if (!AscendStreamMng::GetInstance().SyncStream(stream)) {
    MS_LOG(ERROR) << "Sync stream failed, stream id: " << stream_id;
    return false;
  }
  return true;
}

bool AscendDeviceSynchronizer::SyncHostToDevice(void *device_ptr, const void *host_ptr, size_t size,
                                                const std::string &device_name, uint32_t device_id,
                                                mindspore::Format format, const ShapeVector &shape, size_t stream_id,
                                                const TypeId &type_id, const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(device_ptr);
  MS_EXCEPTION_IF_NULL(host_ptr);
  auto stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  if (stream == nullptr) {
    stream = AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
  }
  MS_ERROR_IF_NULL(stream);

  auto ascend_device_context = DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_name, device_id});
  MS_EXCEPTION_IF_NULL(ascend_device_context);
  if (!ascend_device_context->device_res_manager_->BindDeviceToCurrentThread(false)) {
    MS_LOG(WARNING) << "Bind device to current thread failed.";
  }

  aclError ret;
  if (type_id == kObjectTypeString) {
    size -= 1;
    ge::StringHead head{.addr = sizeof(ge::StringHead), static_cast<int64_t>(size)};
    // sync string head info from device to host
    ret = aclrtMemcpyAsync(device_ptr, sizeof(ge::StringHead), &head, sizeof(ge::StringHead), ACL_MEMCPY_HOST_TO_DEVICE,
                           stream);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Call aclrtMemcpyAsync host to device failed when sync stringhead, the error num[" << ret << "]";
      return false;
    }
    // sync string body (real contents) from device to host
    ret = aclrtMemcpyAsync(static_cast<void *>(static_cast<char *>(device_ptr) + sizeof(ge::StringHead)), size,
                           host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE, stream);
  } else {
    ret = aclrtMemcpyAsync(device_ptr, size, host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE, stream);
  }
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Call aclrtMemcpyAsync device to host failed, the error num[" << ret << "]";
    return false;
  }

  if (!AscendStreamMng::GetInstance().SyncStream(stream)) {
    MS_LOG(ERROR) << "Sync stream failed, stream id: " << stream_id;
    return false;
  }
  return true;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
