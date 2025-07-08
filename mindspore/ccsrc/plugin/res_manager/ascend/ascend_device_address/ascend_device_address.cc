/**
 * Copyright 2019-2024 Huawei Technologies Co., Ltd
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
#include "plugin/res_manager/ascend/ascend_device_address/ascend_device_address.h"
#include <memory>
#include <vector>
#include <unordered_map>
#include <utility>
#include <set>
#include "graph/types.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "plugin/res_manager/ascend/event/ascend_event.h"
#include "ir/dtype/type.h"
#include "ir/tensor.h"
#include "abstract/utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/ms_device_shape_transfer.h"
#include "runtime/device/res_manager/utils/convert_tensor_utils.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "plugin/res_manager/ascend/hal_manager/ascend_hal_manager.h"
#include "runtime/device/res_manager/hal_res_manager.h"

namespace py = pybind11;
#include "ir/tensor_api.h"
namespace mindspore {
namespace device {
namespace ascend {
namespace {
// Create a mutex for stream.
std::mutex *CreateStreamMutex(const void *stream, std::shared_mutex *shd_mtx,
                              mindspore::HashMap<const void *, std::shared_ptr<std::mutex>> *mtxs_for_streams) {
  MS_EXCEPTION_IF_NULL(stream);
  MS_EXCEPTION_IF_NULL(shd_mtx);
  MS_EXCEPTION_IF_NULL(mtxs_for_streams);

  std::unique_lock<std::shared_mutex> unq_lock(*shd_mtx);
  auto ret_pair = mtxs_for_streams->emplace(stream, std::make_shared<std::mutex>());

  MS_EXCEPTION_IF_NULL(ret_pair.first->second);
  return ret_pair.first->second.get();
}

// Check whether mutex exists for a stream.
std::pair<bool, std::mutex *> CheckStreamMutexExist(
  const void *stream, const mindspore::HashMap<const void *, std::shared_ptr<std::mutex>> &mtxs_for_streams,
  std::shared_mutex *shd_mtx) {
  MS_EXCEPTION_IF_NULL(stream);
  MS_EXCEPTION_IF_NULL(shd_mtx);
  std::shared_lock<std::shared_mutex> shd_lock(*shd_mtx);
  auto iter = mtxs_for_streams.find(stream);
  if (iter != mtxs_for_streams.end()) {
    MS_EXCEPTION_IF_NULL(iter->second);
    return std::make_pair(true, iter->second.get());
  }
  return std::make_pair(false, nullptr);
}

std::lock_guard<std::mutex> LockRuntime(const void *stream) {
  MS_EXCEPTION_IF_NULL(stream);
  // Read-write lock for accessing mtxs_for_streams map.
  // When the lock of each stream is created, mtxs_for_streams can be accessed concurrently to improve performance.
  static std::shared_mutex shd_mtx;
  static mindspore::HashMap<const void *, std::shared_ptr<std::mutex>> mtxs_for_streams;

  std::mutex *stream_mtx = nullptr;
  // Check whether mutex exists for a stream.
  std::pair<bool, std::mutex *> ret_pair = CheckStreamMutexExist(stream, mtxs_for_streams, &shd_mtx);
  if (ret_pair.first) {
    stream_mtx = ret_pair.second;
  } else {
    // Create a mutex for stream.
    stream_mtx = CreateStreamMutex(stream, &shd_mtx, &mtxs_for_streams);
  }

  MS_EXCEPTION_IF_NULL(stream_mtx);
  return std::lock_guard<std::mutex>(*stream_mtx);
}

void SetContextForce() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  AscendHalManager::GetInstance().SetContextForce(device_id);
}

bool SyncStreamUtils() {
  SetContextForce();
  std::set<aclrtStream> except_streams;
  if (AscendStreamMng::GetInstance().default_stream() != nullptr) {
    // cppcheck-suppress unreadVariable
    auto lock = LockRuntime(AscendStreamMng::GetInstance().default_stream());
    if (!AscendStreamMng::GetInstance().SyncStream(AscendStreamMng::GetInstance().default_stream())) {
      MS_LOG(ERROR) << "Sync default stream failed.";
      return false;
    }
    (void)except_streams.insert(AscendStreamMng::GetInstance().default_stream());
  }
  if (AscendStreamMng::GetInstance().communication_stream() != nullptr) {
    // cppcheck-suppress unreadVariable
    auto lock = LockRuntime(AscendStreamMng::GetInstance().communication_stream());
    if (!AscendStreamMng::GetInstance().SyncStream(AscendStreamMng::GetInstance().communication_stream())) {
      MS_LOG(ERROR) << "Sync default stream failed.";
      return false;
    }
    (void)except_streams.insert(AscendStreamMng::GetInstance().communication_stream());
  }

  // Sync all stream except stream_ and communication_stream_.
  if (!AscendStreamMng::GetInstance().SyncExceptStreamsInList(except_streams)) {
    MS_LOG(ERROR) << "Sync except streams failed.";
    return false;
  }
  return true;
}
}  // namespace
const auto kFloat16Bytes = 2;
const auto kFloatBytes = sizeof(float);
const auto kFloat64Bytes = 8;
static std::recursive_mutex transdata_mutx;

#if defined(RT_MEMORY_P2PDMA)
static std::mutex dma_lock;
#endif

bool IsUseTransDataTypeFormat(const std::pair<std::string, std::string> &type_format) {
  static const std::set<std::pair<std::string, std::string>> use_trans_data = {
    std::make_pair("float16", mindspore::kOpFormat_NC1HWC0), std::make_pair("float32", mindspore::kOpFormat_NC1HWC0),
    std::make_pair("bool", mindspore::kOpFormat_NC1HWC0),    std::make_pair("float32", mindspore::kOpFormat_FRAC_Z),
    std::make_pair("float16", mindspore::kOpFormat_FRAC_Z),  std::make_pair("float16", mindspore::kOpFormat_FRAC_NZ),
    std::make_pair("float32", mindspore::kOpFormat_FRAC_NZ), std::make_pair("int32", mindspore::kOpFormat_FRAC_NZ),
    std::make_pair("float16", mindspore::kOpFormat_NHWC),    std::make_pair("float32", mindspore::kOpFormat_NHWC),
    std::make_pair("int8", mindspore::kOpFormat_NHWC),       std::make_pair("int16", mindspore::kOpFormat_NHWC),
    std::make_pair("int32", mindspore::kOpFormat_NHWC),      std::make_pair("int64", mindspore::kOpFormat_NHWC),
    std::make_pair("uint8", mindspore::kOpFormat_NHWC),      std::make_pair("uint16", mindspore::kOpFormat_NHWC),
    std::make_pair("uint32", mindspore::kOpFormat_NHWC),     std::make_pair("uint64", mindspore::kOpFormat_NHWC),
    std::make_pair("float16", mindspore::kOpFormat_HWCN),    std::make_pair("float32", mindspore::kOpFormat_HWCN),
    std::make_pair("int8", mindspore::kOpFormat_HWCN),       std::make_pair("int16", mindspore::kOpFormat_HWCN),
    std::make_pair("int32", mindspore::kOpFormat_HWCN),      std::make_pair("int64", mindspore::kOpFormat_HWCN),
    std::make_pair("uint8", mindspore::kOpFormat_HWCN),      std::make_pair("uint16", mindspore::kOpFormat_HWCN),
    std::make_pair("uint32", mindspore::kOpFormat_HWCN),     std::make_pair("uint64", mindspore::kOpFormat_HWCN)};
  return use_trans_data.find(type_format) != use_trans_data.end();
}

static const std::set<std::string> basic_format = {kOpFormat_NCHW, kOpFormat_DEFAULT, kOpFormat_NCDHW, kOpFormat_ND};

bool IsOpNeedTransFormat(const std::string &format) {
  static const std::set<std::string> op_need_trans_format = {
    kOpFormat_NHWC,    kOpFormat_HWCN,        kOpFormat_NC1HWC0,       kOpFormat_FRAC_Z,   kOpFormat_C1HWNCoC0,
    kOpFormat_FRAC_NZ, kOpFormat_NC1HWC0_C04, kOpFormat_FRACTAL_Z_C04, kOpFormat_NDC1HWC0, kOpFormat_FRACTAL_Z_3D};
  return op_need_trans_format.find(format) != op_need_trans_format.end();
}

void AscendDeviceAddress::SetDevicePtrDeleter() {
  if (!address_common_) {
    return;
  }

  address_common_->pointer_ref_count_->set_deleter([](void *ptr, bool from_mem_pool) {
    if (ptr == nullptr || !from_mem_pool) {
      return;
    }
    AscendMemoryPool::GetInstance().FreeTensorMem(ptr);
  });
}

void AscendDeviceAddress::ClearDeviceMemory() {
  if (GetDevicePtr() != nullptr && from_mem_pool()) {
    AscendMemoryPool::GetInstance().FreeTensorMem(GetDevicePtr());
    SetDevicePtr(nullptr);
  }
}

DeviceAddressPtr AscendDeviceAddress::CloneDeviceAddress() {
  auto clone_device_address = std::make_shared<AscendDeviceAddress>();
  DeviceAddress::CloneDeviceAddress(clone_device_address);
  return clone_device_address;
}

bool BindDeviceToCurrentThread() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  AscendHalManager::GetInstance().SetContext(device_id);
  return true;
}

bool AscendDeviceAddress::SyncDeviceToHost(void *host_ptr, const void *device_ptr, size_t size,
                                           const std::string &device_name, uint32_t device_id, mindspore::Format format,
                                           const ShapeVector &shape, size_t stream_id,
                                           const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(host_ptr);
  MS_EXCEPTION_IF_NULL(device_ptr);
  auto stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  if (stream == nullptr) {
    stream = AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
  }
  MS_ERROR_IF_NULL(stream);

  if (!BindDeviceToCurrentThread()) {
    MS_LOG(WARNING) << "Bind device to current thread failed.";
  }

  if (stream_id != kDefaultStreamIndex) {
    if (!AscendStreamMng::GetInstance().SyncStream(kDefaultStreamIndex)) {
      MS_LOG(ERROR) << "Sync stream failed, stream id: " << kDefaultStreamIndex;
      return false;
    }
  }

  auto ret = CALL_ASCEND_API(aclrtMemcpyAsync, host_ptr, size, device_ptr, size, ACL_MEMCPY_DEVICE_TO_HOST, stream);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Call aclrtMemcpyAsync device to host failed, the error num[" << ret << "]";
    return false;
  }

  if (!AscendStreamMng::GetInstance().SyncStream(stream)) {
    MS_LOG(ERROR) << "Sync stream failed, stream id: " << stream_id;
    return false;
  }
  return true;
}

bool AscendDeviceAddress::SyncHostToDevice(void *device_ptr, const void *host_ptr, size_t size,
                                           const std::string &device_name, uint32_t device_id, mindspore::Format format,
                                           const ShapeVector &shape, size_t stream_id,
                                           const UserDataPtr &user_data) const {
  MS_EXCEPTION_IF_NULL(device_ptr);
  MS_EXCEPTION_IF_NULL(host_ptr);
  auto stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  if (stream == nullptr) {
    stream = AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
  }
  MS_ERROR_IF_NULL(stream);

  if (!BindDeviceToCurrentThread()) {
    MS_LOG(WARNING) << "Bind device to current thread failed.";
  }

  auto ret = CALL_ASCEND_API(aclrtMemcpyAsync, device_ptr, size, host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE, stream);
  if (ret != ACL_SUCCESS) {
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
