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

#include "plugin/device/ascend/kernel/hccl/hccl_checker.h"

#include <cmath>
#include <limits>
#include "external/acl/acl_rt.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "plugin/device/ascend/kernel/hccl/hcom_util.h"

namespace mindspore {
namespace kernel {
namespace {
template<typename T>
void Check(void *data, uint32_t count) {
  T *base_addr = reinterpret_cast<T *>(data);
  T max_float = std::numeric_limits<T>::max() / 8;
  for (size_t i = 0; i < count; ++i) {
    auto element = *(base_addr + i);
    if (std::isnan(element)) {
      MS_LOG(ERROR) << "Contain nan, hccl index " << i;
    }
    if (std::isinf(element)) {
      MS_LOG(ERROR) << "Contain inf, hccl index " << i;
    }
    if (element > max_float) {
      MS_LOG(WARNING) << "May overflow " << element << " hccl index " << i;
    }
  }
}
}
void HcclChecker::CheckHcclData(void *addr, uint64_t hccl_count, HcclDataType data_type) {
  // sync all stream
  device::ascend::AscendStreamMng::GetInstance().SyncAllStreams();
  // copy device to host
  uint32_t total_size;
  HcomUtil::GetHcomTypeSize(data_type, &total_size);
  auto host_data = std::vector<uint8_t>(total_size);

  auto ret = aclrtMemcpy(host_data.data(), total_size, addr, total_size, ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "SyncDeviceToHost: aclrtMemcpy mem size[" << total_size << "] fail, ret[" << ret << "]";
    return;
  }

  // convert data and check
  if (data_type == HCCL_DATA_TYPE_FP32) {
    Check<float>(host_data.data(), hccl_count);
  } else if (data_type == HCCL_DATA_TYPE_INT32) {
    Check<int32_t>(host_data.data(), hccl_count);
  } else if (data_type == HCCL_DATA_TYPE_INT8) {
    Check<int8_t>(host_data.data(), hccl_count);
  } else {
    MS_LOG(ERROR) << "Not support hccl data type " << data_type;
  }
}
}  // namespace kernel
}  // namespace mindspore
