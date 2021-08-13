/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "runtime/device/ascend/ascend_driver.h"
#include "utils/log_adapter.h"

namespace mindspore::device::ascend {
void AscendDriver::CreateEvent(AscendDeviceEvent *event) {
  MS_EXCEPTION_IF_NULL(event);
  auto ret = rtEventCreateWithFlag(event, RT_EVENT_TIME_LINE);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "rtEventCreate failed, ret:" << ret;
    event = nullptr;
  }
}

void AscendDriver::DestroyEvent(const AscendDeviceEvent &event) {
  auto ret = rtEventDestroy(event);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "rtEventDestory failed, ret:" << ret;
  }
}

void AscendDriver::RecordEvent(AscendDeviceEvent event, AscendDeviceEvent stream) {
  auto ret = rtEventRecord(event, stream);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "rtEventRecord failed, ret:" << ret;
  }
}

void AscendDriver::SyncEvent(const AscendDeviceEvent &event) {
  auto ret = rtEventSynchronize(event);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "rtEventSynchronize failed, ret:" << ret;
  }
}

void AscendDriver::ElapsedTime(float *cost_time, const AscendDeviceEvent &start, const AscendDeviceEvent &end) {
  auto ret = rtEventElapsedTime(cost_time, start, end);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "rtEventElapsedTime failed, ret:" << ret;
  }
}
}  // namespace mindspore::device::ascend
