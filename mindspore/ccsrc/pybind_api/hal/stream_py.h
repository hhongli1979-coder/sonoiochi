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

#ifndef MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_STREAM_PY_H
#define MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_STREAM_PY_H
#include "runtime/hardware/device_context.h"

namespace mindspore {
class StreamPy {
 public:
  StreamPy() = default;
  StreamPy(const int32_t &priority);
  StreamPy(const int32_t &priority, const int32_t &stream_id);
  ~StreamPy() { device_ctx_ = nullptr; }

  bool Query();

  void Synchronize();

  DeviceContext *device_ctx() const {
    MS_EXCEPTION_IF_NULL(device_ctx_);
    return device_ctx_;
  };

  int32_t stream_id() const { return stream_id_; }

 private:
  void InitDeviceInfo();

  std::string device_name_;
  uint32_t device_id_;
  DeviceContext *device_ctx_;
  int32_t stream_id_;
};
using StreamPyPtr = std::shared_ptr<StreamPy>;

}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_STREAM_PY_H
