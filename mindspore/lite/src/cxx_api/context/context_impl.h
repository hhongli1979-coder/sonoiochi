/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "mindspore/lite/include/api/context.h"
#include <string>
#include <algorithm>
#include <memory>
#include "include/context.h"
#include "src/common/log_adapter.h"

namespace mindspore::api {
class Context::ContextImpl {
 public:
  ContextImpl()
      : lite_context_(std::shared_ptr<lite::Context>(new (std::nothrow) lite::Context)),
        device_target_("NotSet"),
        device_id_(0) {}
  ~ContextImpl() = default;
  const std::string &GetDeviceTarget() const { return device_target_; }
  void SetDeviceTarget(std::string device_target) { device_target_ = device_target; }
  uint32_t GetDeviceID() const { return device_id_; }
  void SetDeviceID(uint32_t device_id) { device_id_ = device_id; }

  std::shared_ptr<struct lite::Context> GetLiteContext() const { return lite_context_; }

 private:
  friend class ModelImpl;
  std::shared_ptr<struct lite::Context> lite_context_;
  std::string device_target_;
  uint32_t device_id_;
};

}  // namespace mindspore::api
