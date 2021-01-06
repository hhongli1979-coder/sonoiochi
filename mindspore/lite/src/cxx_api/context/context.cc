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
#include <string_view>
#include <algorithm>
#include "include/context.h"
#include "src/cxx_api/context/context_impl.h"
#include "src/common/log_adapter.h"

namespace mindspore::api {
Context &Context::Instance() {
  static Context context;
  return context;
}

const std::string &Context::GetDeviceTarget() const {
  static const std::string empty = "";
  if (impl_ != nullptr) {
    return impl_->GetDeviceTarget();
  }
  return empty;
}

Context &Context::SetDeviceTarget(const std::string &device_target) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return *this;
}

uint32_t Context::GetDeviceID() const {
  MS_LOG(ERROR) << "Unsupported feature.";
  return 0;
}

Context &Context::SetDeviceID(uint32_t device_id) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return *this;
}

Context::Context() : impl_(std::make_shared<Context::ContextImpl>()) {
  if (impl_ == nullptr) {
    MS_LOG(ERROR) << "Unsupported feature.";
  }
}

Context::~Context() {}
}  // namespace mindspore::api
