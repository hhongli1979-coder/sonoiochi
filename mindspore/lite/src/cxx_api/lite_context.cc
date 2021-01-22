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
#include "include/api/lite_context.h"
#include <string>
#include <memory>
#include <any>
#include "include/api/context.h"
#include "include/api/types.h"
#include "src/common/log_adapter.h"

namespace mindspore {

void Context::Clear(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  context->context_.clear();
}

void Context::SetAsDefault(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  context->context_.clear();
  context->context_.insert(std::pair("cpu", true));
}

void Context::SetVendorName(const std::shared_ptr<Context> &context, const std::string &name) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("vendor_name");
  if (iter != context->context_.end()) {
    context->context_["vendor_name"] = name;
  } else {
    context->context_.insert(std::pair("vendor_name", name));
  }
}

const std::string Context::GetVendorName(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return std::string();
  }
  auto iter = context->context_.find("vendor_name");
  if (iter != context->context_.end()) {
    return std::any_cast<const std::string>(context->context_["vendor_name"]);
  }
  return std::string();
}

void Context::SetThreadNum(const std::shared_ptr<Context> &context, int num) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("thread_num");
  if (iter != context->context_.end()) {
    context->context_["thread_num"] = num;
  } else {
    context->context_.insert(std::pair("thread_num", num));
  }
}

int Context::GetThreadNum(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return 0;
  }
  auto iter = context->context_.find("thread_num");
  if (iter != context->context_.end()) {
    return std::any_cast<int>(context->context_["thread_num"]);
  }
  return 2;
}

void Context::SetAllocator(const std::shared_ptr<Context> &context, std::shared_ptr<lite::Allocator> alloc) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("allocator");
  if (iter != context->context_.end()) {
    context->context_["allocator"] = alloc;
  } else {
    context->context_.insert(std::pair("allocator", alloc));
  }
}

std::shared_ptr<lite::Allocator> Context::GetAllocator(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return nullptr;
  }
  auto iter = context->context_.find("allocator");
  if (iter != context->context_.end()) {
    return std::any_cast<std::shared_ptr<lite::Allocator>>(context->context_["allocator"]);
  }
  return nullptr;
}

void Context::ConfigCPU(const std::shared_ptr<Context> &context, bool conf) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("cpu");
  if (iter != context->context_.end()) {
    context->context_["cpu"] = conf;
  } else {
    context->context_.insert(std::pair("cpu", conf));
  }
}

bool Context::IfCPUEnabled(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return false;
  }
  auto iter = context->context_.find("cpu");
  if (iter != context->context_.end()) {
    return std::any_cast<bool>(context->context_["cpu"]);
  }
  return false;
}

void Context::ConfigCPUFp16(const std::shared_ptr<Context> &context, bool conf) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("cpu_enable_fp16");
  if (iter != context->context_.end()) {
    context->context_["cpu_enable_fp16"] = conf;
  } else {
    context->context_.insert(std::pair("cpu_enable_fp16", conf));
  }
}

bool Context::IfCPUFp16Enabled(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return false;
  }
  auto iter = context->context_.find("cpu_enable_fp16");
  if (iter != context->context_.end()) {
    return std::any_cast<bool>(context->context_["cpu_enable_fp16"]);
  }
  return false;
}

void Context::SetCPUBindMode(const std::shared_ptr<Context> &context, lite::CpuBindMode mode) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("cpu_bind_mode");
  if (iter != context->context_.end()) {
    context->context_["cpu_bind_mode"] = mode;
  } else {
    context->context_.insert(std::pair("cpu_bind_mode", mode));
  }
}

lite::CpuBindMode Context::GetCPUBindMode(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return lite::NO_BIND;
  }
  auto iter = context->context_.find("cpu_bind_mode");
  if (iter != context->context_.end()) {
    return std::any_cast<lite::CpuBindMode>(context->context_["cpu_bind_mode"]);
  }
  return lite::MID_CPU;
}

void Context::ConfigGPU(const std::shared_ptr<Context> &context, bool conf) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("gpu");
  if (iter != context->context_.end()) {
    context->context_["gpu"] = conf;
  } else {
    context->context_.insert(std::pair("gpu", conf));
  }
}

bool Context::IfGPUEnabled(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return false;
  }
  auto iter = context->context_.find("gpu");
  if (iter != context->context_.end()) {
    return std::any_cast<bool>(context->context_["gpu"]);
  }
  return false;
}

void Context::ConfigGPUFp16(const std::shared_ptr<Context> &context, bool conf) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("gpu_enable_fp16");
  if (iter != context->context_.end()) {
    context->context_["gpu_enable_fp16"] = conf;
  } else {
    context->context_.insert(std::pair("gpu_enable_fp16", conf));
  }
}

bool Context::IfGPUFp16Enabled(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return false;
  }
  auto iter = context->context_.find("gpu_enable_fp16");
  if (iter != context->context_.end()) {
    return std::any_cast<bool>(context->context_["gpu_enable_fp16"]);
  }
  return false;
}

void Context::ConfigNPU(const std::shared_ptr<Context> &context, bool conf) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("npu");
  if (iter != context->context_.end()) {
    context->context_["npu"] = conf;
  } else {
    context->context_.insert(std::pair("npu", conf));
  }
}

bool Context::IfNPUEnabled(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return false;
  }
  auto iter = context->context_.find("npu");
  if (iter != context->context_.end()) {
    return std::any_cast<bool>(context->context_["npu"]);
  }
  return false;
}

void Context::SetNPUFrequency(const std::shared_ptr<Context> &context, int freq) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return;
  }
  auto iter = context->context_.find("npu_frequency");
  if (iter != context->context_.end()) {
    context->context_["npu_frequency"] = true;
  } else {
    context->context_.insert(std::pair("npu_frequency", true));
  }
}

int Context::GetNPUFrequency(const std::shared_ptr<Context> &context) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Context is nullptr.";
    return 0;
  }
  auto iter = context->context_.find("npu_frequency");
  if (iter != context->context_.end()) {
    return std::any_cast<int>(context->context_["npu_frequency"]);
  }
  return 3;
}

}  // namespace mindspore
