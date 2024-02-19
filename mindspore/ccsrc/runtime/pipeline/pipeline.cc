/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "runtime/pipeline/pipeline.h"
#include <memory>
#include "runtime/pipeline/async_rqueue.h"
#include "runtime/pipeline/affinity_tools.h"

namespace mindspore {
namespace runtime {
namespace {
constexpr auto kThreadFrontendQueue = "frontend_queue";
constexpr auto kThreadBackendQueue = "backend_queue";
}  // namespace

Pipeline &Pipeline::Get() {
  static Pipeline instance;
  return instance;
}

void Pipeline::SetAffinity() {
  std::call_once(once_flag_, [this]() {
    numa_binder_->BindNuma();
    affinity_setter_->SetAffinity();
  });
}

Pipeline::Pipeline()
    : frontend_stage_(
        std::make_shared<runtime::AsyncRQueue>(kThreadFrontendQueue, runtime::kThreadWaitLevel::kLevelFrontend)),
      backend_stage_(std::make_shared<runtime::AsyncRQueue>(kThreadBackendQueue, kThreadWaitLevel::kLevelBackend)),
      numa_binder_(std::make_unique<MemoryAffinityTool>()),
      affinity_setter_(std::make_unique<CpuAffinityTool>()) {}

}  // namespace runtime
}  // namespace mindspore
