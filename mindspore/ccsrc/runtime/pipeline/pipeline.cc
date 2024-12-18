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
#include "runtime/pynative/lazy_fusion_kernel.h"
#include "pybind_api/gil_scoped_long_running.h"

namespace mindspore {
namespace runtime {
namespace {
uint32_t GetDeviceId() {
  auto deivce_id_str = mindspore::common::GetEnv("REAL_DEVICE_ID");
  if (deivce_id_str.empty()) {
    return MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  } else {
    return std::stoi(deivce_id_str);
  }
}

uint32_t CalBindId(uint32_t cpu_offset) {
  auto device_id = GetDeviceId();
  constexpr uint32_t kCpuNumPerNuma = 24;
  return device_id * kCpuNumPerNuma + cpu_offset;
}

uint32_t GetFrontendStageBindId() {
  auto offset = common::GetEnv("FRONTEND_STAGE_OFFSET");
  if (offset.empty()) {
    return 1;
  }
  return CalBindId(std::stoi(offset));
}

uint32_t GetBpropStageBindId() {
  auto offset = common::GetEnv("BPROP_STAGE_OFFSET");
  if (offset.empty()) {
    return 2;
  }
  return CalBindId(std::stoi(offset));
}

uint32_t GetBackendStageBindId() {
  auto offset = common::GetEnv("BACKEND_STAGE_OFFSET");
  if (offset.empty()) {
    return 3;
  }
  return CalBindId(std::stoi(offset));
}

uint32_t GetLauncStageBindId() {
  auto offset = common::GetEnv("LAUNCH_STAGE_OFFSET");
  if (offset.empty()) {
    return 4;
  }
  return CalBindId(std::stoi(offset));
}

uint32_t GetStressDetectBindId() {
  auto offset = common::GetEnv("LAUNCH_STAGE_OFFSET");
  if (offset.empty()) {
    return 5;
  }
  return CalBindId(std::stoi(offset));
}
}
Pipeline &Pipeline::Get() {
  static Pipeline instance;
  return instance;
}

Pipeline::Pipeline()
    : frontend_stage_(std::make_unique<AsyncRQueue>("frontend_queue", runtime::kThreadWaitLevel::kLevelFrontend, GetFrontendStageBindId())),
      bprop_stage_(std::make_unique<AsyncRQueue>("bprop_queue", kThreadWaitLevel::kLevelGrad, GetBpropStageBindId())),
      backend_stage_(std::make_unique<AsyncRQueue>("backend_queue", kThreadWaitLevel::kLevelBackend, GetBackendStageBindId())),
      launch_stage_(std::make_unique<AsyncRQueue>("launch_queue", kThreadWaitLevel::kLevelDevice, GetLauncStageBindId())),
      stress_detect_(std::make_unique<AsyncRQueue>("stress_detect_queue", kThreadWaitLevel::kLevelStressDetect, GetStressDetectBindId())) {}

void Pipeline::WaitAll() {
  GilReleaseWithCheck gil_release;
  frontend_stage_->Wait();
  bprop_stage_->Wait();
  FlushLazyFusion();
  backend_stage_->Wait();
  launch_stage_->Wait();
}

void Pipeline::WaitForward() {
  GilReleaseWithCheck gil_release;
  frontend_stage_->Wait();
  backend_stage_->Wait();
  launch_stage_->Wait();
}

void Pipeline::WaitFrontend() {
  GilReleaseWithCheck gil_release;
  frontend_stage_->Wait();
}

void Pipeline::WaitBpropStage() {
  GilReleaseWithCheck gil_release;
  bprop_stage()->Wait();
}

void Pipeline::SetSpin(bool spin) {
  frontend_stage_->SetSpin(spin);
  bprop_stage_->SetSpin(spin);
  backend_stage_->SetSpin(spin);
  launch_stage_->SetSpin(spin);
}

void Pipeline::ChildAfterFork() {
  MS_LOG(DEBUG) << "Pipeline reinitialize after fork start.";
  AsyncRQueue::ChildAfterForkPre();
  frontend_stage_->ChildAfterFork();
  bprop_stage_->ChildAfterFork();
  backend_stage_->ChildAfterFork();
  launch_stage_->ChildAfterFork();
  MS_LOG(DEBUG) << "Pipeline reinitialize after fork end.";
}
}  // namespace runtime
}  // namespace mindspore
