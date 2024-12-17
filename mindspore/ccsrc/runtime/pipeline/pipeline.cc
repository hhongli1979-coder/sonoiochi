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
constexpr auto kFrontendQueueDisable = "MS_PYNATIVE_FRONTEND_QUEUE_DISABLE";
constexpr auto kBackendQueueDisable = "MS_PYNATIVE_BACKEND_QUEUE_DISABLE";
constexpr auto kBpropQueueDisable = "MS_PYNATIVE_BPROP_QUEUE_DISABLE";
constexpr auto kLaunchQueueDisable = "MS_PYNATIVE_LAUNCH_QUEUE_DISABLE";
bool AsyncQueueEnable(const std::string &env_str) {
  auto disable = common::GetEnv(env_str);
  return disable.empty() || disable != "1";
}
}  // namespace

Pipeline &Pipeline::Get() {
  static Pipeline instance;
  return instance;
}

Pipeline::Pipeline()
    : frontend_stage_(std::make_unique<AsyncRQueue>("frontend_queue", runtime::kThreadWaitLevel::kLevelFrontend,
                                                    AsyncQueueEnable(kFrontendQueueDisable))),
      bprop_stage_(std::make_unique<AsyncRQueue>("bprop_queue", kThreadWaitLevel::kLevelGrad,
                                                 AsyncQueueEnable(kBpropQueueDisable))),
      backend_stage_(std::make_unique<AsyncRQueue>("backend_queue", kThreadWaitLevel::kLevelBackend,
                                                   AsyncQueueEnable(kBackendQueueDisable))),
      launch_stage_(std::make_unique<AsyncRQueue>("launch_queue", kThreadWaitLevel::kLevelDevice,
                                                  AsyncQueueEnable(kLaunchQueueDisable))),
      stress_detect_(std::make_unique<AsyncRQueue>("stress_detect_queue", kThreadWaitLevel::kLevelStressDetect,
                                                   AsyncQueueEnable(kLaunchQueueDisable))) {}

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
