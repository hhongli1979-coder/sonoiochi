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

#include "ps/core/follower_scaler.h"
#include "ps/core/communicator/tcp_communicator.h"

namespace mindspore {
namespace ps {
namespace core {
FollowerScaler::FollowerScaler(const std::shared_ptr<core::CommunicatorBase> &communicator, AbstractNode *node)
    : communicator_(communicator),
      node_(node),
      scale_out_state_(ScaleState::kInitial),
      scale_in_state_(ScaleState::kInitial) {
  process_before_scale_out_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_out_mtx_);
      scale_out_cv_.wait(lock,
                         [&]() -> bool { return scale_out_state_.load() == ScaleState::kGettingReadyForScaling; });
      ProcessBeforeScaleOut();
    }
  });
  process_before_scale_in_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_in_mtx_);
      scale_in_cv_.wait(lock, [&]() -> bool { return scale_in_state_.load() == ScaleState::kGettingReadyForScaling; });
      ProcessBeforeScaleIn();
    }
  });

  process_after_scale_out_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_out_mtx_);
      scale_out_cv_.wait(lock, [&]() -> bool { return scale_out_state_.load() == ScaleState::kScaling; });
      ProcessAfterScaleOut();
    }
  });
  process_after_scale_in_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_in_mtx_);
      scale_in_cv_.wait(lock, [&]() -> bool { return scale_in_state_.load() == ScaleState::kScaling; });
      ProcessAfterScaleIn();
    }
  });
}

void FollowerScaler::RegisterScaleEventCallbacks() {
  MS_EXCEPTION_IF_NULL(communicator_);
  auto tcp_communicator = std::dynamic_pointer_cast<TcpCommunicator>(communicator_);
  MS_EXCEPTION_IF_NULL(tcp_communicator);

  // Register barriers before scaling out/in operations.
  tcp_communicator->RegisterEventCallback(core::ClusterEvent::READY_FOR_SCALE_OUT, [&]() -> void {
    // Notify the thread which will call the barriers.
    std::unique_lock<std::mutex> lock(scale_out_mtx_);
    scale_out_state_ = ScaleState::kGettingReadyForScaling;
    scale_out_cv_.notify_all();
  });
  tcp_communicator->RegisterEventCallback(core::ClusterEvent::READY_FOR_SCALE_IN, [&]() -> void {
    std::unique_lock<std::mutex> lock(scale_in_mtx_);
    scale_in_state_ = ScaleState::kGettingReadyForScaling;
    scale_in_cv_.notify_all();
  });

  // Register handlers after scaling out/in operations are done.
  tcp_communicator->RegisterEventCallback(core::ClusterEvent::CLUSTER_SCALE_OUT_DONE, [&]() -> void {
    std::unique_lock<std::mutex> lock(scale_out_mtx_);
    scale_out_state_ = ScaleState::kScaling;
    scale_out_cv_.notify_all();
  });
  tcp_communicator->RegisterEventCallback(core::ClusterEvent::CLUSTER_SCALE_IN_DONE, [&]() -> void {
    std::unique_lock<std::mutex> lock(scale_in_mtx_);
    scale_in_state_ = ScaleState::kScaling;
    scale_in_cv_.notify_all();
  });
}

void FollowerScaler::ProcessBeforeScaleOut() {
  for (auto &barrier : barriers_before_scale_out_) {
    MS_LOG(INFO) << "Calling barrier before scaling out for " << barrier.first;
    barrier.second();
  }
  scale_out_state_ = ScaleState::kReadyForScaling;
  // Notify scheduler that this node is ready for elastic scaling out.
  node_->set_ready_for_scale_out();
}

void FollowerScaler::ProcessBeforeScaleIn() {
  for (auto &barrier : barriers_before_scale_in_) {
    MS_LOG(INFO) << "Calling barrier before scaling in for " << barrier.first;
    barrier.second();
  }
  scale_in_state_ = ScaleState::kReadyForScaling;
  // Notify scheduler that this node is ready for elastic scaling in.
  node_->set_ready_for_scale_in();
}

void FollowerScaler::ProcessAfterScaleOut() {
  MS_LOG(INFO) << "Scaling out operation in scheduler is done. Do scaling out for this node.";
  for (auto &handler : handlers_after_scale_out_) {
    MS_LOG(INFO) << "Calling scaling out handler for " << handler.first;
    handler.second();
  }
  scale_out_state_ = ScaleState::kInitial;
  // Notify scheduler that scaling out of this node is done.
  node_->set_scale_out_done();
}

void FollowerScaler::ProcessAfterScaleIn() {
  MS_LOG(INFO) << "Scaling in operation in scheduler is done. Do scaling in for this node.";
  for (auto &handler : handlers_after_scale_in_) {
    MS_LOG(INFO) << "Calling scaling in handler for " << handler.first;
    handler.second();
  }
  scale_in_state_ = ScaleState::kInitial;
  // Notify scheduler that scaling out of this node is done.
  node_->set_scale_in_done();
}

FollowerScaler &FollowerScaler::RegisterBarrierBeforeScaleOut(const std::string &module,
                                                              const BarrierBeforeScaleOut &barrier) {
  barriers_before_scale_out_.try_emplace(module, barrier);
  return *this;
}

FollowerScaler &FollowerScaler::RegisterBarrierBeforeScaleIn(const std::string &module,
                                                             const BarrierBeforeScaleIn &barrier) {
  barriers_before_scale_in_.try_emplace(module, barrier);
  return *this;
}

FollowerScaler &FollowerScaler::RegisterHandlerAfterScaleOut(const std::string &module,
                                                             const HandlerAfterScaleOut &handler) {
  handlers_after_scale_out_.try_emplace(module, handler);
  return *this;
}

FollowerScaler &FollowerScaler::RegisterHandlerAfterScaleIn(const std::string &module,
                                                            const HandlerAfterScaleIn &handler) {
  handlers_after_scale_in_.try_emplace(module, handler);
  return *this;
}
}  // namespace core
}  // namespace ps
}  // namespace mindspore
