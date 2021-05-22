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

#include "ps/server/server_scaler.h"

namespace mindspore {
namespace ps {
namespace server {
ServerScaler::ServerScaler() : scale_out_state_(ScaleState::kInitial), scale_in_state_(ScaleState::kInitial) {
  barrier_before_scale_out_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_out_mtx_);
      scale_out_cv_.wait(lock,
                         [&]() -> bool { return scale_out_state_.load() == ScaleState::kGettingReadyForScaling; });

      // Call all the barriers before notify core that it's ready.
      for (auto &barrier : scale_out_barriers_) {
        MS_LOG(INFO) << "Calling barrier before scaling out for " << barrier.first;
        barrier.second();
      }
      scale_out_state_ = ScaleState::kReadyForScaling;
      // Notify core that this node is ready for elastic scaling out.
    }
  });
  barrier_before_scale_in_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_in_mtx_);
      scale_in_cv_.wait(lock, [&]() -> bool { return scale_in_state_.load() == ScaleState::kGettingReadyForScaling; });

      // Call all the barriers before notify core that it's ready.
      for (auto &barrier : scale_in_barriers_) {
        MS_LOG(INFO) << "Calling barrier before scaling in for " << barrier.first;
        barrier.second();
      }
      scale_in_state_ = ScaleState::kReadyForScaling;
      // Notify core that this node is ready for elastic scaling in.
    }
  });

  scale_out_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_out_mtx_);
      scale_out_cv_.wait(lock, [&]() -> bool { return scale_out_state_.load() == ScaleState::kScaling; });

      MS_LOG(INFO) << "Scaling out operation in scheduler is done. Do scaling out for this node.";
      for (auto &handler : scale_out_handlers_) {
        MS_LOG(INFO) << "Calling scaling out handler for " << handler.first;
        handler.second();
      }
      scale_out_state_ = ScaleState::kInitial;
    }
  });
  scale_in_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> lock(scale_in_mtx_);
      scale_in_cv_.wait(lock, [&]() -> bool { return scale_in_state_.load() == ScaleState::kScaling; });

      MS_LOG(INFO) << "Scaling in operation in scheduler is done. Do scaling in for this node.";
      for (auto &handler : scale_in_handlers_) {
        MS_LOG(INFO) << "Calling scaling in handler for " << handler.first;
        handler.second();
      }
      scale_in_state_ = ScaleState::kInitial;
    }
  });
}

void ServerScaler::Initialize(const std::shared_ptr<core::AbstractNode> &node) {
  MS_EXCEPTION_IF_NULL(node);
  server_node_ = std::dynamic_pointer_cast<core::ServerNode>(node);
  return;
}

void ServerScaler::RegisterScaleEventCallbacks(const std::shared_ptr<core::CommunicatorBase> &communicator) {
  communicator_ = std::dynamic_pointer_cast<core::TcpCommunicator>(communicator);
  MS_EXCEPTION_IF_NULL(communicator_);

  // Register barriers before scaling out/in operations.
  communicator_->RegisterEventCallback(core::NodeEvent::READY_FOR_SCALE_OUT, [&]() -> void {
    // Notify the thread which will call the barriers.
    std::unique_lock<std::mutex> lock(scale_out_mtx_);
    scale_out_state_ = ScaleState::kGettingReadyForScaling;
    scale_out_cv_.notify_all();
  });
  communicator_->RegisterEventCallback(core::NodeEvent::READY_FOR_SCALE_IN, [&]() -> void {
    std::unique_lock<std::mutex> lock(scale_in_mtx_);
    scale_in_state_ = ScaleState::kGettingReadyForScaling;
    scale_in_cv_.notify_all();
  });

  // Register handlers after scaling out/in operations are done.
  communicator_->RegisterEventCallback(core::NodeEvent::CLUSTER_SCALE_OUT_DONE, [&]() -> void {
    std::unique_lock<std::mutex> lock(scale_out_mtx_);
    scale_out_state_ = ScaleState::kScaling;
    scale_out_cv_.notify_all();
  });
  communicator_->RegisterEventCallback(core::NodeEvent::CLUSTER_SCALE_IN_DONE, [&]() -> void {
    std::unique_lock<std::mutex> lock(scale_in_mtx_);
    scale_in_state_ = ScaleState::kScaling;
    scale_in_cv_.notify_all();
  });
}

}  // namespace server
}  // namespace ps
}  // namespace mindspore
