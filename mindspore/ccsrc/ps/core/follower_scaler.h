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

#ifndef MINDSPORE_CCSRC_PS_CORE_FOLLOWER_SCALER_H_
#define MINDSPORE_CCSRC_PS_CORE_FOLLOWER_SCALER_H_

#include <map>
#include <mutex>
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <functional>
#include <condition_variable>
#include "utils/log_adapter.h"
#include "ps/core/communicator/communicator_base.h"
#include "ps/core/abstract_node.h"

namespace mindspore {
namespace ps {
namespace core {
enum class ScaleState {
  // This state means the server/worker node is not involved with scaling operations.
  kInitial,
  // This state means the server/worker node is try to be ready for scaling. The barriers will be called when
  // server/worker node is in this state.
  kGettingReadyForScaling,
  // After all barrier are called, the server/worker node is in this state, and the scheduler should be notified.
  // When in this state, server/worker node can't send/receive messages.
  kReadyForScaling,
  // Server/worker node will switch to this state after scheduler's scaling out/in operation is done.
  // When in this state, server/worker node can't send/receive messages.
  kScaling
};

// The barrier function which should be called before doing scaling out/in operations.
// It's easy for us to scale out/in nodes after one iteration is completed and keep consistent.
using BarrierBeforeScaleOut = std::function<void(void)>;
using BarrierBeforeScaleIn = std::function<void(void)>;

// These handlers helps worker/server node to reinitialize or recover data after scaling out/in operation of scheduler
// is done.
using HandlerAfterScaleOut = std::function<void(void)>;
using HandlerAfterScaleIn = std::function<void(void)>;

// The class helps worker/server node to elastic scale while running a training job. In this class, the scaling events
// are triggered by scheduler and catched by worker/server.

// Modules which are involved with elastic scaling should register handlers to this class. After scheduler receives
// elastic scaling messages from user or cluster manager, it triggers events and the handlers will be called so that
// every module's consistency is guaranteed.
class FollowerScaler {
 public:
  FollowerScaler(const std::shared_ptr<core::CommunicatorBase> &communicator, AbstractNode *node);
  ~FollowerScaler() = default;

  // The methods called after the events READY_FOR_SCALE_OUT/READY_FOR_SCALE_IN are triggered.
  void ProcessBeforeScaleOut();
  void ProcessBeforeScaleIn();

  // The methods called after the events CLUSTER_SCALE_OUT_DONE/CLUSTER_SCALE_IN_DONE are triggered.
  void ProcessAfterScaleOut();
  void ProcessAfterScaleIn();

  FollowerScaler &RegisterBarrierBeforeScaleOut(const std::string &module, const BarrierBeforeScaleOut &barrier);
  FollowerScaler &RegisterBarrierBeforeScaleIn(const std::string &module, const BarrierBeforeScaleIn &barrier);
  FollowerScaler &RegisterHandlerAfterScaleOut(const std::string &module, const HandlerAfterScaleOut &handler);
  FollowerScaler &RegisterHandlerAfterScaleIn(const std::string &module, const HandlerAfterScaleIn &handler);

  // Register the scaling event callbacks to the communicator. This method should be called after all modules's barrier
  // and handler are set.
  void RegisterScaleEventCallbacks();

 private:
  std::shared_ptr<core::CommunicatorBase> communicator_;
  AbstractNode *node_;

  // Scaling state machine: Initial->GettingReadyForScaling->ReadyForScaling->Scaling->Initial
  std::atomic<ScaleState> scale_out_state_;
  std::atomic<ScaleState> scale_in_state_;

  // Callbacks for scaling events should not be blocked so we notify a thread to call
  // barriers(barriers_before_scale_out_/barriers_before_scale_in_) or
  // handlers(handlers_after_scale_out_/handlers_after_scale_in_).
  std::thread process_before_scale_out_thread_;
  std::thread process_before_scale_in_thread_;
  std::thread process_after_scale_out_thread_;
  std::thread process_after_scale_in_thread_;

  // Variables for signals of scaling out/in operations.
  std::mutex scale_out_mtx_;
  std::mutex scale_in_mtx_;
  std::condition_variable scale_out_cv_;
  std::condition_variable scale_in_cv_;

  // Barriers and handlers for scale out/in events.
  std::map<std::string, BarrierBeforeScaleOut> barriers_before_scale_out_;
  std::map<std::string, BarrierBeforeScaleIn> barriers_before_scale_in_;
  std::map<std::string, HandlerAfterScaleOut> handlers_after_scale_out_;
  std::map<std::string, HandlerAfterScaleIn> handlers_after_scale_in_;
};
}  // namespace core
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_CORE_FOLLOWER_SCALER_H_
