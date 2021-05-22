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

#ifndef MINDSPORE_CCSRC_PS_ELASTIC_SCALING_H_
#define MINDSPORE_CCSRC_PS_ELASTIC_SCALING_H_

#include <map>
#include <memory>
#include <string>
#include "ps/core/abstract_node.h"
#include "ps/core/communicator/communicator_base.h"

namespace mindspore {
namespace ps {
enum class ScaleState {
  // The most common state. It means the server/worker node is not involved with scaling operations.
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
// The barrier function which should be called before scaling out/in operation is done.
// Because it's easy for us to scale out/in nodes after one iteration is completed and keep consistent.
using BarrierBeforeScaleOut = std::function<void(void)>;
using BarrierBeforeScaleIn = std::function<void(void)>;

// These handlers helps worker/server node to reinitialize or recover data after scaling out/in operation of scheduler
// is done.
using ScaleOutHandler = std::function<void(void)>;
using ScaleInHandler = std::function<void(void)>;

// The class for elastic scaling feature of MindSpore. It helps worker/server node to elastic scale while running a
// training job.

// Modules which are involved with elastic scaling should register handlers to this class. After scheduler receives
// elastic scaling messages from user or cluster manager, it triggers events and the handlers will be called so that
// every module's consistency is guaranteed.

// Worker or server node should inherit this class because the implementation will be different due to different node
// types.
class ElasticScaling {
 public:
  ElasticScaling() = default;
  ~ElasticScaling() = default;

  virtual void Initialize(const std::shared_ptr<core::AbstractNode> &node) = 0;

  // Register the scale event callbacks to the communicator. This method should be called after all modules callbacks
  // are set.
  virtual void RegisterScaleEventCallbacks(const std::shared_ptr<core::CommunicatorBase> &communicator) = 0;

  ElasticScaling &RegisterBarrierBeforeScaleOut(const std::string &module, const BarrierBeforeScaleOut &barrier);
  ElasticScaling &RegisterBarrierBeforeScaleIn(const std::string &module, const BarrierBeforeScaleIn &barrier);

  ElasticScaling &RegisterScaleOutHandler(const std::string &module, const ScaleOutHandler &handler);
  ElasticScaling &RegisterScaleInHandler(const std::string &module, const ScaleInHandler &handler);

 protected:
  std::map<std::string, BarrierBeforeScaleOut> scale_out_barriers_;
  std::map<std::string, BarrierBeforeScaleIn> scale_in_barriers_;
  std::map<std::string, ScaleOutHandler> scale_out_handlers_;
  std::map<std::string, ScaleInHandler> scale_in_handlers_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_ELASTIC_SCALING_H_
