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

#ifndef MINDSPORE_CCSRC_PS_SERVER_ELASTIC_SCALING_H_
#define MINDSPORE_CCSRC_PS_SERVER_ELASTIC_SCALING_H_

#include <map>
#include <memory>
#include <string>
#include "ps/common/common.h"
#include "ps/core/server_node.h"
#include "ps/core/communicator/tcp_communicator.h"

namespace mindspore {
namespace ps {
class ElasticScaling {
 public:
  static ElasticScaling &GetInstance() {
    static ElasticScaling instance;
    return instance;
  }
  void Init(std::shared_ptr<core::ServerNode> server_node) {
    server_node_ = server_node;
    comm_ = std::dynamic_pointer_cast<core::TcpCommunicator>(server_node_->GetOrCreateTcpComm("", 0, 0, 0, nullptr));
    RegisterScalingOutEventCbToComm();
    RegisterScalingInEventCbToComm();
    return;
  }

  bool RegisterBarrier(const std::string &module, const ModuleScalingBarrier &barrier) {
    barriers_.try_emplace(module, barrier);
    return true;
  }

  bool RegisterScaleOutHandler(const std::string &module, const ModuleScalingHandler &scaling_handler) {
    scaling_out_handlers.try_emplace(module, scaling_handler);
    return true;
  }

  bool RegisterScaleInHandler(const std::string &module, const ModuleScalingHandler &scaling_handler) {
    scaling_out_handlers.try_emplace(module, scaling_handler);
    return true;
  }

  // This handler is called if this server node is the node that needs to be stopped in scale-in scenario.
  bool RegisterStoppedHandler(const ServerStoppedHandler &stopped_handler) {
    server_stopped_handler_ = stopped_handler;
    return true;
  }

 private:
  ElasticScaling() = default;
  ~ElasticScaling() = default;
  ElasticScaling(const ElasticScaling &) = delete;
  ElasticScaling &operator=(const ElasticScaling &) = delete;

  void RegisterScalingOutEventCbToComm() {
    MS_EXCEPTION_IF_NULL(comm_);
    get_ready_for_scale_out_callback_ = std::bind([&]() -> void {
      for (auto &barrier : barriers_) {
        MS_LOG(INFO) << "Launch barrier before scaling out for module " << barrier.first;
        barrier.second();
      }
      // Inform core that this node is ready for elastic scaling out.
    });
    comm_->RegisterEventCallback(core::GET_READY_FOR_SCALE_OUT, get_ready_for_scale_out_callback_);

    scale_out_done_event_callback_ = std::bind([&]() -> void {
      for (auto &handler : scaling_out_handlers) {
        MS_LOG(INFO) << "Launch scale out handler for module " << handler.first;
        handler.second();
      }
      // Inform core that this node adapts to scaling out.
    });
    comm_->RegisterEventCallback(core::SCALE_OUT_DONE, scale_out_done_event_callback_);
    return;
  }

  void RegisterScalingInEventCbToComm() {
    MS_EXCEPTION_IF_NULL(comm_);
    get_ready_for_scale_in_callback_ = std::bind([&]() -> void {
      for (auto &barrier : barriers_) {
        MS_LOG(INFO) << "Launch barrier before scaling in for module " << barrier.first;
        barrier.second();
      }
      // Inform core that this node is ready for elastic scaling in.
    });
    comm_->RegisterEventCallback(core::GET_READY_FOR_SCALE_IN, get_ready_for_scale_in_callback_);

    scale_in_done_event_callback_ = std::bind([&]() -> void {
      bool to_be_stopped = false;
      if (to_be_stopped) {
        server_stopped_handler_();
        return;
      }

      // If this server is not supposed to be stopped, just call scaling-in handlers to adapt.
      for (auto &handler : scaling_in_handlers) {
        MS_LOG(INFO) << "Launch scale in handler for module " << handler.first;
        handler.second();
      }
      // Inform core that this node adapts to scaling in.
      return;
    });
    comm_->RegisterEventCallback(core::SCALE_IN_DONE, scale_in_done_event_callback_);
    return;
  }

  std::shared_ptr<core::ServerNode> server_node_;
  std::shared_ptr<core::TcpCommunicator> comm_;
  CertainEventCallBack get_ready_for_scale_out_callback_;
  CertainEventCallBack get_ready_for_scale_in_callback_;
  CertainEventCallBack scale_out_done_event_callback_;
  CertainEventCallBack scale_in_done_event_callback_;
  std::map<std::string, ModuleScalingBarrier> barriers_;
  std::map<std::string, ModuleScalingHandler> scaling_out_handlers;
  std::map<std::string, ModuleScalingHandler> scaling_in_handlers;
  ServerStoppedHandler server_stopped_handler_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_ELASTIC_SCALING_H_
