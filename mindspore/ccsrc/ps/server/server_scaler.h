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

#ifndef MINDSPORE_CCSRC_PS_SERVER_SERVER_SCALER_H_
#define MINDSPORE_CCSRC_PS_SERVER_SERVER_SCALER_H_

#include <map>
#include <memory>
#include <string>
#include "ps/elastic_scaling.h"
#include "ps/core/server_node.h"
#include "ps/core/communicator/tcp_communicator.h"
#include "ps/server/common.h"

namespace mindspore {
namespace ps {
namespace server {
class ServerScaler : public ElasticScaling {
 public:
  static ServerScaler &GetInstance() {
    static ServerScaler instance;
    return instance;
  }
  void Initialize(const std::shared_ptr<core::AbstractNode> &node) override;
  void RegisterScaleEventCallbacks(const std::shared_ptr<core::CommunicatorBase> &communicator) override;

 private:
  ServerScaler();
  ~ServerScaler() = default;
  ServerScaler(const ServerScaler &) = delete;
  ServerScaler &operator=(const ServerScaler &) = delete;

  std::shared_ptr<core::ServerNode> server_node_;
  std::shared_ptr<core::TcpCommunicator> communicator_;

  // The event callbacks should not be blocked so we use thread to call functions and notify the thread with
  // condition variables.
  std::thread barrier_before_scale_out_thread_;
  std::thread barrier_before_scale_in_thread_;
  std::thread scale_out_thread_;
  std::thread scale_in_thread_;

  // Scaling state machine: Initial->GettingReadyForScaling->ReadyForScaling->Scaling->Initial
  std::atomic<ScaleState> scale_out_state_;
  std::atomic<ScaleState> scale_in_state_;

  // Varaibles for signals of scaling out/in operations.
  std::mutex scale_out_mtx_;
  std::mutex scale_in_mtx_;
  std::condition_variable scale_out_cv_;
  std::condition_variable scale_in_cv_;
};
}  // namespace server
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_SERVER_SCALER_H_
