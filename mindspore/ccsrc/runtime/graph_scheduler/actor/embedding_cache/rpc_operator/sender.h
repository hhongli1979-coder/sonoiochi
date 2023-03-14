/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_GRAPH_SCHEDULER_ACTOR_EMBEDDING_CACHE_RPC_OPERATOR_SENDER_H_
#define MINDSPORE_CCSRC_RUNTIME_GRAPH_SCHEDULER_ACTOR_EMBEDDING_CACHE_RPC_OPERATOR_SENDER_H_

#include <memory>
#include <vector>
#include <string>

#include "runtime/graph_scheduler/actor/embedding_cache/rpc_operator/rcp_operator.h"
#include "runtime/graph_scheduler/actor/embedding_cache/rpc_operator/receiver.h"
#include "kernel/kernel.h"
#include "distributed/rpc/tcp/tcp_client.h"
#include "mindapi/base/shape_vector.h"
#include "ir/dtype/type_id.h"

namespace mindspore {
namespace runtime {
using distributed::rpc::TCPClient;
using kernel::AddressPtr;
using kernel::AddressPtrList;

struct RpcMessageData {
  std::vector<ShapeVector> *shapes_{nullptr};
  std::vector<TypeId> *data_types_{nullptr};
  AddressPtrList *data_list_{nullptr};
};

// Sender is used to send data to other process.
class Sender : public RpcOperator {
 public:
  Sender() : server_url_(""), client_(nullptr) {}
  ~Sender() override;

  // Send buffer to peer.
  bool Send(const RpcMessageData &send_data, bool finalize_remote = false, bool sync = true) const;

  // Set the receiver paired with the sender to get the 'from url' from the receiver.
  void set_receiver(const ReceiverPtr &receiver) { receiver_ = receiver; }

  // Lookup peer receiver's route and build network connection.
  bool ConnectServer();

 private:
  // Build the MessageBase include dynamic shape protobuf, which will be sent to peer receiver.
  // The message format is as below:
  // |--------22 bytes-------|-------sizeof(size_t)-------|-dynamic shape PB data size-| real data size |
  // |RPC_DYNAMIC_SHAPE_DATA | dynamic shape PB data size |---dynamic shape PB data----|---real data----|
  // The message.from (from url) must be set.
  std::unique_ptr<MessageBase> BuildRpcMessage(const RpcMessageData &send_data, const std::string &from_url,
                                               const std::string &to_url, bool finalize_remote) const;

  // The url of the peer receiver's tcp server.
  std::string server_url_;

  std::unique_ptr<TCPClient> client_;

  // The sender and the receiver are used in pairs. The information sent by the sender contains the url of the
  // corresponding receiver, so a reference to the receiver is maintained in the sender.
  ReceiverPtr receiver_;
};

using SenderPtr = std::shared_ptr<Sender>;
}  // namespace runtime
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_RUNTIME_GRAPH_SCHEDULER_ACTOR_EMBEDDING_CACHE_RPC_OPERATOR_SENDER_H_
