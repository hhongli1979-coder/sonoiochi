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

#include "runtime/graph_scheduler/actor/embedding_cache/rpc_operator/sender.h"
#include <utility>
#include "proto/rpc.pb.h"

namespace mindspore {
namespace runtime {
Sender::~Sender() {
  if (client_) {
    try {
      if (!client_->Disconnect(server_url_)) {
        MS_LOG(ERROR) << "Failed to disconnect tcp client.";
      }
      client_->Finalize();
      client_ = nullptr;
    } catch (const std::exception &e) {
      MS_LOG(ERROR) << "Failed to disconnect and finalize tcp client, error message: " << e.what();
    }
  }
  receiver_ = nullptr;
}

bool Sender::Send(const RpcMessageData &send_data, bool finalize_remote, bool sync) const {
  MS_ERROR_IF_NULL(receiver_);
  auto message = BuildRpcMessage(send_data, receiver_->url(), server_url_, finalize_remote);
  MS_ERROR_IF_NULL(message);
  MS_ERROR_IF_NULL(client_);
  if (sync) {
    auto ret = client_->SendSync(std::move(message));
    return ret > 0;
  }

  client_->SendAsync(std::move(message));
  return true;
}

bool Sender::ConnectServer() {
  client_ = std::make_unique<TCPClient>();
  MS_ERROR_IF_NULL(client_);
  if (!client_->Initialize()) {
    MS_LOG(ERROR) << "Failed to initialize tcp server for send actor.";
    return false;
  }

  // Lookup peer receiver addresses.
  MS_ERROR_IF_NULL(route_table_proxy_);
  auto peer_actor_address = route_table_proxy_->LookupRoute(inter_process_edge_);
  server_url_ = peer_actor_address.ip() + ":" + std::to_string(peer_actor_address.port());
  if (!client_->Connect(server_url_)) {
    MS_LOG(ERROR) << "Failed to connect to server of edge: " << inter_process_edge_ << ", server_url: " << server_url_;
    return false;
  }

  MS_LOG(INFO) << "Successfully connect to server " << server_url_
               << ", inter process edge name: " << inter_process_edge_;
  return true;
}

std::unique_ptr<MessageBase> Sender::BuildRpcMessage(const RpcMessageData &send_data, const std::string &from_url,
                                                     const std::string &to_url, bool finalize_remote) const {
  std::unique_ptr<MessageBase> message = std::make_unique<MessageBase>();
  MS_EXCEPTION_IF_NULL(message);
  message->from = AID("", from_url);
  message->to = AID("", to_url);

  MS_EXCEPTION_IF_NULL(send_data.shapes_);
  MS_EXCEPTION_IF_NULL(send_data.data_types_);
  MS_EXCEPTION_IF_NULL(send_data.data_list_);
  if (send_data.shapes_->size() != send_data.data_list_->size()) {
    MS_LOG(ERROR) << "The shape list size[" << send_data.shapes_->size() << "] should be equal to data list size["
                  << send_data.data_list_->size() << "]";
  }

  if (send_data.data_types_->size() != send_data.data_list_->size()) {
    MS_LOG(ERROR) << "The date type list size[" << send_data.data_types_->size()
                  << "] should be equal to data list size[" << send_data.data_list_->size() << "]";
  }

  for (size_t i = 0; i < send_data.data_list_->size(); i++) {
    const ShapeVector &shape = send_data.shapes_->at(i);
    const AddressPtr &data = send_data.data_list_->at(i);
    const TypeId &type_id = send_data.data_types_->at(i);

    rpc::DynamicShapeMessage ds_pb_msg;
    ds_pb_msg.set_type_id(type_id);
    *ds_pb_msg.mutable_shape_vector() = {shape.begin(), shape.end()};
    std::string ds_pb_msg_str = ds_pb_msg.SerializeAsString();

    // Message format:
    // |RPC_DYNAMIC_SHAPE_DATA | dynamic shape PB data size |---dynamic shape PB data----|---real data----|
    // 1. The dynamic shape header.
    (void)message->body.append(kRpcDynamicShapeData);
    // 2. The size of the protobuf DynamicShapeMessage.
    size_t ds_pb_msg_size = ds_pb_msg_str.size();
    (void)message->body.append(reinterpret_cast<char *>(&ds_pb_msg_size), sizeof(ds_pb_msg_size));
    // 3. Protobuf DynamicShapeMessage.
    (void)message->body.append(ds_pb_msg_str);
    // 4. The real data buffer need to be sent.
    MS_EXCEPTION_IF_NULL(data);
    (void)message->body.append(static_cast<char *>(data->addr), data->size);
  }

  // 5. Finalize remote command.
  if (finalize_remote) {
    (void)message->body.append(distributed::kFinalizeMuxRecvActor);
    (void)message->body.append(reinterpret_cast<char *>(&finalize_remote), sizeof(finalize_remote));
  }

  return message;
}
}  // namespace runtime
}  // namespace mindspore
