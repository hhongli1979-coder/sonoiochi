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

#include "ps/server/meta_storage.h"

namespace mindspore {
namespace ps {
void MetaStorage::Init(std::shared_ptr<TcpComm> comm) {
  InternalComm::Init(comm);
  SetMsgHandler();
  return;
}

void MetaStorage::RegisterValue(const std::string &name, const ClusterStoredValue &value) {
  MS_LOG(INFO) << "Rank " << local_rank_ << " register storage in leader server for " << name;
  if (local_rank_ == kLeaderServerRank) {
    data_[name] = value;
    mutex_[name];
  }
  return;
}

void MetaStorage::ResetValue(const std::string &name) {
  MS_LOG(INFO) << "Rank " << local_rank_ << " reset value for " << name;
  if (local_rank_ == kLeaderServerRank) {
    std::unique_lock<std::mutex> lock(mutex_[name]);
    ClusterStoredValue empty_value;
    data_[name] = empty_value;
  }
  return;
}

void MetaStorage::UpdateValue(const ClusterTransValue &insert_value) {
  std::string name = insert_value.name();
  MS_LOG(INFO) << "Rank " << local_rank_ << " update value for " << name;
  if (local_rank_ == kLeaderServerRank) {
    LeaderUpdateValue(name, insert_value);
  } else {
    (void)comm_->SendPbRequest(insert_value, kLeaderServerRank, CommandCode::PUT_VALUE);
    // if (!server_node_->Send(NodeRole::SERVER, kLeaderServerRank, insert_val_req_msg)) {
    //   MS_LOG(ERROR) << "Put value to leader server failed.";
    //   return;
    // }
  }
  return;
}

ClusterStoredValue MetaStorage::GetValue(const std::string &name) {
  MS_LOG(INFO) << "Rank " << local_rank_ << " get value for " << name;
  if (local_rank_ == kLeaderServerRank) {
    std::unique_lock<std::mutex> lock(mutex_[name]);
    return data_[name];
  } else {
    GetValueReq get_val_req;
    get_val_req.set_name(name);
    ClusterStoredValue get_value_rsp;

    std::shared_ptr<std::vector<unsigned char>> get_value_rsp_msg;
    (void)comm_->SendPbRequest(get_val_req, kLeaderServerRank, CommandCode::GET_VALUE, &get_value_rsp_msg);
    // if (!server_node_->Send(NodeRole::SERVER, kLeaderServerRank, get_val_req_msg, &get_value_rsp_msg)) {
    //   MS_LOG(ERROR) << "Get value from leader server failed.";
    //   return get_value_rsp;
    // }
    get_value_rsp.ParseFromArray(get_value_rsp_msg->data(), get_value_rsp_msg->size());
    return get_value_rsp;
  }
}

void MetaStorage::SetMsgHandler() {
  if (local_rank_ == kLeaderServerRank) {
    comm_->SetMsgHandler("putValue", std::bind(&MetaStorage::HandleFollowerPutValueMsg, this, std::placeholders::_1));
    comm_->SetMsgHandler("getValue", std::bind(&MetaStorage::HandleFollowerGetValueMsg, this, std::placeholders::_1));
  }
  return;
}

void MetaStorage::HandleFollowerPutValueMsg(std::shared_ptr<Message> msg) {
  RETURN_VOID_IF_NULL(msg);
  ClusterTransValue insert_value;
  insert_value.ParseFromArray(msg->data(), msg->len());

  auto name = insert_value.name();
  MS_LOG(INFO) << "Insert value to leader server for " << name;
  LeaderUpdateValue(name, insert_value);

  std::string insert_val_rsp_msg = "success";
  comm_->Respond(reinterpret_cast<unsigned char *>(insert_val_rsp_msg.data()), insert_val_rsp_msg.size(), msg);
  return;
}

void MetaStorage::HandleFollowerGetValueMsg(std::shared_ptr<Message> msg) {
  RETURN_VOID_IF_NULL(msg);
  GetValueReq select_val_req;
  select_val_req.ParseFromArray(msg->data(), msg->len());

  auto name = select_val_req.name();
  MS_LOG(INFO) << "Select value from leader server of " << name;
  std::unique_lock<std::mutex> lock(mutex_[name]);
  ClusterStoredValue stored_value_rsp = data_[name];
  lock.unlock();

  std::string select_val_rsp_msg = stored_value_rsp.SerializeAsString();
  comm_->Respond(reinterpret_cast<unsigned char *>(select_val_rsp_msg.data()), select_val_rsp_msg.size(), msg);
  return;
}

bool MetaStorage::LeaderUpdateValue(const std::string &name, const ClusterTransValue &insert_value) {
  std::unique_lock<std::mutex> lock(mutex_[name]);
  if (insert_value.has_device_meta()) {
    auto &fl_id_to_meta_map = *data_[name].mutable_device_metas()->mutable_fl_id_to_meta();
    auto &fl_id = insert_value.device_meta().fl_id();
    auto &device_meta = insert_value.device_meta();
    fl_id_to_meta_map[fl_id] = device_meta;
  } else if (insert_value.has_fl_id()) {
    auto client_list = data_[name].mutable_client_list();
    auto &fl_id = insert_value.fl_id().fl_id();
    client_list->add_fl_id(fl_id);
  } else if (insert_value.has_update_model_threshold()) {
    auto update_model_threshold = data_[name].mutable_update_model_threshold();
    *update_model_threshold = insert_value.update_model_threshold();
  } else {
    MS_LOG(ERROR) << "Leader server updating value for " << name
                  << " failed: The Protobuffer of this value is not defined.";
    return false;
  }
  return true;
}
}  // namespace ps
}  // namespace mindspore
