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
#include <memory>
#include <string>
#include <vector>

namespace mindspore {
namespace ps {
void MetaStorage::Init(std::shared_ptr<core::ServerNode> server_node) {
  server_node_ = server_node;
  MS_EXCEPTION_IF_NULL(server_node);

  comm_ = std::dynamic_pointer_cast<core::TcpCommunicator>(server_node_->GetOrCreateTcpComm("", 0, 0, 0, nullptr));
  MS_EXCEPTION_IF_NULL(comm_);

  local_rank_ = server_node_->rank_id();
  server_num_ = PSContext::instance()->initial_server_num();

  InitStorageRouter();
  RegisterMsgCallBack();
  return;
}

void MetaStorage::RegisterValue(const std::string &name, const ClusterStoredValue &value) {
  if (router_ == nullptr) {
    MS_LOG(ERROR) << "The consistent hash ring is not initialized yet.";
    return;
  }

  uint32_t storer_rank = router_->Find(name);
  if (local_rank_ == storer_rank) {
    MS_LOG(INFO) << "Rank " << local_rank_ << " register storage in leader server for " << name;
    data_[name] = value;
    mutex_[name];
  }
  return;
}

void MetaStorage::ResetValue(const std::string &name) {
  if (router_ == nullptr) {
    MS_LOG(ERROR) << "The consistent hash ring is not initialized yet.";
    return;
  }

  uint32_t storer_rank = router_->Find(name);
  if (local_rank_ == storer_rank) {
    MS_LOG(INFO) << "Rank " << local_rank_ << " reset value for " << name;
    std::unique_lock<std::mutex> lock(mutex_[name]);
    ClusterStoredValue empty_value;
    data_[name] = empty_value;
  }
  return;
}

void MetaStorage::UpdateValue(const ClusterTransValue &insert_value) {
  if (router_ == nullptr) {
    MS_LOG(ERROR) << "The consistent hash ring is not initialized yet.";
    return;
  }

  std::string name = insert_value.name();
  uint32_t storer_rank = router_->Find(name);
  MS_LOG(INFO) << "Rank " << local_rank_ << " update value for " << name << " which is stored in rank " << storer_rank;
  if (local_rank_ == storer_rank) {
    LeaderUpdateValue(name, insert_value);
  } else {
    (void)comm_->SendPbRequest(insert_value, storer_rank, core::TcpUserCommand::kPutValue);
  }
  return;
}

ClusterStoredValue MetaStorage::GetValue(const std::string &name) {
  if (router_ == nullptr) {
    MS_LOG(ERROR) << "The consistent hash ring is not initialized yet.";
    return {};
  }

  uint32_t storer_rank = router_->Find(name);
  MS_LOG(INFO) << "Rank " << local_rank_ << " get value for " << name << " which is stored in rank " << storer_rank;
  if (local_rank_ == storer_rank) {
    std::unique_lock<std::mutex> lock(mutex_[name]);
    return data_[name];
  } else {
    GetValueReq get_val_req;
    get_val_req.set_name(name);
    ClusterStoredValue get_value_rsp;

    std::shared_ptr<std::vector<unsigned char>> get_value_rsp_msg;
    (void)comm_->SendPbRequest(get_val_req, storer_rank, core::TcpUserCommand::kGetValue, &get_value_rsp_msg);
    get_value_rsp.ParseFromArray(get_value_rsp_msg->data(), get_value_rsp_msg->size());
    return get_value_rsp;
  }
}

void MetaStorage::InitStorageRouter() {
  router_ = std::make_shared<ConsistentHashRing>(32);
  MS_EXCEPTION_IF_NULL(router_);
  for (uint32_t i = 0; i < server_num_; i++) {
    bool ret = router_->Insert(i);
    if (!ret) {
      MS_LOG(EXCEPTION) << "Add node " << i << " to router of meta storage failed.";
      return;
    }
  }
  return;
}

void MetaStorage::RegisterMsgCallBack() {
  comm_->RegisterMsgCallBack("putValue",
                             std::bind(&MetaStorage::HandleFollowerPutValueMsg, this, std::placeholders::_1));
  comm_->RegisterMsgCallBack("getValue",
                             std::bind(&MetaStorage::HandleFollowerGetValueMsg, this, std::placeholders::_1));
  return;
}

void MetaStorage::HandleFollowerPutValueMsg(std::shared_ptr<core::MessageHandler> msg) {
  RETURN_VOID_IF_NULL(msg);
  ClusterTransValue insert_value;
  insert_value.ParseFromArray(msg->data(), msg->len());

  auto name = insert_value.name();
  MS_LOG(INFO) << "Insert value to leader server for " << name;
  LeaderUpdateValue(name, insert_value);

  std::string insert_val_rsp_msg = "success";
  comm_->SendResponse(insert_val_rsp_msg.data(), insert_val_rsp_msg.size(), msg);
  return;
}

void MetaStorage::HandleFollowerGetValueMsg(std::shared_ptr<core::MessageHandler> msg) {
  RETURN_VOID_IF_NULL(msg);
  GetValueReq select_val_req;
  select_val_req.ParseFromArray(msg->data(), msg->len());

  auto name = select_val_req.name();
  MS_LOG(INFO) << "Select value from leader server of " << name;
  std::unique_lock<std::mutex> lock(mutex_[name]);
  ClusterStoredValue stored_value_rsp = data_[name];
  lock.unlock();

  std::string select_val_rsp_msg = stored_value_rsp.SerializeAsString();
  comm_->SendResponse(select_val_rsp_msg.data(), select_val_rsp_msg.size(), msg);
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
    // Check whether the new item already exists.
    bool add_flag = true;
    for (int i = 0; i < client_list->fl_id_size(); i++) {
      if (fl_id == client_list->fl_id(i)) {
        add_flag = false;
        break;
      }
    }
    if (add_flag) {
      client_list->add_fl_id(fl_id);
    }
  } else if (insert_value.has_update_model_threshold()) {
    auto update_model_threshold = data_[name].mutable_update_model_threshold();
    *update_model_threshold = insert_value.update_model_threshold();
  } else if (insert_value.has_pair_client_keys()) {
    auto &client_keys_map = *data_[name].mutable_client_keys()->mutable_client_keys();
    auto &fl_id = insert_value.pair_client_keys().fl_id();
    auto &client_keys = insert_value.pair_client_keys().client_keys();
    // Check whether the new item already exists.
    bool add_flag = true;
    for (auto iter = client_keys_map.begin(); iter != client_keys_map.end(); iter++) {
      if (fl_id == iter->first) {
        add_flag = false;
        MS_LOG(ERROR) << "Leader server updating value for " << name
                      << " failed: The Protobuffer of this value already exists.";
        break;
      }
    }
    if (add_flag) {
      client_keys_map[fl_id] = client_keys;
    }
  } else if (insert_value.has_pair_client_shares()) {
    auto &client_shares_map = *data_[name].mutable_client_shares()->mutable_client_secret_shares();
    auto &fl_id = insert_value.pair_client_shares().fl_id();
    auto &client_shares = insert_value.pair_client_shares().client_shares();
    // google::protobuf::Map< std::string, mindspore::ps::core::SharesPb >::const_iterator iter;
    // Check whether the new item already exists.
    bool add_flag = true;
    for (auto iter = client_shares_map.begin(); iter != client_shares_map.end(); iter++) {
      if (fl_id == iter->first) {
        add_flag = false;
        MS_LOG(ERROR) << "Leader server updating value for " << name
                      << " failed: The Protobuffer of this value already exists.";
        break;
      }
    }
    if (add_flag) {
      client_shares_map[fl_id] = client_shares;
    }
  } else if (insert_value.has_one_client_noises()) {
    auto &client_noises = *data_[name].mutable_client_noises();
    if (client_noises.has_one_client_noises()) {
      MS_LOG(ERROR) << "Leader server updating value for " << name
                    << " failed: The Protobuffer of this value already exists.";
      client_noises.Clear();
    }
    client_noises.mutable_one_client_noises()->MergeFrom(insert_value.one_client_noises());
  } else {
    MS_LOG(ERROR) << "Leader server updating value for " << name
                  << " failed: The Protobuffer of this value is not defined.";
    return false;
  }
  return true;
}
}  // namespace ps
}  // namespace mindspore
