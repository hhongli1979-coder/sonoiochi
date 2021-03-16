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

#ifndef MINDSPORE_CCSRC_PS_SERVER_META_STORAGE_H_
#define MINDSPORE_CCSRC_PS_SERVER_META_STORAGE_H_

#include <string>
#include <memory>
#include <unordered_map>
#include "proto/ps.pb.h"
#include "ps/server/internal_comm.h"
#include "ps/server/consistent_hash_ring.h"

namespace mindspore {
namespace ps {
class MetaStorage : public InternalComm {
 public:
  static MetaStorage &GetInstance() {
    static MetaStorage instance;
    return instance;
  }
  void Init(std::shared_ptr<TcpCommunicator> comm, std::shared_ptr<ConsistentHashRing> router);
  void RegisterValue(const std::string &name, const ClusterStoredValue &value);
  void ResetValue(const std::string &name);
  void UpdateValue(const ClusterTransValue &insert_value);
  ClusterStoredValue GetValue(const std::string &name);

 private:
  MetaStorage() = default;
  ~MetaStorage() override = default;
  MetaStorage(const MetaStorage &) = delete;
  MetaStorage &operator=(const MetaStorage &) = delete;

  void RegisterMsgCallBack() override;
  void HandleFollowerPutValueMsg(std::shared_ptr<MessageHandler> msg);
  void HandleFollowerGetValueMsg(std::shared_ptr<MessageHandler> msg);
  bool LeaderUpdateValue(const std::string &name, const ClusterTransValue &insert_value);

  std::shared_ptr<ConsistentHashRing> router_;
  // We store cluster data which is serialized by ProtoBuffer.
  // Key: data name.
  // Value: ProtoBuffer Struct.
  std::unordered_map<std::string, ClusterStoredValue> data_;
  std::unordered_map<std::string, std::mutex> mutex_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_META_STORAGE_H_
