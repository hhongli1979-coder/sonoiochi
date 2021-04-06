/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PS_SERVER_COUNTER_H_
#define MINDSPORE_CCSRC_PS_SERVER_COUNTER_H_

#include <set>
#include <string>
#include <memory>
#include <unordered_map>
#include "proto/ps.pb.h"
#include "ps/common/common.h"
#include "ps/core/server_node.h"
#include "ps/core/communicator/tcp_communicator.h"

namespace mindspore {
namespace ps {
typedef struct {
  MessageCallBack first_cnt_handler;
  MessageCallBack last_cnt_handler;
} CounterHandlers;

class Counter {
 public:
  static Counter &GetInstance() {
    static Counter instance;
    return instance;
  }
  void Init(std::shared_ptr<core::ServerNode> server_node);
  void RegisterCounter(const std::string &name, size_t global_required_cnt, const CounterHandlers &counter_handlers);
  void ResetCount(const std::string &name);
  bool ReportCount(const std::string &name, const std::string &worker_id);
  bool IsCountEnough(const std::string &name);
  uint32_t local_rank() { return local_rank_; }

 private:
  Counter() = default;
  ~Counter() = default;
  Counter(const Counter &) = delete;
  Counter &operator=(const Counter &) = delete;

  void RegisterMsgCallBack();
  void HandleFollowerReportCntMsg(std::shared_ptr<core::MessageHandler> msg);
  void HandleFollowerIsCountEnoughMsg(std::shared_ptr<core::MessageHandler> msg);
  void ActivateCounterEvent(const std::string &name);
  void ActivateFirstCntEvent(const std::string &name);
  void ActivateLastCntEvent(const std::string &name);
  void HandleCounterEvent(std::shared_ptr<core::MessageHandler> msg);

  std::shared_ptr<core::ServerNode> server_node_;
  std::shared_ptr<core::TcpCommunicator> comm_;
  uint32_t local_rank_;
  uint32_t server_num_;
  std::string reason_;
  // Key: count type name, e.g, StartFLJobCount.
  // Value: a set of worker_id without repeatation because every work may report multiple times.
  std::unordered_map<std::string, std::set<std::string>> global_cur_cnt_;
  // Key: count type name, e.g, StartFLJobCount.
  // Value: global required count for this count type name.
  std::unordered_map<std::string, size_t> global_required_cnt_;
  std::unordered_map<std::string, CounterHandlers> counter_handlers_;
  std::unordered_map<std::string, std::mutex> mutex_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_COUNTER_H_
