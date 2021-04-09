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

#include "ps/server/counter.h"
#include <string>
#include <memory>
#include <vector>

namespace mindspore {
namespace ps {
void Counter::Init(std::shared_ptr<core::ServerNode> server_node) {
  MS_EXCEPTION_IF_NULL(server_node);
  server_node_ = server_node;
  comm_ = std::dynamic_pointer_cast<core::TcpCommunicator>(server_node_->GetOrCreateTcpComm("", 0, 0, 0, nullptr));
  local_rank_ = server_node_->rank_id();
  server_num_ = PSContext::instance()->initial_server_num();
  RegisterMsgCallBack();
  return;
}

void Counter::RegisterCounter(const std::string &name, size_t global_required_cnt,
                              const CounterHandlers &counter_handlers) {
  if (!counter_handlers.first_cnt_handler || !counter_handlers.last_cnt_handler) {
    MS_LOG(EXCEPTION) << "First count handler or last count handler is not set.";
    return;
  }

  MS_LOG(INFO) << "Rank " << local_rank_ << " register counter for " << name << " count:" << global_required_cnt;
  if (local_rank_ != kLeaderServerRank) {
    counter_handlers_[name] = counter_handlers;
    return;
  }
  global_cur_cnt_[name] = {};
  global_required_cnt_[name] = global_required_cnt;
  counter_handlers_[name] = counter_handlers;
  mutex_[name];
  return;
}

void Counter::ResetCount(const std::string &name) {
  MS_LOG(INFO) << "Rank " << local_rank_ << " reset count for " << name;
  if (local_rank_ == kLeaderServerRank) {
    global_cur_cnt_[name].clear();
  }
  return;
}

bool Counter::ReportCount(const std::string &name, const std::string &worker_id) {
  MS_LOG(INFO) << "Rank " << local_rank_ << " report count for " << name << " of " << worker_id;
  if (local_rank_ == kLeaderServerRank) {
    std::unique_lock<std::mutex> lock(mutex_[name]);
    if (global_cur_cnt_[name].size() >= global_required_cnt_[name]) {
      MS_LOG(ERROR) << "Count for " << name << " is already enough.";
      return false;
    }
    global_cur_cnt_[name].insert(worker_id);
    ActivateCounterEvent(name);
  } else {
    ReportCntReq report_cnt_req;
    report_cnt_req.set_name(name);
    report_cnt_req.set_worker_id(worker_id);
    std::shared_ptr<std::vector<unsigned char>> report_cnt_rsp_msg;

    (void)comm_->SendPbRequest(report_cnt_req, kLeaderServerRank, core::TcpUserCommand::kReportCount,
                               &report_cnt_rsp_msg);
    ReportCntRsp report_cnt_rsp;
    report_cnt_rsp.ParseFromArray(report_cnt_rsp_msg->data(), report_cnt_rsp_msg->size());
    if (!report_cnt_rsp.result()) {
      MS_LOG(ERROR) << "Report count failed:" << report_cnt_rsp.reason();
      return false;
    }
  }
  return true;
}

bool Counter::IsCountEnough(const std::string &name) {
  MS_LOG(INFO) << "Rank " << local_rank_ << " query whether count is enough for " << name;
  if (local_rank_ == kLeaderServerRank) {
    std::unique_lock<std::mutex> lock(mutex_[name]);
    return global_cur_cnt_[name].size() == global_required_cnt_[name];
  } else {
    IsCountEnoughReq query_cnt_enough_req;
    query_cnt_enough_req.set_name(name);
    std::shared_ptr<std::vector<unsigned char>> query_cnt_enough_rsp_msg;
    (void)comm_->SendPbRequest(query_cnt_enough_req, kLeaderServerRank, core::TcpUserCommand::kQueryCntEnough,
                               &query_cnt_enough_rsp_msg);

    IsCountEnoughRsp query_cnt_enough_rsp;
    query_cnt_enough_rsp.ParseFromArray(query_cnt_enough_rsp_msg->data(), query_cnt_enough_rsp_msg->size());
    return query_cnt_enough_rsp.is_enough();
  }
}

void Counter::RegisterMsgCallBack() {
  if (local_rank_ == kLeaderServerRank) {
    comm_->RegisterMsgCallBack("reportCount",
                               std::bind(&Counter::HandleFollowerReportCntMsg, this, std::placeholders::_1));
    comm_->RegisterMsgCallBack("queryCntEnough",
                               std::bind(&Counter::HandleFollowerIsCountEnoughMsg, this, std::placeholders::_1));
  }
  comm_->RegisterMsgCallBack("counterEvent", std::bind(&Counter::HandleCounterEvent, this, std::placeholders::_1));
}

void Counter::HandleFollowerReportCntMsg(std::shared_ptr<core::MessageHandler> msg) {
  RETURN_VOID_IF_NULL(msg);
  ReportCntRsp report_cnt_rsp;
  ReportCntReq report_cnt_req;
  report_cnt_req.ParseFromArray(msg->data(), msg->len());

  std::string name = report_cnt_req.name();
  std::string worker_id = report_cnt_req.worker_id();
  std::unique_lock<std::mutex> lock(mutex_[name]);
  if (global_required_cnt_.count(name) == 0) {
    reason_ = "Counter for " + name + " is not registered.";
    report_cnt_rsp.set_result(false);
    report_cnt_rsp.set_reason(reason_);
    MS_LOG(ERROR) << reason_;
    comm_->SendResponse(report_cnt_rsp.SerializeAsString().data(), report_cnt_rsp.SerializeAsString().size(), msg);
    return;
  }
  if (global_cur_cnt_[name].size() >= global_required_cnt_[name]) {
    reason_ = "Count for " + name + " is already enough.";
    report_cnt_rsp.set_result(false);
    report_cnt_rsp.set_reason(reason_);
    MS_LOG(ERROR) << reason_;
    comm_->SendResponse(report_cnt_rsp.SerializeAsString().data(), report_cnt_rsp.SerializeAsString().size(), msg);
    return;
  }
  global_cur_cnt_[name].insert(worker_id);
  ActivateCounterEvent(name);
  report_cnt_rsp.set_result(true);
  report_cnt_rsp.set_reason("success");
  comm_->SendResponse(report_cnt_rsp.SerializeAsString().data(), report_cnt_rsp.SerializeAsString().size(), msg);
  return;
}

void Counter::HandleFollowerIsCountEnoughMsg(std::shared_ptr<core::MessageHandler> msg) {
  RETURN_VOID_IF_NULL(msg);
  IsCountEnoughReq query_cnt_enough_req;
  query_cnt_enough_req.ParseFromArray(msg->data(), msg->len());
  std::string name = query_cnt_enough_req.name();

  std::unique_lock<std::mutex> lock(mutex_[name]);
  if (global_required_cnt_.count(name) == 0) {
    MS_LOG(ERROR) << "Counter for " << name << " is not registered.";
    return;
  }
  IsCountEnoughRsp query_cnt_enough_rsp;
  query_cnt_enough_rsp.set_is_enough(global_cur_cnt_[name].size() == global_required_cnt_[name]);
  lock.unlock();

  std::string query_cnt_enough_rsp_msg = query_cnt_enough_rsp.SerializeAsString();
  comm_->SendResponse(query_cnt_enough_rsp_msg.data(), query_cnt_enough_rsp_msg.size(), msg);
  return;
}

void Counter::ActivateCounterEvent(const std::string &name) {
  MS_LOG(INFO) << "Current count for " << name << " is " << global_cur_cnt_[name].size() << ", required count is "
               << global_required_cnt_[name];
  if (global_cur_cnt_[name].size() == 1) {
    ActivateFirstCntEvent(name);
  }
  if (global_cur_cnt_[name].size() == global_required_cnt_[name]) {
    ActivateLastCntEvent(name);
  }
  return;
}

void Counter::ActivateFirstCntEvent(const std::string &name) {
  MS_LOG(INFO) << "Activating first count event for " << name;
  CounterEvent first_cnt_event;
  first_cnt_event.set_type(CounterEventType::FIRST_CNT);
  first_cnt_event.set_name(name);

  // Broadcast to all follower servers.
  for (uint32_t i = 1; i < server_num_; i++) {
    (void)comm_->SendPbRequest(first_cnt_event, i, core::TcpUserCommand::kCounterEvent);
    // if (!server_node_->Send(core::NodeRole::SERVER, i, req)) {
    //   MS_LOG(ERROR) << "Activate first count event to server " << i << " failed.";
    //   return;
    // }
  }
  // Leader server uses callback.
  counter_handlers_[name].first_cnt_handler(nullptr);
  return;
}

void Counter::ActivateLastCntEvent(const std::string &name) {
  MS_LOG(INFO) << "Activating last count event for " << name;
  CounterEvent last_cnt_event;
  last_cnt_event.set_type(CounterEventType::LAST_CNT);
  last_cnt_event.set_name(name);

  // Broadcast to all follower servers.
  for (uint32_t i = 1; i < server_num_; i++) {
    (void)comm_->SendPbRequest(last_cnt_event, i, core::TcpUserCommand::kCounterEvent);
    // if (!server_node_->Send(core::NodeRole::SERVER, i, req)) {
    //   MS_LOG(ERROR) << "Activate last count event to all servers failed.";
    //   return;
    // }
  }
  // Leader server uses callback.
  counter_handlers_[name].last_cnt_handler(nullptr);
  return;
}

void Counter::HandleCounterEvent(std::shared_ptr<core::MessageHandler> msg) {
  RETURN_VOID_IF_NULL(msg);
  std::string couter_event_rsp_msg = "success";
  comm_->SendResponse(couter_event_rsp_msg.data(), couter_event_rsp_msg.size(), msg);

  CounterEvent counter_event;
  counter_event.ParseFromArray(msg->data(), msg->len());
  auto type = counter_event.type();
  auto name = counter_event.name();
  MS_LOG(INFO) << "Rank " << local_rank_ << " do counter event " << type << " for " << name;
  if (type == CounterEventType::FIRST_CNT) {
    counter_handlers_[name].first_cnt_handler(msg);
  } else if (type == CounterEventType::LAST_CNT) {
    counter_handlers_[name].last_cnt_handler(msg);
  } else {
    MS_LOG(ERROR) << "Counter event type " << type << " is invalid.";
    return;
  }
  return;
}
}  // namespace ps
}  // namespace mindspore
