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

#include "runtime/graph_scheduler/actor/rpc/mux_recv_actor.h"

namespace mindspore {
namespace runtime {
void MuxRecvActor::UpdateStatus() {
  MS_LOG(INFO) << "lzylog begin update is ready status";
  std::unique_lock<std::mutex> is_ready_lock(is_ready_mtx_);
  is_ready_ = true;
  is_ready_cv_.notify_one();
}

void MuxRecvActor::Finalize() {
  std::unique_lock<std::mutex> lock(context_mtx_);
  MS_LOG(WARNING) << "lzylog begin finalize";
  finalized_ = true;

  op_context_ = nullptr;
  context_cv_.notify_all();
  is_ready_cv_.notify_all();
}

void MuxRecvActor::SetMessageHandler() {
  MS_EXCEPTION_IF_NULL(server_);
  server_->SetMessageHandler(std::bind(&MuxRecvActor::HandleMessage, this, std::placeholders::_1));
}

MessageBase *MuxRecvActor::HandleMessage(MessageBase *const msg) {
  MS_LOG(WARNING) << "lzylog trigger run into recv actor"
                  << ", is ready : " << is_ready_.load() << " , is_context_valid_: " << is_context_valid_;
  // Block the message handler if the context is invalid.
  std::unique_lock<std::mutex> lock(context_mtx_);
  MS_LOG(WARNING) << "lzylog trigger run into recv and lock 1";
  context_cv_.wait(lock, [this] { return is_context_valid_ || finalized_; });
  MS_LOG(WARNING) << "lzylog trigger run into recv and lock 2";
  lock.unlock();
  MS_LOG(WARNING) << "lzylog trigger run into recv and lock 3";
  if (finalized_) {
    return distributed::rpc::NULL_MSG;
  }

  MS_LOG(WARNING) << "lzylog begin run into recv actor"
                  << ", is ready : " << is_ready_.load();
  std::unique_lock<std::mutex> is_ready_lock(is_ready_mtx_);
  is_ready_cv_.wait(is_ready_lock, [this] { return is_ready_.load() || finalized_; });
  is_ready_ = false;

  MS_LOG(WARNING) << "lzylog real run into recv actor";
  // MS_LOG(INFO) << "Rpc actor recv message for inter-process edge: " << inter_process_edge_names_;

  if (msg == nullptr || op_context_ == nullptr) {
    return distributed::rpc::NULL_MSG;
  }

  // Save from actor url.
  from_actor_aid_ = msg->From();
  MS_LOG(WARNING) << "lzylog recv actor receive from url: " << from_actor_aid_.Url();
  // MS_LOG(WARNING) << "lzylog recv actor receive to url: " << msg->To().Url();

  ActorDispatcher::Send(GetAID(), &MuxRecvActor::RunOpInterProcessData, msg, op_context_);
  return distributed::rpc::NULL_MSG;
}

void MuxRecvActor::ParseCustomData(size_t msg_data_len, const MessageBase *const msg) {}
}  // namespace runtime
}  // namespace mindspore
