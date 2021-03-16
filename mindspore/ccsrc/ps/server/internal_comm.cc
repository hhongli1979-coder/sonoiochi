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

#include "ps/server/internal_comm.h"
#include <memory>

namespace mindspore {
namespace ps {
void InternalComm::Init(std::shared_ptr<TcpCommunicator> comm) {
  MS_EXCEPTION_IF_NULL(comm);
  comm_ = comm;
  server_node_ = comm_->server_node();
  local_rank_ = server_node_->rank_id();
  server_num_ = core::ClusterMetadata::instance()->total_server_num();
  return;
}

uint32_t InternalComm::local_rank() { return local_rank_; }
}  // namespace ps
}  // namespace mindspore
