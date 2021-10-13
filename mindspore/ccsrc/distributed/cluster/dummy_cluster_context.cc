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

#include <vector>
#include <string>
#include "distributed/cluster/dummy_cluster_context.h"

namespace mindspore {
namespace distributed {
namespace cluster {
void ClusterContext::Initialize() const {}

void ClusterContext::Finalize() const {}

uint32_t ClusterContext::GetRankId(const std::string &) const { return 0; }

uint32_t ClusterContext::GetGroupSize(const std::string &) const { return 0; }

bool ClusterContext::CreateCommunicationGroup(const std::string &, const std::vector<unsigned int> &) const {
  return true;
}

bool ClusterContext::DestroyCommunicationGroup(const std::string &) const { return true; }

bool ClusterContext::NeedExecuteGraph() const { return true; }

std::string ClusterContext::node_role() const { return ""; }

uint32_t ClusterContext::local_rank_id() const { return 0; }
}  // namespace cluster
}  // namespace distributed
}  // namespace mindspore
