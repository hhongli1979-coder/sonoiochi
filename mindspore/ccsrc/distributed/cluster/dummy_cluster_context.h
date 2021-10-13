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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_CLUSTER_DUMMY_CLUSTER_CONTEXT_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_CLUSTER_DUMMY_CLUSTER_CONTEXT_H_

#include <map>
#include <set>
#include <string>
#include <memory>
#include <atomic>
#include <vector>

namespace mindspore {
namespace distributed {
namespace cluster {
constexpr char kEnvServerNum[] = "MS_SERVER_NUM";
constexpr char kEnvWorkerNum[] = "MS_WORKER_NUM";
constexpr char kEnvSchedulerHost[] = "MS_SCHED_HOST";
constexpr char kEnvSchedulerPort[] = "MS_SCHED_PORT";

constexpr char kEnvRole[] = "MS_ROLE";
constexpr char kEnvRoleOfServer[] = "MS_SERVER";
constexpr char kEnvRoleOfWorker[] = "MS_WORKER";
constexpr char kEnvRoleOfScheduler[] = "MS_SCHED";
const std::set<std::string> kValidRoleName = {kEnvRoleOfServer, kEnvRoleOfWorker, kEnvRoleOfScheduler};
const std::set<std::string> kNeedExeGraphRole = {kEnvRoleOfWorker};

constexpr char kLocalHost[] = "127.0.0.1";
const uint16_t kDefaultSchedPort = 6667;
const uint16_t kMaxPort = 65535;

constexpr char NCCL_WORLD_GROUP[] = "nccl_world_group";

// This dummy class of ClusterContext for other compiler options like windows or ut.
class ClusterContext {
 public:
  ~ClusterContext() = default;
  ClusterContext(ClusterContext const &) = delete;
  ClusterContext &operator=(const ClusterContext &) = delete;
  static std::shared_ptr<ClusterContext> instance();

  void Initialize() const;
  void Finalize() const;
  uint32_t GetRankId(const std::string &group = "") const;
  uint32_t GetGroupSize(const std::string &group = "") const;
  bool CreateCommunicationGroup(const std::string &group_name, const std::vector<unsigned int> &group_ranks) const;
  bool DestroyCommunicationGroup(const std::string &group_name) const;
  bool NeedExecuteGraph() const;
  std::string node_role() const;
  uint32_t local_rank_id() const;

 private:
  ClusterContext() = default;
};
}  // namespace cluster
}  // namespace distributed
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DISTRIBUTED_CLUSTER_DUMMY_CLUSTER_CONTEXT_H_
