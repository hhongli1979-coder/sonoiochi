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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_CLUSTER_CLUSTER_CONTEXT_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_CLUSTER_CLUSTER_CONTEXT_H_

#include <map>
#include <set>
#include <string>
#include <memory>
#include <atomic>
#include <vector>
#include "utils/log_adapter.h"
#include "utils/ms_utils.h"

#include "fl/server/collective_ops_impl.h"
#include "ps/core/cluster_config.h"
#include "ps/core/node.h"
#include "ps/core/worker_node.h"
#include "ps/core/server_node.h"
#include "ps/core/scheduler_node.h"

#ifdef ENABLE_GPU
#include "runtime/device/gpu/distribution/collective_init.h"
#include "runtime/device/gpu/distribution/collective_common.h"
#endif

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

#ifdef ENABLE_GPU
// GPU collective handler symbols for NCCL.
using CollectiveInitializer = mindspore::device::gpu::CollectiveInitializer;
using NcclGroupInfo = mindspore::device::gpu::NcclGroupInfo;
using NcclUniqueId = ncclUniqueId (*)();
using AddNCCLGroup = bool (*)(const std::string &, NcclGroupInfo *);
using DeleteNCCLGroup = bool (*)(const std::string &);
#endif

using CollectiveOpsImpl = mindspore::fl::server::CollectiveOpsImpl;
using CommunicationGroupInfo = mindspore::fl::server::CommunicationGroupInfo;

class ClusterContext {
 public:
  ~ClusterContext();
  ClusterContext(ClusterContext const &) = delete;
  ClusterContext &operator=(const ClusterContext &) = delete;
  static std::shared_ptr<ClusterContext> instance();

  // Initialize the cluster configuration and build network.
  void Initialize();

  // This method should be called to block the thread.
  void WaitForFinish();

  // Finalize the cluster and process exits.
  void Finalize();

  // Get rank id of this process in the specified group.
  uint32_t GetRankId(const std::string &group = NCCL_WORLD_GROUP);

  // Get group size of the specified group.
  uint32_t GetGroupSize(const std::string &group = NCCL_WORLD_GROUP);

  // Create collective communication group.
  bool CreateCommunicationGroup(const std::string &group_name, const std::vector<unsigned int> &group_ranks);

  // Destroy collective communication group.
  bool DestroyCommunicationGroup(const std::string &group_name);

  // Whether this process need to execute the graph.
  bool NeedExecuteGraph() const;

  std::string node_role() const;
  uint32_t local_rank_id() const;

 private:
  ClusterContext()
      : is_inited_(false),
        is_finalized_(true),
        node_role_num_({}),
        scheduler_host_(kLocalHost),
        scheduler_port_(kDefaultSchedPort),
        node_(nullptr),
        node_role_(kEnvRoleOfWorker),
        rank_id_(0),
        local_rank_id_(0),
        rank_size_(0),
        cluster_config_(nullptr),
        cluster_groups_({}) {}

  // This initializing cluster configuration method must be called after Load* methods.
  void InitClusterConfig();

  // The process participates in networking and this method will not return until the networking is done.
  bool BuildCluster();

  // Initialize collective library to use NCCL APIs.
  void InitCollectiveCommunication();

  // Load the cluster configuration like worker number, server number and etc.
  void InitRole();
  void InitSchedulerIp();
  void InitSchedulerPort();

  // Register event callbacks for NODE_TIMEOUT, SCHEDULER_TIMEOUT, etc.
  void RegisterEventCallback();

  // Create the global group for all nodes with the same role.
  void CreateGlobalCommunicationGroup();

  // Cluster group is similar to MPI group. It's created on the host side for collective communication.
  bool CreateClusterGroup(const std::string &group_name, const std::vector<unsigned int> &group_ranks);

#ifdef ENABLE_GPU
  bool CreateNCCLGroup(const std::string &group_name, const ncclUniqueId &nccl_unique_id,
                       const std::vector<unsigned int> &group_ranks);
  bool DestroyNCCLGroup(const std::string &group_name);

  // Generate local rank id for this process. The local rank id is used as device id.
  void AssignLocalRankID();

  // Root process generates ncclUniqueId and broadcast to other processes.
  ncclUniqueId BroadcastNCCLId(const std::string &group_name);
#endif

  // The flag that whether this cluster context instance is already initialized.
  std::atomic_bool is_inited_;

  // The flag that whether this cluster context instance is already finalized.
  std::atomic_bool is_finalized_;

  // The condition variable and mutex about exiting status of this node.
  std::mutex wait_finish_mutex_;
  std::condition_variable wait_finish_cond_;

  // Cluster configuration.
  std::map<std::string, uint32_t> node_role_num_;
  std::string scheduler_host_;
  uint16_t scheduler_port_;

  // The node could be Worker, Server or Scheduler, etc.
  std::shared_ptr<ps::core::Node> node_;

  // The role of this process in the cluster.
  std::string node_role_;

  // The global rank id of this process. Including worker and server.
  uint32_t rank_id_;

  // This process's local rank id.
  uint32_t local_rank_id_;

  // The global rank size of this role. If this is a worker, rank_size_ is equal to worker_num_.
  uint32_t rank_size_;

  // The configuration of this cluster.
  std::unique_ptr<ps::core::ClusterConfig> cluster_config_;

  // Group name to group info map.
  std::map<std::string, CommunicationGroupInfo> cluster_groups_;
};
}  // namespace cluster
}  // namespace distributed
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DISTRIBUTED_CLUSTER_CLUSTER_CONTEXT_H_
