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
#include "distributed/cluster/cluster_context.h"
#include "utils/ms_context.h"
#include "ps/ps_context.h"
#include "debug/common.h"

namespace mindspore {
namespace distributed {
namespace cluster {
ClusterContext::~ClusterContext() {
  if (!is_finalized_) {
    Finalize();
  }
}

std::shared_ptr<ClusterContext> ClusterContext::instance() {
  static std::shared_ptr<ClusterContext> cluster_instance = nullptr;
  if (cluster_instance == nullptr) {
    cluster_instance.reset(new (std::nothrow) ClusterContext());
    MS_EXCEPTION_IF_NULL(cluster_instance);
  }
  return cluster_instance;
}

void ClusterContext::Initialize() {
  if (is_inited_) {
    MS_LOG(INFO) << "The cluster has been initialized.";
    return;
  }

  // Step 2: Initialize cluster configuration.
  InitClusterConfig();

  // Step 4: Build network for this cluster. Every process will block in this method until networking is done.
  if (!BuildCluster()) {
    MS_LOG(EXCEPTION) << "Building networking for " << node_role_ << " failed.";
    return;
  }

  // Step 5: Initialize collective library to use NCCL APIs.
  if (node_role_ == kEnvRoleOfWorker) {
    InitCollectiveCommunication();
  }

  MS_LOG(INFO) << "Initializing cluster success.";
  is_inited_ = true;
  is_finalized_ = false;
}

void ClusterContext::WaitForFinish() {
  MS_EXCEPTION_IF_NULL(node_);
  auto abstract_node = std::dynamic_pointer_cast<ps::core::AbstractNode>(node_);
  if (abstract_node != nullptr) {
    std::unique_lock<std::mutex> lock(wait_finish_mutex_);
    MS_LOG(INFO) << "Wait for this " << node_role_ << " " << rank_id_ << " to finish...";
    wait_finish_cond_.wait(lock, [&] {
      if (is_finalized_.load()) {
        MS_LOG(INFO) << node_role_ << " " << rank_id_ << " is finished.";
      }
      return is_finalized_.load();
    });
  } else {
    // If this node is scheduler, call Finalize which will block the thread.
    Finalize();
  }
}

void ClusterContext::Finalize() {
  if (is_finalized_) {
    return;
  }
  // In some cases, one node calls the Finish function while other nodes don't. So timeout is acceptable.
  if (!node_->Finish()) {
    MS_LOG(WARNING) << "Finishing node " << node_role_ << " timeout.";
  }
  if (!node_->Stop()) {
    MS_LOG(ERROR) << "Stopping node " << node_role_ << " failed.";
    return;
  }
  is_finalized_ = true;
  wait_finish_cond_.notify_all();
}

uint32_t ClusterContext::GetRankId(const std::string &group) {
  if (node_role_ != kEnvRoleOfWorker) {
    MS_LOG(WARNING) << "Role " << node_role_ << " has no group. Return 0 as rank id";
    return 0;
  }
  if (cluster_groups_.count(group) == 0) {
    MS_LOG(EXCEPTION) << "The group " << group << " doesn't exist.";
    return UINT32_MAX;
  }

  uint32_t global_rank = cluster_groups_[group].global_rank;
  auto global_to_group_ranks = cluster_groups_[group].global_to_group_ranks;
  return global_to_group_ranks[global_rank];
}

uint32_t ClusterContext::GetGroupSize(const std::string &group) {
  if (node_role_ != kEnvRoleOfWorker) {
    MS_LOG(WARNING) << "Role " << node_role_ << " has no group. Return 1 as group size";
    return 1;
  }
  if (cluster_groups_.count(group) == 0) {
    MS_LOG(EXCEPTION) << "The group " << group << " doesn't exist.";
    return UINT32_MAX;
  }
  return cluster_groups_[group].size;
}

bool ClusterContext::CreateCommunicationGroup(const std::string &group_name,
                                              const std::vector<unsigned int> &group_ranks) {
  if (!CreateClusterGroup(group_name, group_ranks)) {
    MS_LOG(EXCEPTION) << "Creating cluster group " << group_name << " failed.";
    return false;
  }
#ifdef ENABLE_GPU
  if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kGPUDevice) {
    auto unique_id = BroadcastNCCLId(group_name);
    if (!CreateNCCLGroup(group_name, unique_id, group_ranks)) {
      MS_LOG(EXCEPTION) << "Creating NCCL group " << group_name << " failed.";
      return false;
    }
  }
#endif
  return true;
}

bool ClusterContext::DestroyCommunicationGroup(const std::string &group_name) {
  // Delete group info in cluster.
  if (cluster_groups_.count(group_name) == 0) {
    MS_LOG(EXCEPTION) << "The group " << group_name << " does not exist.";
    return false;
  }
  (void)cluster_groups_.erase(group_name);

#ifdef ENABLE_GPU
  return DestroyNCCLGroup(group_name);
#endif
  return true;
}

bool ClusterContext::NeedExecuteGraph() const {
  if (kNeedExeGraphRole.count(node_role_) != 0) {
    return true;
  }
  return false;
}

std::string ClusterContext::node_role() const { return node_role_; }

uint32_t ClusterContext::local_rank_id() const { return local_rank_id_; }

void ClusterContext::InitClusterConfig() {
  InitRole();
  InitSchedulerIp();
  InitSchedulerPort();
  ps::PSContext::instance()->cluster_config().initial_worker_num = node_role_num_[kEnvWorkerNum];
  ps::PSContext::instance()->cluster_config().initial_server_num = node_role_num_[kEnvServerNum];
  ps::PSContext::instance()->cluster_config().scheduler_host = scheduler_host_;
  ps::PSContext::instance()->cluster_config().scheduler_port = scheduler_port_;
}

bool ClusterContext::BuildCluster() {
  // Create node according to different role.
  if (node_role_ == kEnvRoleOfWorker) {
    node_ = std::make_shared<ps::core::WorkerNode>();
  } else if (node_role_ == kEnvRoleOfServer) {
    node_ = std::make_shared<ps::core::ServerNode>();
  } else if (node_role_ == kEnvRoleOfScheduler) {
    node_ = std::make_shared<ps::core::SchedulerNode>();
  } else {
    MS_LOG(EXCEPTION) << "The role " << node_role_ << " is invalid.";
    return false;
  }
  MS_EXCEPTION_IF_NULL(node_);

  if (!node_->Start()) {
    MS_LOG(EXCEPTION) << "Building network failed.";
    return false;
  }
  rank_id_ = node_->rank_id();
  // The rank size for the specified role is the role number.
  rank_size_ = node_role_num_[node_role_];
  return true;
}

void ClusterContext::InitCollectiveCommunication() {
#ifdef ENABLE_GPU
  CollectiveInitializer::instance().DynamicLoadCollectiveLib();
#endif
  // Create global communication group. This group contains all processes.
  CreateGlobalCommunicationGroup();
#ifdef ENABLE_GPU
  // Assign local rank id of gpu device id.
  AssignLocalRankID();
#endif
}

void ClusterContext::InitRole() {
  node_role_ = common::GetEnv(kEnvRole);
  if (kValidRoleName.count(node_role_) == 0) {
    MS_LOG(EXCEPTION) << "Role name " << node_role_ << " is invalid.";
  }

  TRY_AND_CATCH_WITH_EXCEPTION((node_role_num_[kEnvWorkerNum] = IntToUint(std::stoi(common::GetEnv(kEnvWorkerNum)))),
                               "The eveironment variable worker number is invalid.");

  TRY_AND_CATCH_WITH_EXCEPTION((node_role_num_[kEnvServerNum] = IntToUint(std::stoi(common::GetEnv(kEnvServerNum)))),
                               "The eveironment variable server number is invalid.");
}

void ClusterContext::InitSchedulerIp() {
  scheduler_host_ = common::GetEnv(kEnvSchedulerHost);
  if (scheduler_host_ != kLocalHost) {
    MS_LOG(EXCEPTION) << "Scheduler IP should be 127.0.0.1";
  }
}

void ClusterContext::InitSchedulerPort() {
  TRY_AND_CATCH_WITH_EXCEPTION((scheduler_port_ = static_cast<uint16_t>(std::stoi(common::GetEnv(kEnvSchedulerPort)))),
                               "The eveironment variable scheduler_port is invalid.");
  if (scheduler_port_ > kMaxPort) {
    MS_LOG(EXCEPTION) << "The port: " << scheduler_port_ << " is invalid.";
  }
}

void ClusterContext::RegisterEventCallback() {}

void ClusterContext::CreateGlobalCommunicationGroup() {
  MS_EXCEPTION_IF_NULL(node_);
  std::vector<uint32_t> group_ranks = {};
  for (uint32_t i = 0; i < rank_size_; i++) {
    group_ranks.push_back(i);
  }
  CreateCommunicationGroup(NCCL_WORLD_GROUP, group_ranks);
}

bool ClusterContext::CreateClusterGroup(const std::string &group_name, const std::vector<unsigned int> &group_ranks) {
  CommunicationGroupInfo group = {};
  uint32_t group_rank = 0;
  std::for_each(group_ranks.begin(), group_ranks.end(), [&](const uint32_t &global_rank) {
    group.global_to_group_ranks[global_rank] = group_rank;
    group.group_to_global_ranks[group_rank] = global_rank;
    group_rank++;
  });
  group.size = group_ranks.size();
  group.global_rank = rank_id_;
  group.group_ranks = group_ranks;

  MS_LOG(INFO) << "Create cluster global group " << group_name << " for ranks: " << group_ranks
               << ", group size: " << group.size;
  cluster_groups_[group_name] = group;
  return true;
}

#ifdef ENABLE_GPU
bool ClusterContext::CreateNCCLGroup(const std::string &group_name, const ncclUniqueId &nccl_unique_id,
                                     const std::vector<unsigned int> &group_ranks) {
  MS_LOG(INFO) << "Create NCCL group " << group_name << " ranks " << group_ranks;
  if (cluster_groups_.count(group_name) == 0) {
    MS_LOG(EXCEPTION) << "Cluster group has not been created for " << group_name;
    return false;
  }

  // The NCCL group info use group rank to initialize communicator.
  int group_size = UintToInt(cluster_groups_[group_name].size);
  auto global_to_group_rank = cluster_groups_[group_name].global_to_group_ranks;
  int group_rank = UintToInt(global_to_group_rank[rank_id_]);
  std::vector<int> ranks(group_ranks.begin(), group_ranks.end());

  NcclGroupInfo nccl_group = {group_size, group_rank, nccl_unique_id, nullptr, ranks};
  const void *handle = CollectiveInitializer::instance().collective_handle();
  MS_EXCEPTION_IF_NULL(handle);
  auto add_nccl_group_funcptr = reinterpret_cast<AddNCCLGroup>(dlsym(const_cast<void *>(handle), "AddNCCLGroup"));
  MS_EXCEPTION_IF_NULL(add_nccl_group_funcptr);
  return (*add_nccl_group_funcptr)(group_name, &nccl_group);
}

bool ClusterContext::DestroyNCCLGroup(const std::string &group_name) {
  MS_LOG(INFO) << "Destroy NCCL group " << group_name;
  const void *handle = CollectiveInitializer::instance().collective_handle();
  MS_EXCEPTION_IF_NULL(handle);
  auto destroy_nccl_group_funcptr =
    reinterpret_cast<DeleteNCCLGroup>(dlsym(const_cast<void *>(handle), "DeleteNCCLGroup"));
  MS_EXCEPTION_IF_NULL(destroy_nccl_group_funcptr);
  return (*destroy_nccl_group_funcptr)(group_name);
}

void ClusterContext::AssignLocalRankID() {
  MS_EXCEPTION_IF_NULL(node_);
  char host_name[MAX_HOSTNAME_LEN] = {0};
  if (gethostname(host_name, MAX_HOSTNAME_LEN) != 0) {
    MS_LOG(EXCEPTION) << "Getting host name failed.";
    return;
  }
  size_t host_hash = std::hash<std::string>()(host_name);
  MS_LOG(INFO) << "Host name: " << host_name;

  const uint32_t kRankSize = GetGroupSize();
  uint32_t rank_id = GetRankId();
  size_t all_host_hashs[kRankSize];
  if (rank_id >= kRankSize) {
    MS_LOG(EXCEPTION) << "The rank id " << rank_id << " is invalid. Rank size: " << kRankSize;
    return;
  }
  // Generate the local rank ids for nodes in different hosts.
  all_host_hashs[rank_id] = host_hash;
  if (!CollectiveOpsImpl::GetInstance().AllGather<size_t>(&host_hash, all_host_hashs, 1,
                                                          std::dynamic_pointer_cast<ps::core::AbstractNode>(node_))) {
    MS_LOG(EXCEPTION) << "All gather for host hashes failed.";
    return;
  }

  for (uint32_t global_rank = 0; global_rank < kRankSize; global_rank++) {
    if (global_rank == rank_id) {
      break;
    }
    if (all_host_hashs[global_rank] == all_host_hashs[rank_id]) {
      local_rank_id_++;
    }
  }
  MS_LOG(INFO) << "Local rank id is " << local_rank_id_;
}

ncclUniqueId ClusterContext::BroadcastNCCLId(const std::string &group_name) {
  MS_EXCEPTION_IF_NULL(node_);
  ncclUniqueId unique_id;
  if (cluster_groups_.count(group_name) == 0) {
    MS_LOG(EXCEPTION) << "Cluster group has not been created for " << group_name;
    return unique_id;
  }

  // Only root rank can generate a new NCCL unique id.
  auto group_ranks = cluster_groups_[group_name].group_ranks;
  if (rank_id_ == group_ranks[0]) {
    const void *handle = CollectiveInitializer::instance().collective_handle();
    MS_EXCEPTION_IF_NULL(handle);
    auto nccl_id_funcptr = reinterpret_cast<NcclUniqueId>(dlsym(const_cast<void *>(handle), "nccl_unique_id"));
    MS_EXCEPTION_IF_NULL(nccl_id_funcptr);
    unique_id = (*nccl_id_funcptr)();
  }
  if (!CollectiveOpsImpl::GetInstance().Broadcast<char>(&unique_id, &unique_id, sizeof(unique_id), 0,
                                                        std::dynamic_pointer_cast<ps::core::AbstractNode>(node_),
                                                        cluster_groups_[group_name])) {
    MS_LOG(EXCEPTION) << "Broadcast NCCL unique id failed.";
    return unique_id;
  }
  return unique_id;
}
#endif
}  // namespace cluster
}  // namespace distributed
}  // namespace mindspore
