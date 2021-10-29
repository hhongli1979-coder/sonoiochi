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

#include <dlfcn.h>
#include <vector>
#include "cluster/cluster_context.h"
#include "ps/ps_context.h"
#include "debug/common.h"

namespace mindspore {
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
  // Step 1: Load cluster parameters from env or context.
  LoadWorkerNum();
  LoadServerNum();
  LoadSchedulerIp();
  LoadSchedulerPort();
  LoadRole();

  // Step 2: Initialize cluster configuration.
  InitClusterConfig();

  // Step 3: Create node object for this process, which could be Worker, Server or Scheduler.
  CreateNode();

  // Step 4: Build network for this cluster. Every process will block in this method until networking is done.
  if (!BuildNetwork()) {
    MS_LOG(EXCEPTION) << "Building networking for " << ms_role_ << " failed.";
    return;
  }

  // Step 5: Initialize collective library to use NCCL APIs.
  if (ms_role_ == kEnvRoleOfWorker) {
    InitCollectiveLib();
  }

  MS_LOG(INFO) << "Initializing cluster success.";
  is_inited_ = true;
  is_finalized_ = false;
}

void ClusterContext::Finalize() {
  if (is_finalized_) {
    return;
  }
  // In some cases, one node calls the Finish function while other nodes don't. So timeout is acceptable.
  if (!node_->Finish()) {
    MS_LOG(WARNING) << "Finishing node " << ms_role_ << " timeout.";
  }
  if (!node_->Stop()) {
    MS_LOG(ERROR) << "Stopping node " << ms_role_ << " failed.";
    return;
  }
}

uint32_t ClusterContext::GetRankId(const std::string &group) {
  if (ms_role_ != kEnvRoleOfWorker) {
    MS_LOG(WARNING) << "Role " << ms_role_ << " has no group. Return 0 as rank id";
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
  if (ms_role_ != kEnvRoleOfWorker) {
    MS_LOG(WARNING) << "Role " << ms_role_ << " has no group. Return 1 as group size";
    return 1;
  }
  if (cluster_groups_.count(group) == 0) {
    MS_LOG(EXCEPTION) << "The group " << group << " doesn't exist.";
    return UINT32_MAX;
  }
  return cluster_groups_[group].size;
}

bool ClusterContext::CreateCommGroup(const std::string &group_name, const std::vector<unsigned int> &group_ranks) {
  if (!CreateClusterGroup(group_name, group_ranks)) {
    MS_LOG(EXCEPTION) << "Creating cluster group " << group_name << " failed.";
    return false;
  }

  auto unique_id = BroadcastNCCLId(group_name);
  if (!CreateNCCLGroup(group_name, unique_id, group_ranks)) {
    MS_LOG(EXCEPTION) << "Creating NCCL group " << group_name << " failed.";
    return false;
  }
  return true;
}

bool ClusterContext::DestroyGroup(const std::string &group_name) {
  // Delete group info in cluster.
  if (cluster_groups_.count(group_name) == 0) {
    MS_LOG(EXCEPTION) << "The group " << group_name << " does not exist.";
    return false;
  }
  cluster_groups_.erase(group_name);

  // Delete NCCL group info.
  const void *handle = CollectiveInitializer::instance().collective_handle();
  MS_EXCEPTION_IF_NULL(handle);
  auto destroy_nccl_group_funcptr =
    reinterpret_cast<DestroyNCCLGroup>(dlsym(const_cast<void *>(handle), "DestroyNCCLGroup"));
  MS_EXCEPTION_IF_NULL(destroy_nccl_group_funcptr);
  return (*destroy_nccl_group_funcptr)(group_name);
}

std::string ClusterContext::ms_role() const { return ms_role_; }

uint32_t ClusterContext::local_rank_id() const { return local_rank_id_; }

void ClusterContext::LoadWorkerNum() {
  TRY_AND_CATCH_WITH_EXCEPTION((worker_num_ = IntToUint(std::stoi(common::GetEnv(kEnvWorkerNum)))),
                               "The eveironment variable worker number is invalid.");
}

void ClusterContext::LoadServerNum() {
  TRY_AND_CATCH_WITH_EXCEPTION((server_num_ = IntToUint(std::stoi(common::GetEnv(kEnvServerNum)))),
                               "The eveironment variable server number is invalid.");
}

void ClusterContext::LoadSchedulerIp() { scheduler_host_ = common::GetEnv(kEnvSchedulerHost); }

void ClusterContext::LoadSchedulerPort() {
  TRY_AND_CATCH_WITH_EXCEPTION((scheduler_port_ = static_cast<uint16_t>(std::stoi(common::GetEnv(kEnvSchedulerPort)))),
                               "The eveironment variable scheduler_port is invalid.");
  if (scheduler_port_ > kMaxPort) {
    MS_LOG(EXCEPTION) << "The port: " << scheduler_port_ << " is invalid.";
  }
}

void ClusterContext::LoadRole() {
  ms_role_ = common::GetEnv(kEnvRole);
  if (kValidRoleName.count(ms_role_) == 0) {
    MS_LOG(EXCEPTION) << "Role name " << ms_role_ << " is invalid.";
  }
}

void ClusterContext::InitClusterConfig() {
  cluster_config_ =
    std::make_unique<ps::core::ClusterConfig>(worker_num_, server_num_, scheduler_host_, scheduler_port_);
  MS_EXCEPTION_IF_NULL(cluster_config_);
  ps::PSContext::instance()->cluster_config().initial_worker_num = worker_num_;
  ps::PSContext::instance()->cluster_config().initial_server_num = server_num_;
  ps::PSContext::instance()->cluster_config().scheduler_host = scheduler_host_;
  ps::PSContext::instance()->cluster_config().scheduler_port = scheduler_port_;
}

void ClusterContext::CreateNode() {
  if (ms_role_ == kEnvRoleOfWorker) {
    node_ = std::make_shared<ps::core::WorkerNode>();
  } else if (ms_role_ == kEnvRoleOfServer) {
    node_ = std::make_shared<ps::core::ServerNode>();
  } else if (ms_role_ == kEnvRoleOfScheduler) {
    node_ = std::make_shared<ps::core::SchedulerNode>();
  } else {
    MS_LOG(EXCEPTION) << "The role " << ms_role_ << " is invalid.";
    return;
  }
}

bool ClusterContext::BuildNetwork() {
  MS_EXCEPTION_IF_NULL(node_);
  if (!node_->Start()) {
    MS_LOG(EXCEPTION) << "Building network failed.";
    return false;
  }

  rank_id_ = node_->rank_id();
  auto node_role = node_->role();
  switch (node_role) {
    case ps::core::WORKER:
      rank_size_ = worker_num_;
      break;
    case ps::core::SERVER:
      rank_size_ = server_num_;
      break;
    case ps::core::SCHEDULER:
      rank_size_ = 0;
      break;
    default:
      MS_LOG(EXCEPTION) << "The node role " << node_role << " for collective communication is invalid.";
  }
  return true;
}

void ClusterContext::InitCollectiveLib() {
  CollectiveInitializer::instance().DynamicLoadCollectiveLib();
  // Step 1: Create global group.
  CreateGlobalGroup();
  // Step 2: Assign local rank id of gpu device id.
  AssignLocalRankID();
}

void ClusterContext::CreateGlobalGroup() {
  MS_EXCEPTION_IF_NULL(node_);
  std::vector<uint32_t> group_ranks = {};
  for (uint32_t i = 0; i < rank_size_; i++) {
    group_ranks.push_back(i);
  }
  CreateCommGroup(NCCL_WORLD_GROUP, group_ranks);
}

bool ClusterContext::CreateClusterGroup(const std::string &group_name, const std::vector<unsigned int> &group_ranks) {
  ClusterGroupInfo group = {};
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
}  // namespace cluster
}  // namespace mindspore
