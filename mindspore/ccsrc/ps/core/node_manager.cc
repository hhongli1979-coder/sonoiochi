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

#include "ps/core/node_manager.h"

namespace mindspore {
namespace ps {
namespace core {
void NodeManager::InitNode() {
  initial_total_node_num_ =
    ClusterConfig::instance()->initial_server_num() + ClusterConfig::instance()->initial_worker_num();
  ClusterMetadata::instance()->Init(ClusterConfig::instance()->initial_worker_num(),
                                    ClusterConfig::instance()->initial_server_num());
  total_node_num_ = initial_total_node_num_;
  InitState();
}

int NodeManager::NextRankId(const RegisterMessage &register_message) {
  std::lock_guard<std::mutex> lock(assign_rank_id_mutex_);
  int rank_id = -1;

  const std::string &node_id = register_message.node_id();
  if (nodes_info_.find(node_id) != nodes_info_.end()) {
    rank_id = nodes_info_[node_id].rank_id_;
    MS_LOG(INFO) << "The node id: " << node_id << " is already assigned!";
    return rank_id;
  }

  if (register_message.role() == NodeRole::SERVER) {
    const std::string &ip = register_message.ip();
    uint32_t port = register_message.port();

    rank_id = ++next_server_rank_id_;
    if (IntToUint(rank_id) >= ClusterMetadata::instance()->total_server_num()) {
      MS_LOG(WARNING) << "The rank id is greater than the number of servers.";
      rank_id = -1;
      --next_server_rank_id_;
    }
    NodeInfo node_info;
    node_info.node_role_ = NodeRole::SERVER;
    node_info.node_id_ = node_id;
    node_info.rank_id_ = rank_id;
    node_info.ip_ = ip;
    node_info.port_ = port;
    nodes_info_[node_id] = node_info;
    MS_LOG(INFO) << "The server node id:" << node_id << ",node ip: " << node_info.ip_ << ",node port:" << port
                 << " assign rank id:" << rank_id;
  } else if (register_message.role() == NodeRole::WORKER) {
    rank_id = ++next_worker_rank_id_;
    if (IntToUint(rank_id) >= ClusterMetadata::instance()->total_worker_num()) {
      MS_LOG(WARNING) << "The rank id is greater than the number of workers.";
      rank_id = -1;
      --next_worker_rank_id_;
    }
    NodeInfo node_info;
    node_info.node_role_ = NodeRole::WORKER;
    node_info.node_id_ = node_id;
    node_info.rank_id_ = rank_id;
    nodes_info_[node_id] = node_info;
    MS_LOG(INFO) << "The worker node id:" << node_id << " assign rank id:" << rank_id;
  }
  return rank_id;
}

void NodeManager::UpdateHeartbeat(const std::string &node_id) {
  std::lock_guard<std::mutex> lock(heartbeat_mutex_);
  NodeInfo node_info = nodes_info_[node_id];
  struct timeval current_time {};
  (void)gettimeofday(&current_time, nullptr);
  heartbeats_[node_id] = current_time;
  MS_LOG(DEBUG) << "The node role: " << CommUtil::NodeRoleToString(node_info.node_role_) << ", the node id:" << node_id
                << ", the node rank id:" << node_info.rank_id_ << " the current time is: " << current_time.tv_sec;
}

void NodeManager::UpdateNodeFinishState(const std::string &node_id) { heartbeats_finish_nodes_.insert(node_id); }

void NodeManager::UpdateNodeScaleOutState(const std::string &node_id) { heartbeats_scale_out_nodes_.insert(node_id); }

void NodeManager::UpdateNodeScaleInState(const std::string &node_id) { heartbeats_scale_in_nodes_.insert(node_id); }

bool NodeManager::CheckNodesFinishState() { return heartbeats_finish_nodes_.size() == nodes_info_.size(); }

bool NodeManager::CheckNodesScaluOutState() { return SizeToInt(heartbeats_scale_out_nodes_.size()) == total_node_num_; }

bool NodeManager::CheckNodesScaleInState() { return SizeToInt(heartbeats_scale_in_nodes_.size()) == total_node_num_; }

std::vector<ServersMeta> NodeManager::FetchServersMeta() {
  std::vector<ServersMeta> servers_meta_list;
  for (auto it = nodes_info_.begin(); it != nodes_info_.end(); ++it) {
    if (it->second.node_role_ == NodeRole::SERVER) {
      ServersMeta servers_meta;
      servers_meta.set_rank_id(it->second.rank_id_);
      servers_meta.set_ip(it->second.ip_);
      servers_meta.set_port(it->second.port_);
      servers_meta_list.push_back(servers_meta);
    }
  }
  return servers_meta_list;
}

void NodeManager::UpdateCluster() {
  // 1. update cluster timeout state
  struct timeval current_time {};
  (void)gettimeofday(&current_time, nullptr);
  timeout_nodes_info_.clear();
  for (auto it = heartbeats_.begin(); it != heartbeats_.end(); ++it) {
    if (it->second.tv_sec + ClusterConfig::instance()->heartbeat_timeout() < current_time.tv_sec) {
      MS_LOG(WARNING) << "The node id:" << it->first << " is timeout!";
      timeout_nodes_info_[it->first] = nodes_info_[it->first];
    }
  }
  if (!timeout_nodes_info_.empty()) {
    UpdateNodeState(NodeState::IS_NODE_TIMEOUT, true);
    for (auto it = timeout_nodes_info_.begin(); it != timeout_nodes_info_.end(); ++it) {
      finish_nodes_id_.insert(it->first);
    }
  }

  // 2. update cluster finish state
  if (SizeToInt(finish_nodes_id_.size()) == total_node_num_ ||
      SizeToInt(finish_nodes_id_.size()) == current_node_num_) {
    UpdateClusterState(ClusterState::IS_CLUSTER_FINISH, true);
    UpdateClusterState(ClusterState::IS_CLUSTER_READY, true);
  }

  // 3. update cluster ready state
  if (SizeToInt(nodes_info_.size()) == total_node_num_) {
    UpdateClusterState(ClusterState::IS_CLUSTER_READY, true);
  }

  if (CheckNodesScaluOutState()) {
    UpdateClusterState(ClusterState::IS_CLUSTER_SCALE_OUT, true);
  }

  if (CheckNodesScaleInState()) {
    UpdateClusterState(ClusterState::IS_CLUSTER_SCALE_IN, true);
  }
}

void NodeManager::CheckClusterTimeout() {
  if (total_node_num_ != SizeToInt(nodes_info_.size())) {
    MS_LOG(WARNING) << "The cluster is not ready after " << ClusterConfig::instance()->cluster_available_timeout()
                    << " seconds,so finish the cluster, and change total node number from " << total_node_num_ << " to "
                    << nodes_info_.size();
    current_node_num_ = nodes_info_.size();
    UpdateNodeState(ClusterState::IS_CLUSTER_TIMEOUT, true);
  }
}

void NodeManager::AddFinishNode(const std::string &finish_message) { finish_nodes_id_.insert(finish_message); }

std::unordered_map<std::string, NodeInfo> &NodeManager::nodes_info() { return nodes_info_; }

std::unordered_map<int32_t, bool> &NodeManager::nodes_states() {
  std::lock_guard<std::mutex> lk(node_mutex_);
  return node_state_;
}

std::unordered_map<int32_t, bool> &NodeManager::cluster_states() {
  std::lock_guard<std::mutex> lk(cluster_mutex_);
  return cluster_state_;
}

void NodeManager::UpdateNodeState(int32_t state, bool value) {
  std::lock_guard<std::mutex> lk(node_mutex_);
  node_state_[state] = value;
}

void NodeManager::UpdateClusterState(int32_t state, bool value) {
  std::lock_guard<std::mutex> lk(cluster_mutex_);
  cluster_state_[state] = value;
}

bool NodeManager::GetNodeState(int32_t state) {
  std::lock_guard<std::mutex> lk(node_mutex_);
  if (node_state_.count(state)) {
    return node_state_[state];
  }
  return false;
}

bool NodeManager::GetClusterState(int32_t state) {
  std::lock_guard<std::mutex> lk(cluster_mutex_);
  if (cluster_state_.count(state)) {
    return cluster_state_[state];
  }
  return false;
}

void NodeManager::set_total_node_num(const int32_t &node_num) { total_node_num_ = node_num; }

void NodeManager::InitState() {
  node_state_[NodeState::IS_NODE_TIMEOUT] = false;
  node_state_[NodeState::IS_NODE_READY_SCALE_OUT] = false;
  node_state_[NodeState::IS_NODE_READY_SCALE_IN] = false;
  node_state_[NodeState::IS_NODE_FINISH] = false;

  cluster_state_[ClusterState::IS_CLUSTER_READY] = false;
  cluster_state_[ClusterState::IS_CLUSTER_FINISH] = false;
  cluster_state_[ClusterState::IS_CLUSTER_TIMEOUT] = false;
  cluster_state_[ClusterState::IS_CLUSTER_SCALE_OUT] = false;
  cluster_state_[ClusterState::IS_CLUSTER_SCALE_IN] = false;
}
}  // namespace core
}  // namespace ps
}  // namespace mindspore
