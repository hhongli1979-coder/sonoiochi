/**
 * Copyright 2022-2024 Huawei Technologies Co., Ltd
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

#include "plugin/res_manager/ascend/collective/ascend_communication_group.h"
#if defined(_WIN32) || defined(_WIN64)
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
// #include <sys/socket.h>
#endif
#include <map>
#include <variant>
#include <unordered_map>
#include <algorithm>
#include "include/backend/distributed/collective/collective_manager.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "plugin/res_manager/ascend/hccl_adapter/hccl_adapter.h"
#include "plugin/res_manager/ascend/collective/hccl_watch_dog_thread.h"
#include "plugin/res_manager/ascend/collective/ascend_collective_comm_lib.h"
#include "utils/ms_context.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "include/backend/distributed/cluster/cluster_context.h"
#include "include/backend/distributed/collective/collect_hccl_init_info.h"
#include "plugin/res_manager/ascend/hal_manager/ascend_err_manager.h"

namespace mindspore {
namespace device {
namespace ascend {
constexpr uint32_t kHcclCommConfigNslbDp = 6;
AscendCommunicationGroup::AscendCommunicationGroup(
  const std::string &name, const std::vector<uint32_t> &group_ranks, uint32_t global_rank, uint32_t local_group_rank,
  uint32_t local_group_size, const std::unordered_map<std::string, std::variant<uint32_t, std::string>> &hccl_config)
    : CommunicationGroup(name, group_ranks, global_rank, local_group_rank, local_group_size),
      unique_id_({}),
      comm_(nullptr),
      hccl_config_(hccl_config) {
  auto ret = memset_s(inner_comm_name_, INNER_COMM_NAME_MAX_LENGTH, 0x00, INNER_COMM_NAME_MAX_LENGTH);
  if (ret != EOK) {
    MS_LOG(ERROR) << "memset_s errorno: " << ret;
  }
}

bool AscendCommunicationGroup::Initialize(void *root_info) {
  if (initialized_) {
    return true;
  }
  if (hccl::HcclAdapter::GetInstance().UseHcclCM()) {
    // If using hccl CM envs to launch distributed job, no need to call HcclCommInitRootInfo. The group will be
    // initialized in rank table way.
    initialized_ = true;
    return true;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  (void)CALL_ASCEND_API(aclrtSetDevice, device_id);
  uint32_t group_rank;
  auto group_size = size_;
  if (!common::GetEnv(kSimulationLevel).empty()) {
    group_size = 1;
    group_rank = 0;
  } else {
    group_rank = GetGroupRank(global_rank_);
  }
  // Generate HcclCommConfig.
  HcclCommConfig config = CreateHcclCommConfig();
  // Call HCCL initialize comm API.
  bool ret = false;
  std::string rank_table_file_path = common::GetEnv("RANK_TABLE_FILE");
  if (!rank_table_file_path.empty() && common::GetEnv(kSimulationLevel).empty() &&
      !distributed::cluster::ClusterContext::instance()->enable_cross_cluster()) {
    ret = InitByRankTable(rank_table_file_path, group_size, group_rank, &config);
  } else {
    ret = InitByRootInfoConfig(root_info, group_size, group_rank, config);
  }
  if (!ret) {
    return false;
  }
  // Get HCCL comm name which is used in graph sink mode for GE.
  if (HcclGetCommName(comm_, inner_comm_name_) != static_cast<int32_t>(HCCL_SUCCESS)) {
    const string &error_message = ErrorManagerAdapter::GetErrorMessage(true);
    MS_LOG(ERROR) << "HcclGetCommName failed. " + error_message;
    return false;
  }
  initialized_ = true;

  // Initialize watch dog for global communication group.
  if (ms_context->get_param<bool>(MS_CTX_ENABLE_HCCL_WATCHDOG) && common::GetEnv(kSimulationLevel).empty()) {
    MS_LOG(INFO) << "Start initializing hccl watchdog on device side for group: " << name_
                 << ", rank: " << global_rank_;
    HcclWatchDogManager::GetInstance().AddHandler(std::make_unique<HcclWatchDogHandler>(global_rank_, name_, comm_));
    auto handle_size = HcclWatchDogManager::GetInstance().HandleSize();
    (void)HcclWatchDogManager::GetInstance().InitHandler(handle_size);
    MS_LOG(INFO) << "hccl watchdog on device side is successfully initialized.";
  }
  distributed::collective::CollectiveManager::instance()->CacheInitedGroups(name_);
  (void)CALL_ASCEND_API(aclrtResetDevice, device_id);
  return true;
}

bool AscendCommunicationGroup::Finalize() {
  if (!initialized_) {
    return true;
  }
  if (hccl::HcclAdapter::GetInstance().UseHcclCM()) {
    // If using hccl CM envs to launch distributed job, comm_ is not initialized. So directly return.
    initialized_ = false;
    return true;
  }

  // This function will be called at a lonesome thread that has no rtContext, so HcclCommDestroy will be failed.
  // Delete these codes when these threads can be bind.
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  (void)CALL_ASCEND_API(aclrtSetDevice, device_id);
  HcclWatchDogManager::GetInstance().DestroyHandlerByName(name_);
  (void)HcclCommDestroy(comm_);
  (void)CALL_ASCEND_API(aclrtResetDevice, device_id);
  initialized_ = false;
  comm_ = nullptr;
  return true;
}

void AscendCommunicationGroup::InitHcclCommConfig(HcclCommConfig *config) {
  HcclCommConfigInit(config);
  auto instance = distributed::collective::CollectHcclInitInfo::GetInstance();
  uint32_t buffsize = instance->GetBuffsize(name_);
  config->hcclBufferSize = buffsize == 0 ? HCCL_COMM_DEFAULT_BUFFSIZE : buffsize;

  // The hcclDeterministic configured for the communicator is preferentially based on the parameter in the context,
  // or if this parameter is not configured, hcclDeterministic is configured based on the environment variable
  // 'HCCL_DETERMINISTIC'.
  std::string env_hccl_deterministic = common::GetEnv("HCCL_DETERMINISTIC");
  config->hcclDeterministic = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DETERMINISTIC) == "ON"
                                ? 1
                                : (env_hccl_deterministic == "true" ? 1 : 0);
}

HcclCommConfig AscendCommunicationGroup::CreateHcclCommConfig() {
  HcclCommConfig config;
  InitHcclCommConfig(&config);

  // Set up nslb-dp config.
  if (isSupportConfigParameter(kHcclCommConfigNslbDp)) {
    uint64_t job_id = 0;
    uint32_t node_id = 0;
    if (SetNslbCommConfig(&job_id, &node_id)) {
      config.hcclJobId = job_id;
      config.hcclNodeId = node_id;
    } else {
      MS_LOG(WARNING) << "Failed to set hcclJobId and hcclNodeId for NSLB-DP.";
    }
  }

  if (hccl_config_.empty()) {
    return config;
  }

  // Parameters passed to HCCL via API's config have higher priority than those set in the environment variableThe.
  if (hccl_config_.find("hccl_buffer_size") != hccl_config_.end()) {
    if (!std::holds_alternative<uint32_t>(hccl_config_["hccl_buffer_size"])) {
      MS_LOG(EXCEPTION)
        << "Failed to set hcclBufferSize. Type of hccl_buffer_size in GroupOptions should be unsigned integer.";
    }
    config.hcclBufferSize = std::get<uint32_t>(hccl_config_["hccl_buffer_size"]);
  }

  return config;
}

bool AscendCommunicationGroup::InitByRootInfoConfig(void *root_info, uint32_t group_size, uint32_t group_rank,
                                                    const HcclCommConfig &config) {
  MS_LOG(WARNING) << "Start to initialize communicator by HcclCommInitRootInfoConfig for " << name_
                  << ", hcclBufferSize is " << config.hcclBufferSize << " MB, hcclDeterministic is "
                  << config.hcclDeterministic;
  unique_id_ = *(static_cast<HcclRootInfo *>(root_info));
  // MindSpore 2.5 uses HcclCommInitRootInfo to avoid using hcclconfig feature.
  if (hccl::HcclAdapter::GetInstance().HcclCommInitRootInfoConfig(static_cast<uint32_t>(group_size), &unique_id_,
                                                                  static_cast<uint32_t>(group_rank), &config,
                                                                  &comm_) != static_cast<int32_t>(HCCL_SUCCESS)) {
    const string &error_message = ErrorManagerAdapter::GetErrorMessage(true);
    MS_LOG(ERROR) << "HcclCommInitRootInfoConfig failed. " + error_message;
    return false;
  }
  MS_LOG(WARNING) << "End to initialize communicator by HcclCommInitRootInfoConfig for " << name_;
  return true;
}

bool AscendCommunicationGroup::InitByRankTable(std::string rank_table, uint32_t group_size, uint32_t group_rank,
                                               HcclCommConfig *config) {
  if (name_ == kHCCLGlobalGroupName) {
    // Initialize global communicator by 'HcclCommInitClusterInfoConfig'.
    MS_LOG(WARNING) << "Start to initialize communicator by HcclCommInitClusterInfoConfig for " << name_
                    << ", hcclBufferSize is " << config->hcclBufferSize << " MB. hcclDeterministic is "
                    << config->hcclDeterministic;
    if (hccl::HcclAdapter::GetInstance().HcclCommInitClusterInfoConfig(static_cast<const char *>(rank_table.c_str()),
                                                                       static_cast<uint32_t>(global_rank_), config,
                                                                       &comm_) != static_cast<int32_t>(HCCL_SUCCESS)) {
      const string &error_message = ErrorManagerAdapter::GetErrorMessage(true);
      MS_LOG(ERROR) << "HcclCommInitClusterInfoConfig failed. " + error_message;
      return false;
    }
    MS_LOG(WARNING) << "End to initialize communicator by HcclCommInitClusterInfoConfig for " << name_;
  } else {
    // split sub communicator from global communicator by 'HcclCreateSubCommConfig'.
    MS_LOG(WARNING) << "Start to initialize communicator by HcclCreateSubCommConfig for " << name_
                    << ", hcclBufferSize is " << config->hcclBufferSize << " MB. hcclDeterministic is "
                    << config->hcclDeterministic;
    // The HCCL global communicator. This is used as a parameter to segment sub communicator if initializing with
    // 'HcclCreateSubCommConfig'.
    auto global_comm = AscendCollectiveCommLib::GetInstance().HcclCommunicator(kHCCLGlobalGroupName);
    MS_EXCEPTION_IF_NULL(global_comm);
    std::hash<std::string> to_hash;
    size_t sub_comm_id = to_hash(name_);
    if (hccl::HcclAdapter::GetInstance().HcclCreateSubCommConfig(
          &global_comm, static_cast<uint32_t>(group_size), group_ranks_.data(), static_cast<uint64_t>(sub_comm_id),
          static_cast<uint32_t>(group_rank), config, &comm_) != static_cast<int32_t>(HCCL_SUCCESS)) {
      const string &error_message = ErrorManagerAdapter::GetErrorMessage(true);
      MS_LOG(ERROR) << "HcclCreateSubCommConfig failed. " + error_message;
      return false;
    }
    MS_LOG(WARNING) << "End to initialize communicator by HcclCreateSubCommConfig for " << name_;
  }
  return true;
}

void *AscendCommunicationGroup::GenerateRootInfo(size_t *root_info_size) {
  *root_info_size = sizeof(unique_id_);
  if (!common::GetEnv(kSimulationLevel).empty() && !hccl::HcclAdapter::GetInstance().UseHcclCM()) {
    if (HcclGetRootInfo(&unique_id_) != static_cast<int32_t>(HCCL_SUCCESS)) {
      return nullptr;
    }
    return &unique_id_;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  (void)CALL_ASCEND_API(aclrtSetDevice, device_id);
  uint32_t group_rank = GetGroupRank(global_rank_);
  if (group_rank == 0) {
    if (hccl::HcclAdapter::GetInstance().UseHcclCM()) {
      // If using hccl CM envs to launch distributed job, no need to call HcclGetRootInfo.
      return &unique_id_;
    }
    if (HcclGetRootInfo(&unique_id_) != static_cast<int32_t>(HCCL_SUCCESS)) {
      MS_LOG(ERROR) << "Failed to get HCCL unique id: " << CALL_ASCEND_API(aclGetRecentErrMsg);
      return nullptr;
    }
  }
  return &unique_id_;
}

uint32_t ip_to_uint32(const std::string &ip_addr) {
  // Windows needs to startup Winsock.
#if defined(_WIN32) || defined(_WIN64)
  WSADATA wsaData;
  if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
    MS_LOG(WARNING) << "WSAStartup failed!";
    return 0;
  }
#endif

  struct sockaddr_in sa = {};
  bool success_flag = (inet_pton(AF_INET, ip_addr.c_str(), &sa.sin_addr) == 1);
  uint32_t result = success_flag ? ntohl(sa.sin_addr.s_addr) : 0;

#if defined(_WIN32) || defined(_WIN64)
  WSACleanup();
#endif

  if (!success_flag) {
    MS_LOG(WARNING) << "Invalid IPv4 address: " << ip_addr;
  }
  return result;
}

bool AscendCommunicationGroup::SetNslbCommConfig(uint64_t *job_id, uint32_t *node_id) {
  MS_EXCEPTION_IF_NULL(job_id);
  MS_EXCEPTION_IF_NULL(node_id);
  std::string master_addr = common::GetEnv("MS_SCHED_HOST");
  if (master_addr.empty()) {
    MS_LOG(WARNING) << "MS_SCHED_HOST is not set, will not set hccl comm config for NSLB-DP.";
    return false;
  }
  uint32_t master_ip = ip_to_uint32(master_addr);
  if (master_ip == 0) {
    MS_LOG(WARNING) << "master_ip is 0, will not set hccl comm config for NSLB-DP.";
    return false;
  }

  if (common::GetEnv("MS_SCHED_PORT").empty()) {
    MS_LOG(WARNING) << "MS_SCHED_PORT is not set, will not set hccl comm config for NSLB-DP.";
    return false;
  }
  uint32_t master_port = static_cast<uint32_t>(std::stoi(common::GetEnv("MS_SCHED_PORT")));

  uint32_t node_rank;
  std::string env_node_rank = common::GetEnv("MS_NODE_RANK");
  if (!env_node_rank.empty() && std::stoi(env_node_rank) >= 0) {
    node_rank = static_cast<uint32_t>(std::stoi(env_node_rank));
  } else {
    std::string worker_addr = common::GetEnv("MS_WORKER_IP");
    if (worker_addr.empty()) {
      MS_LOG(WARNING) << "MS_WORKER_IP is not set while MS_NODE_RANK is not set to a non-negative integer, will not "
                         "set hccl comm config for NSLB-DP.";
      return false;
    }
    node_rank = ip_to_uint32(worker_addr);
    if (node_rank == 0) {
      MS_LOG(WARNING) << "node_rank is 0, will not set hccl comm config for NSLB-DP.";
      return false;
    }
  }

  *job_id = ((uint64_t)master_ip << 32) | master_port;
  *node_id = node_rank;
  return true;
}

bool AscendCommunicationGroup::IsSupportConfigParameter(uint32_t config_parameter) {
  return config_parameter < hccl::HcclAdapter::GetInstance().HcclGetCommConfigCapability();
}

const HcclComm &AscendCommunicationGroup::hccl_communicator() const { return comm_; }

std::string AscendCommunicationGroup::inner_comm_name() const { return inner_comm_name_; }
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
