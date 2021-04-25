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

#ifndef MINDSPORE_CCSRC_PS_COMMON_COMMON_H_
#define MINDSPORE_CCSRC_PS_COMMON_COMMON_H_

#include <map>
#include <string>
#include <numeric>
#include <climits>
#include <memory>
#include <functional>
#include <unordered_map>

#include "proto/ps.pb.h"
#include "ps/ps_context.h"
#include "ps/core/communicator/http_message_handler.h"
#include "ps/core/communicator/message_handler.h"
#include "ps/core/communicator/tcp_server.h"
#include "ps/core/node_info.h"
#include "ir/anf.h"
#include "utils/utils.h"
#include "ir/dtype/type_id.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "schema/fl_job_generated.h"
#include "schema/cipher_generated.h"
#include "schema/model_generated.h"
#include "schema/ops_generated.h"
#include "ps/server/device_meta.h"

namespace mindspore {
namespace ps {
// Definitions for the server framework.
enum class ServerMode { kParameterServer, kFederatedLearning };
enum class CommType { kHttp, kTCP };
enum class AggregationType { kFedAvg, kFedAdam, kFedAdagarg, FedMeta, kQffl, kDenseGradAccum, kSparseGradAccum };
enum class TcpUserCommand {
  kPush,
  kPull,
  kReportCount,
  kQueryCntEnough,
  kResetCount,
  kGetValue,
  kPutValue,
  kCounterEvent
};
enum class ElasticScalingState {
  kInit = 0,
  kGettingReady,  // This indicates the module is trying to get ready for elastic scaling.
  kReady,
  kDone
};

const std::unordered_map<TcpUserCommand, std::string> kUserCommandToMsgType = {
  {TcpUserCommand::kPush, "push"},
  {TcpUserCommand::kPull, "pull"},
  {TcpUserCommand::kReportCount, "reportCount"},
  {TcpUserCommand::kQueryCntEnough, "queryCntEnough"},
  {TcpUserCommand::kResetCount, "resetCnt"},
  {TcpUserCommand::kGetValue, "getValue"},
  {TcpUserCommand::kPutValue, "putValue"},
  {TcpUserCommand::kCounterEvent, "counterEvent"},
};

typedef struct {
  void *input_addr;
  size_t input_size;
} PushInput;
using PushInputs = std::map<std::string, PushInput>;

using kernel::AddressPtr;
using kernel::CPUKernel;
using FBBuilder = flatbuffers::FlatBufferBuilder;
using TimeOutCb = std::function<void(void)>;
using StopTimerCb = std::function<void(void)>;
using FinishIterCb = std::function<void(void)>;
using FinalizeCb = std::function<void(void)>;
using MessageCallBack = std::function<void(std::shared_ptr<core::MessageHandler>)>;
using HttpMsgCallBack = std::function<void(std::shared_ptr<core::HttpMessageHandler>)>;
using TcpMsgCallBack = std::function<void(std::shared_ptr<core::TcpConnection> conn,
                                          std::shared_ptr<core::MessageMeta> meta, DataPtr data, size_t size)>;
using OnNodeEventCallback = std::function<void(const core::NodeEvent &)>;
using CertainEventCallBack = std::function<void(void)>;
using ModuleScalingBarrier = std::function<void(void)>;
using ModuleScalingHandler = std::function<void(void)>;
using ServerStoppedHandler = std::function<void(void)>;

using NameToIndex = std::map<std::string, std::map<std::string, size_t>>;
const NameToIndex kMomentumNameToIdx = {
  {"inputs", {{"weight", 0}, {"accum", 1}, {"lr", 2}, {"grad", 3}, {"momentum", 4}}}, {"outputs", {}}};
const NameToIndex kAdamNameToIdx = {{"inputs",
                                     {{"weight", 0},
                                      {"m", 1},
                                      {"v", 2},
                                      {"beta1_power", 3},
                                      {"beta2_power", 4},
                                      {"lr", 5},
                                      {"beta1", 6},
                                      {"beta2", 7},
                                      {"eps", 8},
                                      {"grad", 9}}},
                                    {"outputs", {}}};
const NameToIndex kSparseAdamNameToIdx = {{"inputs",
                                           {{"weight", 0},
                                            {"m", 1},
                                            {"v", 2},
                                            {"beta1_power", 3},
                                            {"beta2_power", 4},
                                            {"lr", 5},
                                            {"beta1", 6},
                                            {"beta2", 7},
                                            {"eps", 8},
                                            {"grad", 9},
                                            {"indices", 10}}},
                                          {"outputs", {}}};
const NameToIndex kSparseFtrlNameToIdx = {
  {"inputs", {{"weight", 0}, {"accum", 1}, {"linear", 2}, {"grad", 3}, {"indices", 4}}}, {"outputs", {}}};
const NameToIndex kAdamWeightDecayNameToIdx = {{"inputs",
                                                {{"weight", 0},
                                                 {"m", 1},
                                                 {"v", 2},
                                                 {"lr", 3},
                                                 {"beta1", 4},
                                                 {"beta2", 5},
                                                 {"eps", 6},
                                                 {"weight_decay", 7},
                                                 {"grad", 8}}},
                                               {"outputs", {}}};
const std::map<std::string, NameToIndex> kNameToIdxMap = {{kApplyMomentumOpName, kMomentumNameToIdx},
                                                          {kFusedSparseAdamName, kSparseAdamNameToIdx},
                                                          {kSparseApplyFtrlOpName, kSparseFtrlNameToIdx},
                                                          {kApplyAdamOpName, kAdamNameToIdx},
                                                          {"AdamWeightDecay", kAdamWeightDecayNameToIdx}};

constexpr uint32_t kLeaderServerRank = 0;
constexpr size_t kWorkerMgrThreadPoolSize = 32;
constexpr size_t kWorkerMgrMaxTaskNum = 64;
constexpr size_t kCipherMgrThreadPoolSize = 32;
constexpr size_t kCipherMgrMaxTaskNum = 64;
constexpr size_t kTrainEngineThreadPoolSize = 32;
constexpr size_t kTrainEngineMaxTaskNum = 32;
constexpr size_t kElasticScalingTimeWindow = 300;
constexpr int kHttpSuccess = 200;
constexpr auto PB_SER = "PB";
constexpr auto FBS_SER = "FBS";
constexpr auto kAggregationKernelType = "Aggregation";
constexpr auto kOptimizerKernelType = "Optimizer";
constexpr auto kCtxFuncGraph = "FuncGraph";
constexpr auto kCtxIterNum = "iteration";
constexpr auto kCtxDeviceMetas = "device_metas";
constexpr auto kCtxTotalTimeoutDuration = "total_timeout_duration";
constexpr auto kCtxUpdateModelClientList = "update_model_client_list";
constexpr auto kCtxUpdateModelThld = "update_model_threshold";
constexpr auto kCtxUpdateModelClientNum = "update_model_client_num";
constexpr auto kCtxClientsKeys = "clients_keys";
constexpr auto kCtxClientNoises = "clients_noises";
constexpr auto kCtxClientsEncryptedShares = "clients_encrypted_shares";
constexpr auto kCtxClientsReconstructShares = "clients_restruct_shares";
constexpr auto kCtxShareSecretsClientList = "share_secrets_client_list";
constexpr auto kCtxReconstructClientList = "reconstruct_client_list";
constexpr auto kCtxExChangeKeysClientList = "exchange_keys_client_list";
constexpr auto kCtxFedAvgTotalDataSize = "fed_avg_total_data_size";

#define CURRENT_TIME_MILLI \
  std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())

#define RETURN_VOID_IF_NULL(expr)             \
  if (expr == nullptr) {                      \
    MS_LOG(ERROR) << #expr << " is nullptr."; \
    return;                                   \
  }

#define RETURN_IF_NULL(expr, ret)             \
  if (expr == nullptr) {                      \
    MS_LOG(ERROR) << #expr << " is nullptr."; \
    return ret;                               \
  }

inline size_t GetTypeIdByte(const TypeId &type) {
  switch (type) {
    case kNumberTypeFloat16:
      return 2;
    case kNumberTypeUInt32:
    case kNumberTypeFloat32:
      return 4;
    case kNumberTypeUInt64:
      return 8;
    default:
      MS_LOG(EXCEPTION) << "TypeId " << type << " not supported.";
      return 0;
  }
}

// Definitions for Federated Learning.

// Definitions for Parameter Server.

}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_COMMON_COMMON_H_
