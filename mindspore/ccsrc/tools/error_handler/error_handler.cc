/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "tools/error_handler/error_handler.h"
#include <string>
#include <utility>
#include <vector>
#include "error_handler/error_config.h"
#include "include/runtime/hardware_abstract/kernel_base/kernel_tensor.h"
#include "include/utils/callback.h"
#include "runtime/core/actors/base/actor_common.h"
#include "runtime/core/actors/base/actor_set.h"
#include "utils/ms_exception.h"

namespace mindspore {
namespace tools {
namespace {
constexpr char kStrUceTimeBegin[] = "time us=";
constexpr size_t kStrUceTimeBeginLen = sizeof(kStrUceTimeBegin) - 1;

ERROR_HANDLER_REG(kCPUDevice, ErrorHandler);
ERROR_HANDLER_REG(kGPUDevice, ErrorHandler);
#ifndef WITH_BACKEND
ERROR_HANDLER_REG(kAscendDevice, ErrorHandler);
#endif

SNAPSHOT_MANAGER_REG(kCPUDevice, SnapshotMgr);
SNAPSHOT_MANAGER_REG(kGPUDevice, SnapshotMgr);

ErrorHandlerPtr GetErrorHandler() {
  const auto &device_name = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  return ErrorHandler::GetInstance(device_name);
}
}  // namespace

using mindspore::kernel::KernelTensor;
using mindspore::runtime::ActorSet;
using mindspore::runtime::GraphScheduler;
using mindspore::runtime::OpContext;

ErrorHandlerPtr ErrorHandler::GetInstance(const std::string &device) {
  auto iter = GetInstanceMap().find(device);
  if (iter == GetInstanceMap().end()) {
    MS_LOG(EXCEPTION) << "Can not find ErrorHandler for device " << device;
  }
  auto snapshot_mgr = iter->second;
  MS_EXCEPTION_IF_NULL(snapshot_mgr);
  return snapshot_mgr;
}

std::map<std::string, ErrorHandlerPtr> &ErrorHandler::GetInstanceMap() {
  static std::map<std::string, ErrorHandlerPtr> instance_map = {};
  return instance_map;
}

bool ErrorHandler::Register(const std::string &device, const ErrorHandlerPtr &instance) {
  auto ret = GetInstanceMap().insert(std::pair<std::string, ErrorHandlerPtr>(device, instance));
  if (ret.second) {
    MS_LOG(INFO) << "ErrorHandler for device " << device << " is registered successfully.";
  } else {
    MS_LOG(WARNING) << "ErrorHandler for device " << device << " has already been registered.";
  }
  return true;
}

void ErrorHandler::Destroy() { GetInstanceMap().clear(); }

void ErrorHandler::TftCheckBeforeGraphRun() {
  if (tools::TftConfig::GetInstance()->IsEnableUCE() || tools::TftConfig::GetInstance()->IsEnableHCCE() ||
      tools::TftConfig::GetInstance()->IsEnableARF()) {
    if (GetHcceFlag()) {
      MS_LOG(INFO) << "Restart from step after a hcce error occurs.";
    } else if (GetSuspectRemoteFlag()) {
      MS_LOG(INFO) << "Restart from step after a SuspectRemote error occurs.";
    } else if (GetUceFlag()) {
      MS_LOG(INFO) << "Restart from step after a uce error occurs.";
    } else if (GetForceStopFlag()) {
      MS_LOG(EXCEPTION) << "ForceStopError occurs when execute.";
    }
  }
}

void ErrorHandler::TftProcessGraphRunError(ActorSet *const actor_set, OpContext<KernelTensor> *const context,
                                           GraphScheduler *const graph_scheduler) {
  if (!(tools::TftConfig::GetInstance()->IsEnableUCE() || tools::TftConfig::GetInstance()->IsEnableHCCE() ||
        tools::TftConfig::GetInstance()->IsEnableARF())) {
    return;
  }

  if (HasThrownError()) {
    if (GetForceStopFlag()) {
      MS_LOG(WARNING) << "There is a ForceStop error, reset the actor state.";
    }
    if (GetHcceFlag()) {
      MS_LOG(WARNING) << "There is a HCCE error, reset the actor state.";
    } else if (GetSuspectRemoteFlag()) {
      MS_LOG(WARNING) << "There is a SuspectRemote error, reset the actor state.";
    } else if (GetUceFlag()) {
      MS_LOG(WARNING) << "There is a UCE error, reset the actor state.";
    }
    // reset actor state
    graph_scheduler->ResetActorState(actor_set, context);
    MsException::Instance().ResetException();
    MS_LOG(WARNING) << "Clear state end.";
  }

  if (GetUceFlag()) {
    MS_LOG(EXCEPTION) << GetErrorMsg();
  } else if (GetForceStopFlag()) {
    actor_set->is_execution_failed_ = false;
    MS_LOG(EXCEPTION) << GetForceStopErrorMsg();
  }
}

void ErrorHandler::ProcessError(const FuncInfo &fn_info, int error_code,
                                const FuncGetRecentErrMsg &fn_get_recent_err_msg, ErrorType error_type,
                                bool throw_exception) {
  const std::string &api_func = fn_info.api_msg;
  if (api_func == "aclrtProcessReport" || api_func == "acltdtReceiveTensor" || api_func == "aclDestroyDataBuffer") {
    MS_LOG(DEBUG) << "Call ascend api <" << api_func << "> in <" << fn_info.caller_func << "> at "
                  << fn_info.caller_file << ":" << fn_info.caller_line << " failed, error code [" << error_code << "].";
  } else {
    MS_LOG(ERROR) << "Call ascend api <" << api_func << "> in <" << fn_info.caller_func << "> at "
                  << fn_info.caller_file << ":" << fn_info.caller_line << " failed, error code [" << error_code << "].";
  }

  switch (error_type) {
    case ErrorType::kHbmMultBitEccError: {
      if (fn_get_recent_err_msg != nullptr && !HasThrownError()) {
        SetUceOccurTime(ExtractUceTime(fn_get_recent_err_msg()));
      }
    }
    case ErrorType::kDeviceMemError:
    case ErrorType::kCommOpRetryFailError:
    case ErrorType::kSuspectRemoteError: {
      if (!HasThrownError()) {
        error_type_ = error_type;
        if (throw_exception) {
          MS_LOG(EXCEPTION) << GetErrorMsg() << ". Error code is " << error_code;
        } else {
          MS_LOG(ERROR) << GetErrorMsg() << ". Error code is " << error_code;
        }
      }
      break;
    }
    case ErrorType::kForceStopError: {
      SetForceStopFlag(true);
      MS_LOG(ERROR) << "ForceStopError error occurs when execute";
      break;
    }
    default: {
      break;
    }
  }
}

// extract UCE occurs time from string "HBM MULTI BIT ECC, Uncorrectable ECC, device_id=3,
// event_id=0x80e01801, time us=67672363666.[FUNC:ProcHBMRas][FILE:stars_engine.cc]"
uint64_t ErrorHandler::ExtractUceTime(const char *error_msg) {
  MS_VLOG(VL_UCE_HBM_MUTLI_BIT_ECC) << "Error message is " << error_msg;
  if (error_msg == nullptr) {
    return 0;
  }
  std::string message = error_msg;
  auto idx_begin = message.find(kStrUceTimeBegin);
  if (idx_begin == std::string::npos) {
    return 0;
  }
  size_t num_digits = 0;
  for (auto idx = idx_begin + kStrUceTimeBeginLen; idx < message.size(); ++idx) {
    if (!isdigit(message[idx])) {
      break;
    }
    num_digits += 1;
  }
  if (num_digits == 0) {
    return 0;
  }
  auto decimal_str = message.substr(idx_begin + kStrUceTimeBeginLen, num_digits);
  try {
    auto time_us = std::stoull(decimal_str);
    MS_VLOG(VL_UCE_HBM_MUTLI_BIT_ECC) << "Extracted time is " << time_us << " us.";
    return time_us;
  } catch (std::logic_error const &ex) {
    MS_LOG(ERROR) << "Convert decimal string " << decimal_str << " to uint64_t value failed.";
    return 0;
  }
}

void ErrorHandler::SaveConstants(const std::vector<KernelGraphPtr> &graphs) {
  if (!TftConfig::GetInstance()->IsEnableUCE()) {
    MS_LOG(INFO) << "Not enable UCE, skip saving constants.";
    return;
  }
  MS_LOG(INFO) << "Save constants of graphs for UCE recovery";
  for (auto &graph : graphs) {
    MS_EXCEPTION_IF_NULL(graph);
    for (const auto &value_node : graph->graph_value_nodes()) {
      auto node_value = value_node->value();
      MS_EXCEPTION_IF_NULL(node_value);
      if (node_value->isa<tensor::Tensor>()) {
        auto tensor = node_value->cast<tensor::TensorPtr>();
        const_values_[value_node] = std::make_shared<tensor::Tensor>(*tensor);
      } else {
        const_values_[value_node] = value_node->value();
      }
    }
  }
}

const ValuePtr &ErrorHandler::GetConstant(const AnfNodePtr &node) {
  auto iter = const_values_.find(node);
  if (iter == const_values_.end()) {
    MS_LOG(EXCEPTION) << "Can not find tensor for node " << node->fullname_with_scope();
  }
  return iter->second;
}

void ErrorHandler::Clear() { const_values_.clear(); }

SnapshotMgrPtr SnapshotMgr::GetInstance(const std::string &device) {
  auto iter = GetInstanceMap().find(device);
  if (iter == GetInstanceMap().end()) {
    MS_LOG(EXCEPTION) << "Can not find SnapshotMgr for device " << device;
  }
  auto snapshot_mgr = iter->second;
  MS_EXCEPTION_IF_NULL(snapshot_mgr);
  return snapshot_mgr;
}

std::map<std::string, SnapshotMgrPtr> &SnapshotMgr::GetInstanceMap() {
  static std::map<std::string, SnapshotMgrPtr> instance_map = {};
  return instance_map;
}

bool SnapshotMgr::Register(const std::string &device, const SnapshotMgrPtr &instance) {
  auto ret = GetInstanceMap().insert(std::pair<std::string, SnapshotMgrPtr>(device, instance));
  if (ret.second) {
    MS_LOG(INFO) << "SnapshotMgr for device " << device << " is registered successfully.";
  } else {
    MS_LOG(WARNING) << "SnapshotMgr for device " << device << " has already been registered.";
  }
  return true;
}

void SnapshotMgr::Clear() { GetInstanceMap().clear(); }

void TftCheckBeforeGraphRun() {
  const auto &device_name = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  ErrorHandler::GetInstance(device_name)->TftCheckBeforeGraphRun();
}

void TftProcessGraphRunError(ActorSet *const actor_set, OpContext<KernelTensor> *const context,
                             GraphScheduler *const graph_scheduler) {
  const auto &device_name = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  ErrorHandler::GetInstance(device_name)->TftProcessGraphRunError(actor_set, context, graph_scheduler);
}

void TftSaveConstants(const std::vector<KernelGraphPtr> &graphs) {
  const auto &device_name = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  ErrorHandler::GetInstance(device_name)->SaveConstants(graphs);
}

bool SkipHcomInitWait() {
  auto error_handler = GetErrorHandler();
  auto reboot_type = error_handler->GetRebootType();
  auto rebuild_flag = error_handler->GetRebuildGroupFlag();
  return reboot_type == "hot_switch" && !rebuild_flag;
}

bool SkipSubmitTask() {
  auto error_handler = GetErrorHandler();
  auto reboot_type = error_handler->GetRebootType();
  auto rebuild_flag = error_handler->GetRebuildGroupFlag();
  auto flag = reboot_type == "hot_switch" && !rebuild_flag;
  if (flag) {
    MS_LOG(WARNING) << "HOT Switch node no need submit hcom init task before rebuild hcom flag";
  }
  return flag;
}

bool TftGetUceFlag() { return GetErrorHandler()->GetUceFlag(); }

bool TftIsRebootNode() { return GetErrorHandler()->IsRebootNode(); }

bool TftIsArf() { return GetErrorHandler()->IsArf(); }

void TftClearErrorType() { GetErrorHandler()->ClearErrorType(); }

const ValuePtr &TftGetConstant(const AnfNodePtr &node) { return GetErrorHandler()->GetConstant(node); }

REGISTER_COMMON_CALLBACK(TftCheckBeforeGraphRun);
REGISTER_COMMON_CALLBACK(TftProcessGraphRunError);
REGISTER_COMMON_CALLBACK(TftSaveConstants);

REGISTER_COMMON_CALLBACK(SkipHcomInitWait);
REGISTER_COMMON_CALLBACK(SkipSubmitTask);

REGISTER_COMMON_CALLBACK(TftGetUceFlag);
REGISTER_COMMON_CALLBACK(TftIsRebootNode);
REGISTER_COMMON_CALLBACK(TftIsArf);
REGISTER_COMMON_CALLBACK(TftClearErrorType);
REGISTER_COMMON_CALLBACK(TftGetConstant);
}  // namespace tools
}  // namespace mindspore
