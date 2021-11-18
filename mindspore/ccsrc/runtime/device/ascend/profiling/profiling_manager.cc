/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "runtime/device/ascend/profiling/profiling_manager.h"
#include <cstdlib>
#include <vector>
#include "securec/include/securec.h"
#include "./prof_mgr_core.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "utils/ms_utils.h"
#include "utils/convert_utils.h"
#include "runtime/base.h"
#include <nlohmann/json.hpp>

namespace {
constexpr Status PROF_SUCCESS = 0;
constexpr Status PROF_FAILED = 0xFFFFFFFF;
}  // namespace

namespace mindspore {
namespace device {
namespace ascend {
ProfilingManager &ProfilingManager::GetInstance() {
  static ProfilingManager inst{};
  return inst;
}

ProfilingManager::ProfilingManager()
    : device_id_(0), prof_cb_({0}), hccl_enabled_bef_profiling_enabled_(false), cur_state_(kProfilingInvalid) {}

uint64_t ProfilingManager::GetJobId() const { return 0; }

std::map<std::string, aclprofAicoreMetrics> aic_metrics{
  {"ArithmeticUtilization", ACL_AICORE_ARITHMETIC_UTILIZATION},
  {"PipeUtilization", ACL_AICORE_PIPE_UTILIZATION},
  {"Memory", ACL_AICORE_MEMORY_BANDWIDTH},
  {"MemoryLO", ACL_AICORE_L0B_AND_WIDTH},
  {"ResourceConflictRatio", ACL_AICORE_RESOURCE_CONFLICT_RATIO},
};

aclprofAicoreMetrics ProfilingManager::GetAicMetrics() const {
  auto profiler_manager = profiler::ProfilerManager::GetInstance();
  if (profiler_manager == nullptr) {
    MS_LOG(ERROR) << "Profiler manager instance is nullptr.";
    return ACL_AICORE_NONE;
  }

  string prof_options = profiler_manager->GetProfilingOptions();
  nlohmann::json options_json;
  try {
    options_json = nlohmann::json::parse(prof_options);
  } catch (const std::exception &err) {
    MS_LOG(ERROR) << "Failed to parse profiling options.";
    return ACL_AICORE_NONE;
  }
  auto result = std::find_if(aic_metrics.begin(), aic_metrics.end(), [&options_json](const auto &metric) {
    return metric.first == options_json["aic_metrics"];
  });

  if (result == aic_metrics.end()) {
    return ACL_AICORE_NONE;
  }

  return result->second;
}

uint64_t ProfilingManager::GetOptionsMask() const {
  uint64_t mask = ACL_PROF_ACL_API | ACL_PROF_AICORE_METRICS;

  auto profiler_manager = profiler::ProfilerManager::GetInstance();
  if (profiler_manager == nullptr) {
    MS_LOG(ERROR) << "Profiler manager instance is nullptr.";
    return mask;
  }
  string prof_options = profiler_manager->GetProfilingOptions();
  nlohmann::json options_json;
  try {
    options_json = nlohmann::json::parse(prof_options);
  } catch (const std::exception &err) {
    MS_LOG(ERROR) << "Failed to parse profiling options.";
    return ACL_AICORE_NONE;
  }
  if (options_json["task_trace"] == "on") {
    mask |= ACL_PROF_TASK_TIME;
  }

  if (options_json["aicpu"] == "on") {
    mask |= ACL_PROF_AICPU;
  }

  return mask;
}

Status ProfilingManager::PluginInit() const {
  if (prof_cb_.msprofReporterCallback == nullptr) {
    MS_LOG(ERROR) << "MsprofReporterCallback callback is nullptr.";
    return PROF_FAILED;
  }
  int32_t ret = prof_cb_.msprofReporterCallback(static_cast<uint32_t>(MsprofReporterModuleId::MSPROF_MODULE_FRAMEWORK),
                                                static_cast<uint32_t>(MsprofReporterCallbackType::MSPROF_REPORTER_INIT),
                                                nullptr, 0);
  if (ret != UintToInt(PROF_SUCCESS)) {
    MS_LOG(ERROR) << "MsprofReporter init failed, ret: " << ret;
    return PROF_FAILED;
  }
  return PROF_SUCCESS;
}

void ProfilingManager::PluginUnInit() const {
  if (prof_cb_.msprofReporterCallback == nullptr) {
    MS_LOG(ERROR) << "MsprofReporterCallback callback is nullptr.";
    return;
  }
  int32_t cb_ret = prof_cb_.msprofReporterCallback(
    static_cast<uint32_t>(MsprofReporterModuleId::MSPROF_MODULE_FRAMEWORK),
    static_cast<uint32_t>(MsprofReporterCallbackType::MSPROF_REPORTER_UNINIT), nullptr, 0);
  if (cb_ret != 0) {
    MS_LOG(WARNING) << "profiling plugin uninit failed, ret:%d" << cb_ret;
  }
}

std::string ProfilingManager::GetProfilingPath() const {
  auto profiler_manager = profiler::ProfilerManager::GetInstance();
  if (profiler_manager == nullptr) {
    MS_LOG(ERROR) << "Profiler manager instance is nullptr.";
    return "";
  }
  string prof_options_str = profiler_manager->GetProfilingOptions();
  nlohmann::json options_all;
  try {
    options_all = nlohmann::json::parse(prof_options_str);
  } catch (const std::exception &err) {
    MS_LOG(ERROR) << "Failed to parse profiling options when get profiling path.";
    return "";
  }

  return options_all["output"].get<std::string>();
}

bool ProfilingManager::StartupProfiling(uint32_t device_id) {
  auto is_profiling = IsProfiling();
  if (!is_profiling) {
    MS_LOG(INFO) << "No need to start profiling.";
    return true;
  }

  if (cur_state_ != kProfilingInvalid) {
    MS_LOG(INFO) << "Profiling has been started already, no need to start again.";
    return true;
  }

  device_id_ = device_id;

  if (!ProfStartUp()) {
    MS_LOG(ERROR) << "ProfMgrStartUp failed.";
    return false;
  }
  return true;
}

bool ProfilingManager::ProfStartUp() {
  MS_LOG(INFO) << "Start to profiling. ";

  bool ret = ProfRegisterCtrlCallback();
  if (ret == false) {
    return ret;
  }

  std::string profiling_path = GetProfilingPath();
  aclError aclRet = aclprofInit(profiling_path.c_str(), profiling_path.length());
  if (aclRet != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to call aclprofInit function.";
    return false;
  }

  uint32_t device_list[1] = {device_id_};
  uint32_t device_num = 1;
  acl_config_ = aclprofCreateConfig(device_list, device_num, GetAicMetrics(), nullptr, GetOptionsMask());
  if (acl_config_ == nullptr) {
    MS_LOG(ERROR) << "Failed to call aclprofCreateConfig function.";
    return false;
  }
  aclRet = aclprofStart(acl_config_);
  if (aclRet != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to call aclprofStart function.";
    return false;
  }

  MS_LOG(INFO) << "Start up profiling success.";
  return true;
}

bool ProfilingManager::ProfRegisterCtrlCallback() const {
  rtError_t rt_ret = rtProfRegisterCtrlCallback(GE, CtrlCallbackHandle);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "Call rtProfRegisterCtrlCallback failed.";
    return false;
  }

  return true;
}

rtError_t CtrlCallbackHandle(uint32_t rt_type, void *data, uint32_t /* len */) {
  if (rt_type == RT_PROF_CTRL_REPORTER) {
    ProfilingManager::GetInstance().SetMsprofReporterCallback(reinterpret_cast<MsprofReporterCallback>(data));
    MS_LOG(INFO) << "Set MsprofReporterCallback success.";
  } else if (rt_type == RT_PROF_CTRL_SWITCH) {
    Status ret = ProfCtrlSwitchHandle(data);
    if (ret != PROF_SUCCESS) {
      MS_LOG(ERROR) << "Start runtime profiler failed.";
    }
  }

  return RT_ERROR_NONE;
}

bool ProfilingManager::StopProfiling() const {
  if (!IsProfiling()) {
    MS_LOG(INFO) << "No need to stop profiling.";
    return true;
  }

  MS_LOG(INFO) << "Begin to stop profiling.";

  if (acl_config_ == nullptr) {
    MS_LOG(ERROR)
      << "Failed to stop profiling because of null acl config.Please make sure call Profiler.Start function "
         "before call Profiler.Stop function.";
    return false;
  }

  aclError aclRet = aclprofStop(acl_config_);
  if (aclRet != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to call aclprofStop function.";
    return false;
  }

  aclRet = aclprofDestroyConfig(acl_config_);
  if (aclRet != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to call aclprofDestroyConfig function.";
    return false;
  }

  aclRet = aclprofFinalize();
  if (aclRet != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to call aclprofDestroyConfig function.";
    return false;
  }

  return true;
}

Status ProfilingManager::CallMsprofReport(const NotNull<ReporterData *> reporter_data) const {
  if (prof_cb_.msprofReporterCallback == nullptr) {
    MS_LOG(ERROR) << "MsprofReporterCallback callback is nullptr.";
    return PROF_FAILED;
  }
  int32_t ret =
    prof_cb_.msprofReporterCallback(static_cast<int32_t>(MsprofReporterModuleId::MSPROF_MODULE_FRAMEWORK),
                                    static_cast<int32_t>(MsprofReporterCallbackType::MSPROF_REPORTER_REPORT),
                                    static_cast<void *>(reporter_data.get()), sizeof(ReporterData));

  if (ret != UintToInt(PROF_SUCCESS)) {
    MS_LOG(ERROR) << "Call MsprofReporterCallback failed. ret: " << ret;
    return PROF_FAILED;
  }
  return PROF_SUCCESS;
}

Status ProfilingManager::ProfHandleInit() {
  MS_LOG(INFO) << "Begin to init profiling. Current profiling state is " << cur_state_;
  cur_state_ = kProfilingInit;
  auto cb_ret = ProfilingManager::GetInstance().PluginInit();
  if (cb_ret != PROF_SUCCESS) {
    MS_LOG(ERROR) << "Failed to init profiling.";
    return PROF_FAILED;
  }

  return PROF_SUCCESS;
}

Status ProfilingManager::ProfHandleStart() {
  MS_LOG(INFO) << "Begin to start profiling. Current profiling state is " << cur_state_;
  cur_state_ = kProfilingStart;
  return PROF_SUCCESS;
}

Status ProfilingManager::ProfHandleStop() {
  MS_LOG(INFO) << "Begin to stop profiling. Current profiling state is " << cur_state_;
  cur_state_ = kProfilingStop;
  return PROF_SUCCESS;
}

Status ProfilingManager::ProfHandleFinalize() {
  MS_LOG(INFO) << "Begin to finalize profiling. Current profiling state is " << cur_state_;
  cur_state_ = kProfilingFinalize;
  ProfilingManager::GetInstance().PluginUnInit();

  return PROF_SUCCESS;
}

Status ProfilingManager::ProfCommandHandle(ProfCommandHandleType type) {
  // Only need process "Init"/“Start”/“Stop”/“Finalize”
  if (type == kProfCommandhandleInit) {
    return ProfHandleInit();
  } else if (type == kProfCommandhandleStart) {
    return ProfHandleStart();
  } else if (type == kProfCommandhandleStop) {
    return ProfHandleStop();
  } else if (type == kProfCommandhandleFinalize) {
    return ProfHandleFinalize();
  }

  MS_LOG(ERROR) << "Receive invalid profiling type " << type << ". Current profiling state is << " << cur_state_;
  return PROF_FAILED;
}

Status ProfCtrlSwitchHandle(void *data) {
  if (data == nullptr) {
    MS_LOG(ERROR) << "Ctrl switch handl data is nullptr.";
    return PROF_FAILED;
  }

  rtProfCommandHandle_t *prof_config_param = reinterpret_cast<rtProfCommandHandle_t *>(data);
  auto type = static_cast<ProfCommandHandleType>(prof_config_param->type);
  return ProfCommandHandle(type);
}

Status ProfCommandHandle(ProfCommandHandleType type) { return ProfilingManager::GetInstance().ProfCommandHandle(type); }
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
