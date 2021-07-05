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

#include "backend/kernel_compiler/tbe/ascend_kernel_compile.h"
#include <sys/syscall.h>
#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "backend/kernel_compiler/tbe/tbe_json_creator.h"
#include "backend/kernel_compiler/tbe/tbe_utils.h"
#include "backend/kernel_compiler/tbe/tbe_convert_utils.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "debug/anf_ir_dump.h"
#include "frontend/operator/ops.h"
#include "utils/ms_context.h"
#include "utils/ms_utils.h"
#include "utils/trace_base.h"
#include "utils/utils.h"
#include "utils/json_operation_utils.h"
#if defined(_WIN32) || defined(_WIN64) || defined(__WINDOWS__) || defined(__WIN32__)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace mindspore {
namespace kernel {
namespace ascend {
using mindspore::kernel::tbe::TbeAdapter;
using mindspore::kernel::tbe::TbeUtils;
constexpr auto kCompile = "Compile";
constexpr auto kPreCompile = "PreCompile";
constexpr auto kLevel = "level";
constexpr auto kMessage = "message";
constexpr auto kGLOG_v = "GLOG_v";
constexpr auto kIndex = "index";
constexpr auto kMS_BUILD_PROCESS_NUM = "MS_BUILD_PROCESS_NUM";
constexpr auto kTBE_IMPL_PATH = "TBE_IMPL_PATH";
constexpr auto kTUNE_OPS_NAME = "TUNE_OPS_NAME";
constexpr auto kProcessInfo = "process_info";
constexpr auto kInitialize = "Initialize";
constexpr auto kJobType = "job_type";
constexpr auto kJobId = "job_id";
constexpr auto kSourceId = "source_id";
constexpr auto kFinalize = "Finalize";
constexpr auto kProcessNum = "process_num";
constexpr auto kLogLevel = "log_level";
constexpr auto kEnableEvent = "enable_event";
constexpr auto kOpCompilerCacheMode = "op_compiler_cache_mode";
constexpr auto kParaDebugPath = "para_debug_path";
constexpr auto kTbeImplPath = "tbe_impl_path";
constexpr auto kOpCompilerCacheDir = "op_compiler_cache_dir";
constexpr auto kSocInfo = "SocInfo";
constexpr auto kTuneMode = "tune_mode";
constexpr auto kTuneType = "tune_type";
constexpr auto kOfflineTune = "offlineTune";
constexpr auto kTuneOpList = "tune_op_list";
constexpr auto kTuneDumpPath = "tune_dump_path";
constexpr auto kTuneBankPath = "tune_bank_path";
constexpr auto kTuneInfo = "TuneInfo";
constexpr auto kJobContent = "job_content";
constexpr auto kStatus = "status";
constexpr auto kFailed = "FAILED";
constexpr auto kCheckSupport = "CheckSupport";
constexpr auto kSelectFormat = "SelectFormat";
constexpr auto kReturnValue = "return_value";
constexpr auto kSuccess = "SUCCESS";
constexpr auto kQuery = "Query";
constexpr auto kResult = "result";
constexpr auto kRunning = "RUNNING";
constexpr auto kOpList = "op_list";
constexpr auto kTune = "Tune";
constexpr auto kTrue = "True";
constexpr auto kFullySupported = "FULLY_SUPPORTED";
constexpr auto kDefPath = "/usr/local/HiAI/runtime/ops/op_impl/built-in/ai_core/tbe/";
constexpr auto kBkPath = "/usr/local/Ascend/opp/op_impl/built-in/ai_core/tbe/";
constexpr int sleep_time = 2;
constexpr int sleep_time_win = 2000;
constexpr int tune_sleep_time = 10;
constexpr int tune_sleep_time_win = 10000;

namespace {
inline bool Order(const nlohmann::json &json1, const nlohmann::json &json2) {
  return json1[kIndex].dump() > json2[kIndex].dump();
}

void PrintInfo(const nlohmann::json &info) {
  auto level = info[kLevel].dump();
  auto message = info[kMessage].get<std::string>();
  if (level == "0") {
    MS_LOG(DEBUG) << message;
  } else if (level == "1") {
    MS_LOG(INFO) << message;
  } else if (level == "2") {
    MS_LOG(WARNING) << message;
  } else if (level == "3") {
    MS_LOG(ERROR) << message;
  }
}

uint32_t GetProcessNum() {
  uint32_t process_num = 24;
  auto env_process_num = common::GetEnv(kMS_BUILD_PROCESS_NUM);
  if (!env_process_num.empty()) {
    try {
      process_num = UlongToUint(std::stoul(env_process_num));
    } catch (std::invalid_argument &e) {
      MS_LOG(EXCEPTION) << "Invalid MS_BUILD_PROCESS_NUM env:" << env_process_num
                        << ". Please set MS_BUILD_PROCESS_NUM to 0-24";
    }
  }
  return process_num;
}

int StrToInt(const char *env) {
  if (env == nullptr) {
    return WARNING;
  }
  if (strcmp(env, "0") == 0) return DEBUG;
  if (strcmp(env, "1") == 0) return INFO;
  if (strcmp(env, "2") == 0) return WARNING;
  if (strcmp(env, "3") == 0) return ERROR;
  return WARNING;
}

int GetLogLevel() {
  static const char *env = std::getenv(kGLOG_v);
  static int ms_level = StrToInt(env);
  return ms_level;
}

std::string GetTbePath() {
  auto save_path = common::GetEnv(kTBE_IMPL_PATH);
  char real_path[PATH_MAX] = {0};
  if (!save_path.empty()) {
    if (realpath(save_path.c_str(), real_path)) {
      save_path = real_path;
    } else {
      MS_LOG(EXCEPTION) << "Invalid env TBE_IMPL_PATH, path : " << save_path;
    }
  } else {
    if (realpath(kDefPath, real_path)) {
      save_path = real_path;
    } else if (realpath(kBkPath, real_path)) {
      save_path = real_path;
    } else {
      MS_LOG(EXCEPTION) << "Can not get access to [" << kDefPath << "] or [" << kBkPath << "]";
    }
  }
  return save_path;
}

std::vector<std::string> GetTuneOpsList(const std::string &d) {
  std::vector<string> res;
  auto ops = common::GetEnv(kTUNE_OPS_NAME);
  if (ops.empty()) {
    return {};
  }
  size_t p1 = 0;
  size_t p2 = ops.find(d);
  while (p2 != std::string::npos) {
    res.emplace_back(ops.substr(p1, p2 - p1));
    p1 = p2 + 1;
    p2 = ops.find(d, p1);
  }
  if (p1 != ops.length()) {
    res.emplace_back(ops.substr(p1));
  }
  return res;
}
}  // namespace

bool AscendKernelCompileManager::tbe_init_flag_ = false;
bool AscendKernelCompileManager::is_tune_flag_ = false;

void AscendKernelCompileManager::PrintProcessLog(const nlohmann::json &json) {
  auto logs = json[kProcessInfo].get<std::vector<nlohmann::json>>();
  std::vector<nlohmann::json> all_logs;
  std::copy(logs.begin(), logs.end(), std::back_inserter(all_logs));
  std::sort(all_logs.begin(), all_logs.end(), Order);
  for (const auto &item : all_logs) {
    PrintInfo(item);
  }
}

bool AscendKernelCompileManager::JsonAssemble(const std::string &job_type, const nlohmann::json &src_json,
                                              nlohmann::json *dst_json) {
  static size_t job_id = 0;
  static int source_id = getpid();
  MS_EXCEPTION_IF_NULL(src_json);
  MS_EXCEPTION_IF_NULL(dst_json);
  (*dst_json)[kJobType] = job_type;
  (*dst_json)[kJobId] = job_id++;
  (*dst_json)[kSourceId] = source_id;
  if (job_type == kInitialize || job_type == kFinalize) {
    nlohmann::json job_info;
    static auto process_num = GetProcessNum();
    job_info[kProcessNum] = process_num;
    job_info[kLogLevel] = GetLogLevel();
    job_info[kEnableEvent] = false;
    job_info[kParaDebugPath] = "./";  // todo(xxx): xxx
    job_info[kTbeImplPath] = GetTbePath();
    job_info[kSocInfo] = src_json;
    nlohmann::json tune_infos;
    tune_infos[kTuneOpList] = GetTuneOpsList(",");
    tune_infos[kTuneDumpPath] = TbeUtils::GetTuneDumpPath();
    tune_infos[kTuneBankPath] = TbeUtils::GetBankPath();
    job_info[kTuneInfo] = tune_infos;
    (*dst_json)[kJobContent] = job_info;
  } else if (job_type == kQuery) {
    nlohmann::json content;
    content[kSourceId] = src_json[kSourceId];
    content[kJobId] = src_json[kJobId];
    (*dst_json)[kJobContent] = content;
  } else {
    (*dst_json)[kJobContent] = src_json;
  }
  return true;
}

void AscendKernelCompileManager::DoInitRes(const std::string &job_type, const nlohmann::json &json) {
  MS_LOG(INFO) << "Job: " << job_type << " post processing.";
  PrintProcessLog(json);
  if (json[kStatus] == kFailed) {
    MS_LOG(EXCEPTION) << "Job " << job_type << " running failed, job_id: " << json[kJobId]
                      << ", source_id: " << json[kSourceId] << ".";
  }
  MS_LOG(INFO) << "Job: " << job_type << " running success.";
}

void AscendKernelCompileManager::DoBuildRes(const std::string &job_type, const nlohmann::json &json) {
  MS_LOG(DEBUG) << "Job: " << job_type << " post process";
  PrintProcessLog(json);
  if (json[kStatus] == kFailed) {
    MS_LOG(ERROR) << "Job " << job_type << " running failed, job_id: " << json[kJobId]
                  << ", source_id: " << json[kSourceId] << ".";
    return;
  }
  MS_LOG(INFO) << "Job [" << job_type << "] is " << json[kStatus];
}

std::string AscendKernelCompileManager::DoFormatRes(const std::string &job_type, const nlohmann::json &json) {
  // for check supported and format select
  MS_LOG(DEBUG) << "Job: " << job_type << " post process";
  PrintProcessLog(json);
  if (json[kStatus] == kFailed) {
    MS_LOG(EXCEPTION) << "Job " << job_type << " running failed, job_id: " << json[kJobId]
                      << ", source_id: " << json[kSourceId] << ".";
  }
  auto res = json[kResult].get<std::string>();
  MS_LOG(INFO) << "Job: " << job_type << " running success, get: " << res;
  return res;
}

std::string AscendKernelCompileManager::DoQueryRes(const std::string &job_type, const nlohmann::json &json) {
  MS_LOG(DEBUG) << "Job: " << job_type << " post processing";
  std::string res = "-1";  // “-1”：query-ing; "-2": compile job failed
  if (GetJsonValue<std::string>(json, kStatus) == kSuccess) {
    nlohmann::json query_result;
    if (!ParseJson(GetJsonValue<std::string>(json, kResult), &query_result)) {
      MS_LOG(EXCEPTION) << "Parse query result error.";
    }
    auto target_job_id = query_result.at(kJobId);
    auto target_status = query_result.at(kStatus);
    // target job result
    auto target_job = query_result.at(kJobType);
    if (target_status == kSuccess) {
      MS_LOG(INFO) << "Target job: " << target_job << " running success.";
      return target_job_id.dump();
    } else if (target_status != kSuccess && target_status != kRunning) {
      // compile job failed
      auto file_name = "target_job_" + target_job.dump() + "_" + target_job_id.dump();
      TbeUtils::SaveJsonInfo(file_name, query_result.dump());
      MS_LOG(WARNING) << "Target job running failed, target_job_type:" << target_job
                      << ", target_result: " << query_result.dump();
      res = "-2";
    }
    PrintProcessLog(query_result);
  }
  return res;
}

void AscendKernelCompileManager::BuildResultProcess(const std::string &string, std::string *result) {
  // job_type
  nlohmann::json json;
  if (!ParseJson(string, &json)) {
    MS_LOG(EXCEPTION) << "Parse build result error.";
  }
  if (!json.is_object()) {
    MS_LOG(EXCEPTION) << "Json str is not an object, str: " << string;
  }
  auto job_type = GetJsonValue<std::string>(json, kJobType);
  if (job_type == kInitialize || job_type == kFinalize) {
    DoInitRes(job_type, json);
  } else if (job_type == kCompile || job_type == kPreCompile || job_type == kTune) {
    DoBuildRes(job_type, json);
    (*result) = json.at(kJobId).dump();
  } else if (job_type == kSelectFormat || job_type == kCheckSupport) {
    auto res = DoFormatRes(job_type, json);
    (*result) = res;
  } else if (job_type == kQuery) {
    auto target_job_id = DoQueryRes(job_type, json);
    (*result) = target_job_id;
  }
}

void AscendKernelCompileManager::TbeInitialize() {
  if (tbe_init_flag_) {
    MS_LOG(DEBUG) << "TbeInit already complete, no need do again";
    return;
  }
  MS_LOG(INFO) << "TbeInitialize start";
  auto build_manager = std::make_shared<ParallelBuildManager>();
  MS_EXCEPTION_IF_NULL(build_manager);
  nlohmann::json init_json;
  nlohmann::json soc_info;
  TbeUtils::GenSocInfo(&soc_info);
  if (!JsonAssemble(kInitialize, soc_info, &init_json)) {
    MS_LOG(EXCEPTION) << "Assemble json failed. job type: Initialize.";
  }
  TbeUtils::SaveJsonInfo(kInitialize, init_json.dump());
  auto init_ret = build_manager->StartCompile(init_json);
  BuildResultProcess(init_ret);
  auto offline_tune = (init_json[kJobContent][kSocInfo][kOfflineTune]).get<bool>();
  auto auto_tiling_mode = (init_json[kJobContent][kSocInfo]["autoTilingMode"]).get<std::string>();
  tbe_init_flag_ = true;
  is_tune_flag_ = offline_tune || (auto_tiling_mode != "NO_TUNE");
  MS_LOG(INFO) << "TbeInitialize end";
}

std::string AscendKernelCompileManager::TbeSelectFormat(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto op_name = AnfAlgo::GetCNodeName(node);
  MS_LOG(INFO) << "Op select format start for op [" << op_name << ", " << node->fullname_with_scope() << "]";
  auto build_manager = std::make_shared<ParallelBuildManager>();
  MS_EXCEPTION_IF_NULL(build_manager);
  auto json_creator = std::make_shared<SelectTbeJsonCreator>();
  MS_EXCEPTION_IF_NULL(json_creator);
  if (!tbe_init_flag_) {
    TbeInitialize();
  }
  nlohmann::json kernel_info;
  nlohmann::json select_json;
  if (!json_creator->GenJson(node, &kernel_info)) {
    MS_LOG(EXCEPTION) << "Gen select json failed";
  }
  if (!JsonAssemble(kSelectFormat, kernel_info, &select_json)) {
    MS_LOG(EXCEPTION) << "Assemble json failed. job type: SelectFormat";
  }
  auto select_ret = build_manager->StartCompile(select_json);
  std::string select_info;
  BuildResultProcess(select_ret, &select_info);
  return select_info;
}

bool AscendKernelCompileManager::TbeCheckSupported(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto op_name = AnfAlgo::GetCNodeName(node);
  MS_LOG(INFO) << "Format and type check supported start for op [" << op_name << ", " << node->fullname_with_scope()
               << "]";

  auto build_manager = std::make_shared<ParallelBuildManager>();
  MS_EXCEPTION_IF_NULL(build_manager);
  auto json_creator = std::make_shared<CheckTbeJsonCreator>();
  MS_EXCEPTION_IF_NULL(json_creator);
  if (!tbe_init_flag_) {
    TbeInitialize();
  }
  nlohmann::json kernel_info;
  nlohmann::json check_json;
  if (!json_creator->GenJson(node, &kernel_info)) {
    MS_LOG(EXCEPTION) << "Gen check supported json failed.";
  }
  if (!JsonAssemble(kCheckSupport, kernel_info, &check_json)) {
    MS_LOG(EXCEPTION) << "Assemble json failed. job type: CheckSupport";
  }
  auto check_ret = build_manager->StartCompile(check_json);
  std::string check_info;
  BuildResultProcess(check_ret, &check_info);
  return check_info == kFullySupported;
}

void AscendKernelCompileManager::QueryFinishJob(const std::shared_ptr<ParallelBuildManager> &build_manager) {
  MS_EXCEPTION_IF_NULL(build_manager);
  while (!job_list_.empty()) {
    std::vector<int> success_id;
    auto iter = job_list_.begin();
    while (iter != job_list_.end()) {
      nlohmann::json query_json;
      auto kernel_json = iter->second;
      JsonAssemble(kQuery, kernel_json, &query_json);
      auto build_res = build_manager->StartCompile(query_json);
      nlohmann::json res;
      if (!ParseJson(build_res, &res)) {
        MS_LOG(EXCEPTION) << "Parse build result error.";
      }
      std::string id;
      if (res.at(kStatus) == kSuccess) {
        BuildResultProcess(build_res, &id);
        nlohmann::json query_res;
        if (!ParseJson(GetJsonValue<std::string>(res, kResult), &query_res)) {
          MS_LOG(EXCEPTION) << "Parse query result error.";
        }
        if (id != "-1" && id != "-2") {
          MS_LOG(INFO) << "Job " << GetJsonValue<std::string>(query_res, kJobType) << " running success.";
          auto task_id = std::atoi(id.c_str());
          std::string build_result = GetJsonValue<std::string>(query_res, kResult);
          build_manager->TaskFinishProcess(task_id, build_result);
          success_id.emplace_back(iter->first);
        } else if (id == "-2") {
          job_list_.clear();
          MS_LOG(EXCEPTION) << "Single op compile failed ,res: " << query_res;
        }
      } else {
        auto file_name = GetJsonValue<std::string>(res, kJobType) + "_" + res.at(kJobId).dump();
        TbeUtils::SaveJsonInfo(file_name, build_res);
        MS_LOG(EXCEPTION) << "Query job failed";
      }
      iter++;
    }
    for (auto k : success_id) {
      job_list_.erase(k);
    }
    success_id.clear();
    if (!job_list_.empty()) {
#if defined(_WIN32) || defined(_WIN64) || defined(__WINDOWS__) || defined(__WIN32__)
      int s_time = is_tune_flag_ ? tune_sleep_time_win : sleep_time_win;
      Sleep(s_time);
#else
      int s_time = is_tune_flag_ ? tune_sleep_time : sleep_time;
      sleep(s_time);
#endif
    }
  }
}

void AscendKernelCompileManager::GetAllAscendNode(const std::shared_ptr<session::KernelGraph> &kernel_graph,
                                                  std::vector<AnfNodePtr> *tbe_nodes) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto all_nodes = kernel_graph->execution_order();
  for (const auto &anf_node : all_nodes) {
    MS_EXCEPTION_IF_NULL(anf_node);
    if (!AnfAlgo::IsRealKernel(anf_node)) {
      continue;
    }
    KernelType kernel_type = AnfAlgo::GetKernelType(anf_node);
    if (kernel_type == TBE_KERNEL) {
      if (AnfAlgo::GetKernelMod(anf_node) == nullptr) {
        tbe_nodes->push_back(anf_node);
      }
    }
  }
}

void AscendKernelCompileManager::AscendPreBuild(const std::shared_ptr<session::KernelGraph> &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  std::vector<AnfNodePtr> anf_nodes;
  GetAllAscendNode(kernel_graph, &anf_nodes);
  if (anf_nodes.empty()) {
    return;
  }
  MS_LOG(INFO) << "Single op pre build start.";
  auto build_manager = std::make_shared<ParallelBuildManager>();
  MS_EXCEPTION_IF_NULL(build_manager);
  auto json_creator = std::make_shared<BuildTbeJsonCreator>();
  MS_EXCEPTION_IF_NULL(json_creator);
  if (!tbe_init_flag_) {
    TbeInitialize();
  }
  for (const auto &node : anf_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    auto op_name = AnfAlgo::GetCNodeName(node);
    nlohmann::json kernel_json;
    if (!json_creator->GenJson(node, &kernel_json)) {
      MS_LOG(EXCEPTION) << "Generate prebuild json failed, [" << op_name << ", " << node->fullname_with_scope() << "]";
    }
    auto json_name = json_creator->GetJsonName();
    std::vector<size_t> in_size_list;
    std::vector<size_t> out_size_list;
    (void)TbeKernelBuild::GetIOSize2(kernel_json, &in_size_list, &out_size_list, node);
    nlohmann::json build_json;
    if (!JsonAssemble(kPreCompile, kernel_json, &build_json)) {
      MS_LOG(EXCEPTION) << "Assemble json failed. job type: " << kPreCompile;
    }
    auto build_res = build_manager->StartCompile(build_json);
    std::string id;
    BuildResultProcess(build_res, &id);
    auto task_id = std::atoi(id.c_str());
    build_manager->SavePreBuildTaskInfo(task_id, node, json_name, in_size_list, out_size_list);
    nlohmann::json res;
    if (!ParseJson(build_res, &res)) {
      MS_LOG(EXCEPTION) << "Parse prebuild result error.";
    }
    if (res.at(kStatus) == kRunning) {
      std::pair<int, nlohmann::json> pair(task_id, build_json);
      pre_build_job_list_.insert(pair);
    } else if (res.at(kStatus) == kSuccess) {
      std::string build_result = GetJsonValue<std::string>(res, kResult);
      build_manager->PreTaskFinishProcess(task_id, build_result);
    } else {
      MS_LOG(EXCEPTION) << "Kernel prebuild failed, op: " << op_name << ", json_name: " << json_name;
    }
  }
  while (!pre_build_job_list_.empty()) {
    std::vector<int> success_id;
    auto iter = pre_build_job_list_.begin();
    while (iter != pre_build_job_list_.end()) {
      nlohmann::json query_json;
      auto kernel_json = iter->second;
      JsonAssemble(kQuery, kernel_json, &query_json);
      auto build_res = build_manager->StartCompile(query_json);
      nlohmann::json res;
      if (!ParseJson(build_res, &res)) {
        MS_LOG(EXCEPTION) << "Parse prebuild result error.";
      }
      std::string id;
      if (res.at(kStatus) == kSuccess) {
        BuildResultProcess(build_res, &id);
        nlohmann::json query_res;
        if (!ParseJson(GetJsonValue<std::string>(res, kResult), &query_res)) {
          MS_LOG(EXCEPTION) << "Parse query result error.";
        }
        if (id != "-1" && id != "-2") {
          MS_LOG(INFO) << "Job " << GetJsonValue<std::string>(query_res, kJobType) << " running success";
          auto task_id = std::atoi(id.c_str());
          auto build_result = GetJsonValue<std::string>(query_res, kResult);
          build_manager->PreTaskFinishProcess(task_id, build_result);
          success_id.emplace_back(iter->first);
        } else if (id == "-2") {
          job_list_.clear();
          MS_LOG(EXCEPTION) << "Single op compile failed ,res: " << query_res;
        }
      } else {
        auto file_name = GetJsonValue<std::string>(res, kJobType) + "_" + res.at(kJobId).dump();
        TbeUtils::SaveJsonInfo(file_name, build_res);
        MS_LOG(EXCEPTION) << "Query job failed";
      }
      iter++;
    }
    for (auto k : success_id) {
      pre_build_job_list_.erase(k);
    }
    success_id.clear();
    if (!pre_build_job_list_.empty()) {
#if defined(_WIN32) || defined(_WIN64) || defined(__WINDOWS__) || defined(__WIN32__)
      Sleep(sleep_time_win);
#else
      sleep(sleep_time);
#endif
    }
  }
}

bool AscendKernelCompileManager::AscendSingleOpCompile(const std::vector<AnfNodePtr> &anf_nodes) {
  MS_LOG(INFO) << "Single op parallel build start";
  auto build_manager = std::make_shared<ParallelBuildManager>();
  MS_EXCEPTION_IF_NULL(build_manager);
  auto json_creator = std::make_shared<BuildTbeJsonCreator>();
  MS_EXCEPTION_IF_NULL(json_creator);
  if (!tbe_init_flag_) {
    TbeInitialize();
  }
  static std::set<std::string> processed_kernel;
  for (const auto &node : anf_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (AnfAlgo::GetKernelMod(node) != nullptr && !is_tune_flag_) {
      continue;
    }
    auto op_name = AnfAlgo::GetCNodeName(node);
    nlohmann::json kernel_json;
    if (!json_creator->GenJson(node, &kernel_json)) {
      MS_LOG(EXCEPTION) << "Generate compile json failed, [" << op_name << ", " << node->fullname_with_scope() << "]";
    }
    auto json_name = json_creator->GetJsonName();
    std::vector<size_t> in_size_list;
    std::vector<size_t> out_size_list;
    (void)TbeKernelBuild::GetIOSize2(kernel_json, &in_size_list, &out_size_list, node);
    if (!is_tune_flag_ && build_manager->SearchInCache(json_name, in_size_list, out_size_list, node.get())) {
      continue;
    }
    if (processed_kernel.find(json_name) != processed_kernel.end()) {
      build_manager->SaveSameOpInfo(node, json_name, in_size_list, out_size_list);
      continue;
    }
    (void)processed_kernel.insert(json_name);

    nlohmann::json build_json;
    const std::string job_type = is_tune_flag_ ? kTune : kCompile;
    if (!JsonAssemble(job_type, kernel_json, &build_json)) {
      MS_LOG(EXCEPTION) << "Assemble json failed. job type: " << kCompile << ", op:[" << op_name << ", "
                        << node->fullname_with_scope() << "]";
    }
    TbeUtils::SaveJsonInfo(json_name, build_json.dump());
    auto build_res = build_manager->StartCompile(build_json);
    std::string id;
    BuildResultProcess(build_res, &id);
    auto task_id = std::atoi(id.c_str());
    build_manager->SaveTaskInfo(task_id, node, json_name, in_size_list, out_size_list);
    nlohmann::json res;
    if (!ParseJson(build_res, &res)) {
      MS_LOG(EXCEPTION) << "Parse build result error.";
    }
    if (res.at(kStatus) == kRunning) {
      std::pair<int, nlohmann::json> pair(task_id, build_json);
      job_list_.insert(pair);
    } else if (res.at(kStatus) == kSuccess) {
      std::string build_result = GetJsonValue<std::string>(res, kResult);
      build_manager->TaskFinishProcess(task_id, build_result);
    } else {
      MS_LOG(EXCEPTION) << "Kernel compile failed, op [" << op_name << "], "
                        << "json name: " << json_name;
    }
  }
  QueryFinishJob(build_manager);
  return build_manager->GenSameOpKernelMod();
}

void AscendKernelCompileManager::QueryFusionFinishJob(const std::shared_ptr<ParallelBuildManager> &build_manager,
                                                      KernelModMap *kernel_mode_ret) {
  MS_EXCEPTION_IF_NULL(build_manager);
  MS_EXCEPTION_IF_NULL(kernel_mode_ret);
  int build_failed_nums = 0;
  while (!job_list_.empty()) {
    std::vector<int> success_id;
    auto iter = job_list_.begin();
    while (iter != job_list_.end()) {
      nlohmann::json query_json;
      auto kernel_json = iter->second;
      JsonAssemble(kQuery, kernel_json, &query_json);
      auto build_res = build_manager->StartCompile(query_json);
      nlohmann::json res;
      if (!ParseJson(build_res, &res)) {
        MS_LOG(EXCEPTION) << "Parse query result error.";
      }
      std::string id;  // target job id
      if (res.at(kStatus) == kSuccess) {
        BuildResultProcess(build_res, &id);
        if (id != "-1" && id != "-2") {
          auto task_id = std::atoi(id.c_str());
          nlohmann::json query_res;
          if (!ParseJson(GetJsonValue<std::string>(res, kResult), &query_res)) {
            MS_LOG(EXCEPTION) << "Parse query result error.";
          }
          auto build_result = GetJsonValue<std::string>(query_res, kResult);
          auto kernel_mode_item = build_manager->TaskFinishProcess(task_id, build_result, false);
          if (kernel_mode_item.second != nullptr) {
            (void)kernel_mode_ret->emplace(kernel_mode_item);
          }
          success_id.emplace_back(iter->first);
        } else if (id == "-2") {
          MS_LOG(WARNING) << "fusion op compile failed.";
          success_id.emplace_back(iter->first);
          build_failed_nums += 1;
        }
      } else {
        auto file_name = GetJsonValue<std::string>(res, kJobType) + "_" + res.at(kJobId).dump();
        TbeUtils::SaveJsonInfo(file_name, res.dump());
        PrintProcessLog(res);
        MS_LOG(EXCEPTION) << "Query job Failed";
      }
      iter++;
    }
    for (auto k : success_id) {
      job_list_.erase(k);
    }
    success_id.clear();
    if (!job_list_.empty()) {
#if defined(_WIN32) || defined(_WIN64) || defined(__WINDOWS__) || defined(__WIN32__)
      int s_time = is_tune_flag_ ? tune_sleep_time_win : sleep_time_win;
      Sleep(s_time);
#else
      int s_time = is_tune_flag_ ? tune_sleep_time : sleep_time;
      sleep(s_time);
#endif
    }
  }
  MS_LOG(INFO) << "Compile Fusion Kernel Failed Num: " << build_failed_nums;
}

KernelModMap AscendKernelCompileManager::AscendFusionOpCompile(const std::vector<FusionScopeInfo> &fusion_scopes) {
  MS_LOG(INFO) << "fusion op build start";
  KernelModMap kernel_mode_ret;
  static std::set<std::string> processed_kernel;
  auto build_manager = std::make_shared<ParallelBuildManager>();
  MS_EXCEPTION_IF_NULL(build_manager);
  auto json_creator = std::make_shared<FusionBuildTbeJsonCreator>();
  MS_EXCEPTION_IF_NULL(json_creator);
  if (!tbe_init_flag_) {
    TbeInitialize();
  }
  for (const auto &fusion_scope_iter : fusion_scopes) {
    nlohmann::json fusion_op;
    if (!json_creator->GenJson(fusion_scope_iter, &fusion_op)) {
      MS_LOG(WARNING) << "Generate fusion json failed";
      continue;
    }
    auto json_name = json_creator->GetJsonName();
    std::vector<size_t> input_size_list;
    std::vector<size_t> output_size_list;
    if (!TbeKernelBuild::GetIOSize(fusion_op[kOpList], fusion_scope_iter.output_nodes, &input_size_list,
                                   &output_size_list)) {
      continue;
    }
    // cache
    if (!is_tune_flag_) {
      auto kernel_pack = TbeUtils::SearchCache(json_name);
      if (kernel_pack != nullptr) {
        auto kernel_mod = build_manager->GenKernelMod(input_size_list, output_size_list, kernel_pack);
        if (kernel_mod != nullptr) {
          kernel_mode_ret[fusion_scope_iter.scope_id] = kernel_mod;
          continue;
        }
      }
    }

    // same op no need build
    if (processed_kernel.find(json_name) != processed_kernel.end()) {
      build_manager->SaveSameFusionOpInfo(fusion_scope_iter.scope_id, json_name, tbe::kProcessorAiCore, input_size_list,
                                          output_size_list);
      continue;
    }
    (void)processed_kernel.insert(json_name);

    nlohmann::json build_json;
    const std::string job_type = is_tune_flag_ ? kTune : kCompile;
    if (!JsonAssemble(job_type, fusion_op, &build_json)) {
      MS_LOG(EXCEPTION) << "Assemble json failed. job type: [" << kCompile << "]";
    }
    TbeUtils::SaveJsonInfo(json_name, build_json.dump());
    auto build_res = build_manager->StartCompile(build_json);
    std::string id;
    BuildResultProcess(build_res, &id);
    auto task_id = std::atoi(id.c_str());
    build_manager->SaveTaskInfo(task_id, nullptr, json_name, input_size_list, output_size_list,
                                fusion_scope_iter.scope_id);
    nlohmann::json res;
    if (!ParseJson(build_res, &res)) {
      MS_LOG(EXCEPTION) << "Parse build result error.";
    }
    if (res.at(kStatus) == kRunning) {
      std::pair<int, nlohmann::json> pair(task_id, build_json);
      job_list_.insert(pair);
    } else if (res.at(kStatus) == kSuccess) {
      std::string build_result = GetJsonValue<std::string>(res, kResult);
      auto kernel_mode_item = build_manager->TaskFinishProcess(task_id, build_result, false);
      if (kernel_mode_item.second != nullptr) {
        (void)kernel_mode_ret.emplace(kernel_mode_item);
      }
    } else {
      MS_LOG(EXCEPTION) << "Kernel compile failed";
    }
  }
  QueryFusionFinishJob(build_manager, &kernel_mode_ret);
  if (!build_manager->GenSameFusionOpKernelMod(&kernel_mode_ret)) {
    MS_LOG(INFO) << "Fusion warning: Fuison op has cache failed.";
  }
  return kernel_mode_ret;
}

AscendKernelCompileManager::~AscendKernelCompileManager() { TbeFinalize(); }

void AscendKernelCompileManager::TbeFinalize() {
  MS_LOG(INFO) << "TbeFinalize start";
  if (!tbe_init_flag_) {
    MS_LOG(DEBUG) << "TbeFinalize already complete, no need do again";
    return;
  }
  tbe_init_flag_ = false;
  is_tune_flag_ = false;
  pre_build_job_list_.clear();
  job_list_.clear();
  MS_LOG(INFO) << "TbeFinalize end";
}
}  // namespace ascend
}  // namespace kernel
}  // namespace mindspore
