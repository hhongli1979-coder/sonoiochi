/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "runtime/profiler/profiler.h"
#include <functional>
#include "utils/file_utils.h"
#include "include/common/debug/common.h"

namespace mindspore {
namespace runtime {
// The string of json file.
static const char kJsonName[] = "name";
static const char kJsonPh[] = "ph";
static const char kJsonPid[] = "pid";
static const char kJsonTid[] = "tid";
static const char kJsonTs[] = "ts";
static const char kJsonDur[] = "dur";
static const char kJsonBegin[] = "B";

// The env of runtime profiler.
static const char kEnableRuntimeProfiler[] = "MS_ENABLE_RUNTIME_PROFILER";
static const char kRuntimeProfilerTopNum[] = "MS_ENABLE_PROFILER_TOP_NUM";

// Save file name.
static const char kJsonFileName[] = "RuntimeProfiler.json";
static const char kSummaryInfoFileName[] = "RuntimeProfilerSummary.txt";
static const char kDetailInfoFileName[] = "RuntimeProfilerDetail.txt";

static const std::map<ProfilerModule, std::string> kProfilerModuleString = {
  {ProfilerModule::kPython, "Python"}, {ProfilerModule::kRuntime, "Runtime"}, {ProfilerModule::kPynative, "Pynative"},
  {ProfilerModule::kKernel, "Kernel"}, {ProfilerModule::kOther, "Other"},
};

static const std::map<ProfilerEvent, std::string> kProfilerEventString = {
  {ProfilerEvent::kDefault, "Default"},
  {ProfilerEvent::kKernelInfer, "KernelInfer"},
  {ProfilerEvent::kKernelResize, "KernelResize"},
  {ProfilerEvent::kKernelLaunch, "KernelLaunch"},
  {ProfilerEvent::kKernelUpdate, "KernelUpdate"},
  {ProfilerEvent::kGraphLaunch, "GraphLaunch"},
  {ProfilerEvent::kInputProcess, "InputProcess"},
  {ProfilerEvent::kOutputProcess, "OutputProcess"},
  {ProfilerEvent::kSummaryProcess, "SummaryProcess"},
  {ProfilerEvent::kWaitTaskFinish, "WaitTaskFinish"},
  {ProfilerEvent::kClearData, "ClearData"},
  {ProfilerEvent::kPreLaunch, "PreLaunch"},
  {ProfilerEvent::kPostLaunch, "PostLaunch"},
  {ProfilerEvent::kEraseInput, "EraseInput"},
  {ProfilerEvent::kSendOutput, "SendOutput"},
  {ProfilerEvent::kMemoryAlloc, "MemoryAlloc"},
  {ProfilerEvent::kMemoryFree, "MemoryFree"},
  {ProfilerEvent::kCopyData, "CopyData"},
  {ProfilerEvent::kRunOpPy, "RunOpPy"},
  {ProfilerEvent::kRunOpForwardTask, "ForwardTask"},
  {ProfilerEvent::kRunOpBackendTask, "BackendTask"} {ProfilerEvent::kRunOpGradTask, "GradTask"},
  {ProfilerEvent::kRunOpDoCast, "DoCast"},
  {ProfilerEvent::kRunOpInfer, "RunOpInfer"},
  {ProfilerEvent::kRunOpGetInputTensor, "GetInputTensor"},
  {ProfilerEvent::kRunOpGetGraphInfo, "GetGraphInfo"},
  {ProfilerEvent::kRunOpCopyInput, "CopyInput"},
  {ProfilerEvent::kRunOpLaunch, "RunOpLaunch"},
  {ProfilerEvent::kRunOpDoOpGrad, "DoOpGrad"},
};

namespace {
uint64_t GetTimeStamp() {
  auto now_time = std::chrono::steady_clock::now();
  int64_t us_time_stamp = std::chrono::duration_cast<std::chrono::microseconds>(now_time.time_since_epoch()).count();
  return static_cast<uint64_t>(us_time_stamp);
}

// For example: ScopeName(XX/XX/ReLU-op1) --> BriefName(ReLU)
std::string GetBriefName(const std::string &scope_name) {
  auto first_index = scope_name.rfind('/');
  auto second_index = scope_name.rfind('-');
  if ((first_index != std::string::npos) && (second_index != std::string::npos) &&
      (first_index + 1 < scope_name.size()) && (first_index + 1 < second_index)) {
    return scope_name.substr(first_index + 1, second_index - 1);
  }
  return scope_name;
}

std::string GetTidString(const std::thread::id &tid) {
  std::stringstream ss;
  ss << tid;
  return ss.str();
}

std::string GetRealPathName(const std::string &name) {
  auto path_name = GetSaveGraphsPathName(name);
  auto real_path = mindspore::Common::CreatePrefixPath(path_name);
  if (!real_path.has_value()) {
    MS_LOG(ERROR) << "Get real path failed, path: " << path_name;
    return ("./" + name);
  }
  return real_path.value();
}
}  // namespace

ProfilerRecorder::ProfilerRecorder(ProfilerModule module, ProfilerEvent event, const std::string &op_name,
                                   bool is_need_summary) {
  if (!ProfilerAnalyzer::GetInstance().profiler_enable()) {
    return;
  }
  module_ = module;
  event_ = event;
  op_name_ = GetBriefName(op_name);
  start_time_ = GetTimeStamp();
  is_need_summary_ = is_need_summary;
}

ProfilerRecorder::~ProfilerRecorder() {
  if (!ProfilerAnalyzer::GetInstance().profiler_enable()) {
    return;
  }
  ProfilerAnalyzer::GetInstance().RecordData(
    std::make_shared<ProfilerData>(module_, event_, op_name_, start_time_, GetTimeStamp()));
}

ProfilerAnalyzer &ProfilerAnalyzer::GetInstance() noexcept {
  static ProfilerAnalyzer instance{};
  return instance;
}

void ProfilerAnalyzer::Initialize() {
  if (init_) {
    return;
  }
  init_ = true;

  if (common::GetEnv(kEnableRuntimeProfiler) != "1") {
    return;
  }
  profiler_enable_ = true;
  auto top_num_env = common::GetEnv(kRuntimeProfilerTopNum);
  if (top_num_env != std::string()) {
    show_top_num_ = stoi(top_num_env);
  }

  json_file_name_ = GetRealPathName(kJsonFileName);
  summary_info_file_name_ = GetRealPathName(kSummaryInfoFileName);
  detail_info_file_name_ = GetRealPathName(kDetailInfoFileName);
}

void ProfilerAnalyzer::Clear() {
  if (!profiler_enable_) {
    return;
  }

  // Reset the saved data.
  step_total_time_ = 0;
  data_.clear();
  module_infos_.clear();
  json_infos_.clear();
}

void ProfilerAnalyzer::RecordData(const ProfilerDataPtr &data) {
  MS_EXCEPTION_IF_NULL(data);
  std::unique_lock<std::mutex> lock(data_mutex_);
  (void)data_.emplace_back(data);
}

void ProfilerAnalyzer::StartStep() {
  Initialize();
  if (!profiler_enable_) {
    return;
  }
  ++step_;

  std::unique_lock<std::mutex> lock(data_mutex_);
  // Reset the saved data.
  Clear();
}

void ProfilerAnalyzer::EndStep() {
  if (!profiler_enable_) {
    return;
  }
  std::unique_lock<std::mutex> lock(data_mutex_);
  if (data_.empty()) {
    return;
  }

  // Process data.
  for (auto &data : data_) {
    MS_EXCEPTION_IF_NULL(data);
    SaveJsonData(data);
    AnalyzeSummaryData(data);
  }

  // Dump data.
  DumpJsonData();
  DumpDetailData();
  DumpSummaryData();

  // Reset the saved data.
  Clear();
}

void ProfilerAnalyzer::SaveJsonData(const ProfilerDataPtr &data) {
  MS_EXCEPTION_IF_NULL(data);
  nlohmann::json json_data;
  json_data[kJsonName] =
    kProfilerModuleString.at(data->module_) + "::" + kProfilerEventString.at(data->event_) + "::" + data->op_name_;
  json_data[kJsonPh] = kJsonBegin;
  json_data[kJsonPid] = std::to_string(data->pid_);
  json_data[kJsonTid] = GetTidString(data->tid_);
  json_data[kJsonTs] = data->start_time_;
  json_data[kJsonDur] = data->dur_time_;

  json_infos_.emplace_back(json_data);
}

void ProfilerAnalyzer::AnalyzeSummaryData(const ProfilerDataPtr &data) {
  MS_EXCEPTION_IF_NULL(data);
  step_total_time_ += data->dur_time_;

  if (module_infos_.count(data->module_) > 0) {
    auto &module_info = module_infos_[data->module_];
    MS_EXCEPTION_IF_NULL(module_info);
    MS_EXCEPTION_IF_NULL(module_info->module_statistics_info_);
    module_info->module_statistics_info_->AddTime(data->dur_time_);
    return AnalyzeEventSummaryData(&module_info->event_infos_, data);
  }

  auto module_info = std::make_shared<ProfilerModuleInfo>();
  module_info->module_statistics_info_ =
    std::make_shared<ProfilerStatisticsInfo>(kProfilerModuleString.at(data->module_), data->dur_time_);
  (void)module_infos_.emplace(data->module_, module_info);
  AnalyzeEventSummaryData(&module_info->event_infos_, data);
}

void ProfilerAnalyzer::AnalyzeEventSummaryData(std::map<ProfilerEvent, ProfilerEventInfoPtr> *const event_infos,
                                               const ProfilerDataPtr &data) {
  MS_EXCEPTION_IF_NULL(event_infos);
  MS_EXCEPTION_IF_NULL(data);
  if (event_infos->count(data->event_) > 0) {
    auto &event_info = (*event_infos)[data->event_];
    MS_EXCEPTION_IF_NULL(event_info);
    MS_EXCEPTION_IF_NULL(event_info->event_statistics_info_);
    event_info->event_statistics_info_->AddTime(data->dur_time_);
    return AnalyzeOpSummaryData(&event_info->op_infos_, data);
  }

  auto event_info = std::make_shared<ProfilerEventInfo>();
  event_info->event_statistics_info_ =
    std::make_shared<ProfilerStatisticsInfo>(kProfilerEventString.at(data->event_), data->dur_time_);
  (void)event_infos->emplace(data->event_, event_info);
  AnalyzeOpSummaryData(&event_info->op_infos_, data);
}

void ProfilerAnalyzer::AnalyzeOpSummaryData(mindspore::HashMap<std::string, ProfilerStatisticsInfoPtr> *const op_infos,
                                            const ProfilerDataPtr &data) {
  MS_EXCEPTION_IF_NULL(op_infos);
  MS_EXCEPTION_IF_NULL(data);
  if (op_infos->count(data->op_name_) > 0) {
    auto &op_info = (*op_infos)[data->op_name_];
    MS_EXCEPTION_IF_NULL(op_info);
    return op_info->AddTime(data->dur_time_);
  }

  auto op_info = std::make_shared<ProfilerStatisticsInfo>(data->op_name_, data->dur_time_);
  (void)op_infos->emplace(data->op_name_, op_info);
}

void ProfilerAnalyzer::DumpJsonData() {
  ChangeFileMode(json_file_name_, S_IWUSR);
  std::ofstream ofs(json_file_name_);
  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open file [" << json_file_name_ << "] failed!";
    return;
  }
  ofs << json_infos_.dump();
  ChangeFileMode(json_file_name_, S_IRUSR);
}

void ProfilerAnalyzer::DumpDetailData() {
  ChangeFileMode(detail_info_file_name_, S_IWUSR);
  std::ofstream ofs(detail_info_file_name_);
  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open file [" << detail_info_file_name_ << "] failed!";
    return;
  }

  ofs << "[Step:" << step_ << "\ttotal_time:" << step_total_time_ << "]\n";
  for (auto &data : data_) {
    MS_EXCEPTION_IF_NULL(data);
    ofs << "\tmodule:" << kProfilerModuleString.at(data->module_) << "\tevent:" << kProfilerEventString.at(data->event_)
        << "\top:" << data->op_name_ << "\tstart_time:" << data->start_time_ << "\tdur_time:" << data->dur_time_
        << "\tend_time:" << data->end_time_ << "\ttid:" << GetTidString(data->tid_) << "\tpid:" << data->pid_ << "\n";
  }

  ChangeFileMode(detail_info_file_name_, S_IRUSR);
}

void ProfilerAnalyzer::DumpSummaryData() {
  ChangeFileMode(summary_info_file_name_, S_IWUSR);
  std::ofstream ofs(summary_info_file_name_);
  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open file [" << summary_info_file_name_ << "] failed!";
    return;
  }
  ofs << "[Step:" << step_ << "\ttotal_time:" << step_total_time_ << "]\n";
  DumpModuleSummaryData(ofs);
  ChangeFileMode(summary_info_file_name_, S_IRUSR);
}

void ProfilerAnalyzer::DumpModuleSummaryData(std::ofstream &ofs) {
  // Order module info by total time.
  std::multimap<uint64_t, ProfilerModuleInfo *, std::greater_equal<uint64_t>> order_module_infos;
  for (auto &module_info : module_infos_) {
    MS_EXCEPTION_IF_NULL(module_info.second);
    auto &module_statistics_info = module_info.second->module_statistics_info_;
    MS_EXCEPTION_IF_NULL(module_statistics_info);
    module_statistics_info->Average();
    module_statistics_info->CalculatePercent(step_total_time_);
    (void)order_module_infos.emplace(module_statistics_info->total_time_, module_info.second.get());
  }

  for (auto &order_module_info : order_module_infos) {
    auto &module_statistics_info = order_module_info.second->module_statistics_info_;
    ofs << "\tModule:" << module_statistics_info->name_ << "\ttotal_time:" << module_statistics_info->total_time_
        << "\taverage_time:" << module_statistics_info->average_time_
        << "\ttotal_count:" << module_statistics_info->count_ << "\tpercent:" << module_statistics_info->percent_
        << "%\n";
    DumpEventSummaryData(order_module_info.second->event_infos_, ofs);
  }
}

void ProfilerAnalyzer::DumpEventSummaryData(const std::map<ProfilerEvent, ProfilerEventInfoPtr> &event_infos,
                                            std::ofstream &ofs) {
  // Order event info by total time.
  std::multimap<uint64_t, ProfilerEventInfo *, std::greater_equal<uint64_t>> order_event_infos;
  for (auto &event_info : event_infos) {
    MS_EXCEPTION_IF_NULL(event_info.second);
    auto &event_statistics_info = event_info.second->event_statistics_info_;
    MS_EXCEPTION_IF_NULL(event_statistics_info);
    event_statistics_info->Average();
    event_statistics_info->CalculatePercent(step_total_time_);
    (void)order_event_infos.emplace(event_statistics_info->total_time_, event_info.second.get());
  }

  for (auto &order_event_info : order_event_infos) {
    auto &event_statistics_info = order_event_info.second->event_statistics_info_;
    ofs << "\t\tEvent:" << event_statistics_info->name_ << "\ttotal_time:" << event_statistics_info->total_time_
        << "\taverage_time:" << event_statistics_info->average_time_
        << "\ttotal_count:" << event_statistics_info->count_ << "\tpercent:" << event_statistics_info->percent_
        << "%\n";
    DumpOpSummaryData(order_event_info.second->op_infos_, ofs);
  }
}

void ProfilerAnalyzer::DumpOpSummaryData(const mindspore::HashMap<std::string, ProfilerStatisticsInfoPtr> &op_infos,
                                         std::ofstream &ofs) {
  // Order op info by total time and average time.
  std::multimap<uint64_t, ProfilerStatisticsInfo *, std::greater_equal<uint64_t>> total_time_order_op_infos;
  std::multimap<double, ProfilerStatisticsInfo *, std::greater_equal<double>> average_time_order_op_infos;
  for (auto &op_info : op_infos) {
    auto &op_statistics_info = op_info.second;
    MS_EXCEPTION_IF_NULL(op_statistics_info);
    op_statistics_info->Average();
    op_statistics_info->CalculatePercent(step_total_time_);
    (void)total_time_order_op_infos.emplace(op_statistics_info->total_time_, op_statistics_info.get());
    (void)average_time_order_op_infos.emplace(op_statistics_info->average_time_, op_statistics_info.get());
  }

  // Show the op info by the total time top num.
  ofs << "\t\t\tTotal time top " << show_top_num_ << " operaters:\n";
  int show_num = 0;
  for (auto &order_op_info : total_time_order_op_infos) {
    if (++show_num > show_top_num_) {
      break;
    }
    auto &op_statistics_info = order_op_info.second;
    ofs << "\t\t\t\tOp:" << op_statistics_info->name_ << "\ttotal_time:" << op_statistics_info->total_time_
        << "\taverage_time:" << op_statistics_info->average_time_ << "\ttotal_count:" << op_statistics_info->count_
        << "\tpercent:" << op_statistics_info->percent_ << "%\n";
  }

  // Show the op info by the average time top num.
  ofs << "\t\t\tAverage time top " << show_top_num_ << " operaters:\n";
  show_num = 0;
  for (auto &order_op_info : total_time_order_op_infos) {
    if (++show_num > show_top_num_) {
      break;
    }
    auto &op_statistics_info = order_op_info.second;
    ofs << "\t\t\t\tOp:" << op_statistics_info->name_ << "\taverage_time:" << op_statistics_info->average_time_
        << "\ttotal_time:" << op_statistics_info->total_time_ << "\ttotal_count:" << op_statistics_info->count_
        << "\tpercent:" << op_statistics_info->percent_ << "%\n";
  }
}
}  // namespace runtime
}  // namespace mindspore
