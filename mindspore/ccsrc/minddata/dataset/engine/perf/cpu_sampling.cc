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
#include "minddata/dataset/engine/perf/cpu_sampling.h"
#include <math.h>
#include <algorithm>
#include <fstream>
#include <memory>
#include <string>
#include <cstdio>
#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "minddata/dataset/util/path.h"

using json = nlohmann::json;
namespace mindspore {
namespace dataset {

BaseCpu::BaseCpu() {
  pre_cpu_stat_.user_stat_ = 0;
  pre_cpu_stat_.sys_stat_ = 0;
  pre_cpu_stat_.io_stat_ = 0;
  pre_cpu_stat_.idle_stat_ = 0;
  pre_cpu_stat_.total_stat_ = 0;
}

Status DeviceCpu::ParseCpuInfo(std::string &str) {
  CpuStat cpu_stat;
  uint64_t nice = 0;
  uint64_t irq = 0;
  uint64_t softirq = 0;
  if (std::sscanf(str.c_str(), "%*s %lld %lld %lld %lld %lld %lld %lld",
    &cpu_stat.user_stat_, &nice, &cpu_stat.sys_stat_, &cpu_stat.idle_stat_, &cpu_stat.io_stat_, &irq, &softirq) == EOF) {
    return Status(StatusCode::kUnexpectedError, "Get device cpu failed.");
  }

  cpu_stat.total_stat_ = cpu_stat.user_stat_ + nice + cpu_stat.sys_stat_ + cpu_stat.idle_stat_ + cpu_stat.io_stat_ + irq + softirq;
  // Caculate the utilization from the second sampling
  if (!first_collect_) {
    CpuUtil info;
    info.user_utilization_ = floor((cpu_stat.user_stat_ - pre_cpu_stat_.user_stat_) * 1.0 / (cpu_stat.total_stat_ - pre_cpu_stat_.total_stat_) * 100 + 0.5);
    info.sys_utilization_ = floor((cpu_stat.sys_stat_ - pre_cpu_stat_.sys_stat_) * 1.0 / (cpu_stat.total_stat_ - pre_cpu_stat_.total_stat_) * 100 + 0.5);
    info.io_utilization_ = floor((cpu_stat.io_stat_ - pre_cpu_stat_.io_stat_) * 1.0 / (cpu_stat.total_stat_ - pre_cpu_stat_.total_stat_) * 100 + 0.5);
    info.idle_utilization_ = floor((cpu_stat.idle_stat_ - pre_cpu_stat_.idle_stat_) *1.0 / (cpu_stat.total_stat_ - pre_cpu_stat_.total_stat_) * 100 + 0.5);
    cpu_util_.emplace_back(info);
  }
  pre_cpu_stat_.user_stat_ = cpu_stat.user_stat_;
  pre_cpu_stat_.sys_stat_ = cpu_stat.sys_stat_;
  pre_cpu_stat_.io_stat_ = cpu_stat.io_stat_;
  pre_cpu_stat_.idle_stat_ = cpu_stat.idle_stat_;
  pre_cpu_stat_.total_stat_ = cpu_stat.total_stat_;
  
  return Status::OK();
}

Status DeviceCpu::ParseCtxt(std::string &str) {
  uint64_t ctxt;
  if (std::sscanf(str.c_str(), "%*s %lld", &ctxt) == EOF) {
    return Status(StatusCode::kUnexpectedError, "Get context switch count failed.");
  }
  // Caculate the utilization from the second sampling
  if (!first_collect_) {
    context_switch_count_.push_back(ctxt - pre_context_switch_count_);
  }
  pre_context_switch_count_ = ctxt;
  return Status::OK();
}

Status DeviceCpu::ParseRunningProcess(std::string &str) {
  uint32_t running_process;
  if (std::sscanf(str.c_str(), "%*s %d", &running_process) == EOF) {
    return Status(StatusCode::kUnexpectedError, "Get context switch count failed.");
  }
  // Drop the first value in order to collect same amount of cpu utilization
  if (!first_collect_) {
    running_process_.push_back(running_process);
  }

  return Status::OK();
}

Status DeviceCpu::Collect() {
  std::ifstream file("/proc/stat");
  if (!file.is_open()) {
    MS_LOG(WARNING) << "Open cpu file faild when collect cpu information";
    return Status::OK();
  }
  bool first_line = true;
  std::string line;
  while(getline(file, line)) {
    if (first_line) {
      first_line = false;
      RETURN_IF_NOT_OK(ParseCpuInfo(line));
    }
    if (line.find("ctxt") != std::string::npos) {
      RETURN_IF_NOT_OK(ParseCtxt(line));
    }
    if (line.find("procs_running") != std::string::npos) {
      RETURN_IF_NOT_OK(ParseRunningProcess(line));
    }
  }
  file.close();

  first_collect_ = false; 
  return Status::OK();
}

Status DeviceCpu::SaveToFile(const std::string &file_path) {
  Path path = Path(file_path);
  json output;
  if (path.Exists()) {
    MS_LOG(DEBUG) << file_path << " exists alreadly";
    std::ifstream file(file_path);
    file >> output;
  } else {
    output["sampling_interval"] = GlobalContext::config_manager()->monitor_sampling_interval();
  }

  std::vector<int8_t> user_util;
  std::transform(cpu_util_.begin(), cpu_util_.end(), std::back_inserter(user_util),
                 [&](const CpuUtil &info) { return info.user_utilization_; });
  std::vector<int8_t> sys_util;
  std::transform(cpu_util_.begin(), cpu_util_.end(), std::back_inserter(sys_util),
                 [&](const CpuUtil &info) { return info.sys_utilization_; });
  std::vector<int8_t> io_util;
  std::transform(cpu_util_.begin(), cpu_util_.end(), std::back_inserter(io_util),
                 [&](const CpuUtil &info) { return info.io_utilization_; });
  std::vector<int8_t> idle_util;
  std::transform(cpu_util_.begin(), cpu_util_.end(), std::back_inserter(idle_util),
                 [&](const CpuUtil &info) { return info.idle_utilization_; });

  output["device_info"] = {{"user_utilization", user_util}, {"sys_utilization", sys_util}, {"io_utilization", io_util},
                           {"idle_utilization", idle_util}, {"runable_processes", running_process_},
                           {"context_switch_count", context_switch_count_}};

  // Discard the content of the file when opening.
  std::ofstream os(file_path, std::ios::trunc);
  os << output;

  MS_LOG(INFO) << "Save device cpu success.";
  return Status::OK();
}

Status CpuSampling::CollectTimeStamp() {
  time_stamp_.emplace_back(ProfilingTime::GetCurMilliSecond());
  return Status::OK();
}

// Sample action
Status CpuSampling::Sample() {
  // Collect cpu information
  for (auto cpu : cpu_) {
    RETURN_IF_NOT_OK(cpu->Collect());
  }

  // Collect time stamp
  RETURN_IF_NOT_OK(CollectTimeStamp());
  return Status::OK();
}

Status CpuSampling::SaveTimeStampToFile() {
  // Save time stamp to json file
  // If the file is already exist, simply add the data to corresponding field.
  Path path = Path(file_path_);
  json output;
  if (path.Exists()) {
    std::ifstream file(file_path_);
    file >> output;
  }
  output["time_stamp"] = time_stamp_;
  std::ofstream os(file_path_, std::ios::trunc);
  os << output;
  
  return Status::OK();
}

Status CpuSampling::SaveSamplingItervalToFile() {
  // If the file is already exist, simply add the data to corresponding field.
  Path path = Path(file_path_);
  json output;
  if (path.Exists()) {
    std::ifstream file(file_path_);
    file >> output;
  }
  output["sampling_interval"] = GlobalContext::config_manager()->monitor_sampling_interval();
  std::ofstream os(file_path_, std::ios::trunc);
  os << output;
 
  return Status::OK();
}

// Save profiling data to file
Status CpuSampling::SaveToFile() {
  // Save time stamp to json file
  RETURN_IF_NOT_OK(SaveTimeStampToFile());

  // Save time stamp to json file
  RETURN_IF_NOT_OK(SaveSamplingItervalToFile());

  // Save cpu information to json file
  for (auto cpu : cpu_) {
    RETURN_IF_NOT_OK(cpu->SaveToFile(file_path_));
  }
  
  return Status::OK();
}

Status CpuSampling::Init(const std::string &dir_path, const std::string &device_id) {
  file_path_ = (Path(dir_path) / Path("minddata_cpu_utilization_" + device_id + ".json")).toString();
  std::shared_ptr<DeviceCpu> device_cpu = std::make_shared<DeviceCpu>();
  cpu_.push_back(device_cpu);
  return Status::OK();
}

Status CpuSampling::ChangeFileMode() {
  if (chmod(common::SafeCStr(file_path_), S_IRUSR | S_IWUSR) == -1) {
    std::string err_str = "Change file mode failed," + file_path_;
    return Status(StatusCode::kUnexpectedError, err_str);
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
