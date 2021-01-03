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
#include <sys/syscall.h>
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

Status DeviceCpu::Collect(ExecutionTree *tree) {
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


Status OperatorCpu::ParseCpuInfo(pid_t op_id, int64_t thread_id, std::unordered_map<int32_t, std::unordered_map<int64_t, CpuOpStat>> &op_stat) {

  pid_t pid = syscall(SYS_getpid);
  std::string stat_path = "/proc/" + std::to_string(pid) + "/task/" + std::to_string(thread_id) + "/stat";

  // Judge whether file exist first
  Path temp_path(stat_path);
  if (!temp_path.Exists()) {
    op_stat[op_id][thread_id].user_stat_ = 0;
    op_stat[op_id][thread_id].sys_stat_ = 0;
    return Status(StatusCode::kFileNotExist);
  }

  std::ifstream file(stat_path);
  if (!file.is_open()) {
    MS_LOG(WARNING) << "Open cpu file failed when collect cpu information";
    return Status::OK();
  }
  std::string str;
  getline(file, str);
  uint64_t utime;
  uint64_t stime;
  if (std::sscanf(str.c_str(), "%*d %*s %*s %*lld %*lld %*lld %*lld %*lld %*lld %*lld %*lld %*lld %*lld %lld %lld",
                  &utime, &stime) == EOF) {
    file.close();
    return Status(StatusCode::kUnexpectedError, "Get device cpu failed.");
  }
  file.close();
  op_stat[op_id][thread_id].user_stat_ = utime;
  op_stat[op_id][thread_id].sys_stat_ = stime;

  return Status::OK();
}

Status OperatorCpu::GetTotalCpuTime(uint64_t *total_stat) {
  std::ifstream file("/proc/stat");
  if (!file.is_open()) {
    MS_LOG(WARNING) << "Open cpu file faild when collect cpu information";
    return Status::OK();
  }
  std::string str;
  getline(file, str);
  uint64_t user = 0, sys = 0, idle = 0, iowait = 0, nice = 0, irq = 0, softirq = 0;
  if (std::sscanf(str.c_str(), "%*s %lld %lld %lld %lld %lld %lld %lld", &user, &nice, &sys, &idle, &iowait, &irq,
                  &softirq) == EOF) {
    file.close();
    return Status(StatusCode::kUnexpectedError, "Get device cpu failed.");
  }
  file.close();
  *total_stat = user + nice + sys + idle + iowait + irq + softirq;

  return Status::OK();
}

Status OperatorCpu::Collect(ExecutionTree *tree) {
  if (first_collect_) {
    for (auto iter = tree->begin(); iter != tree->end(); ++iter) {
      id_count++;
    }
  }

  // Obtain the op and thread mapping
  op_thread.clear();
  List<Task> allTasks = tree->AllTasks()->GetTask();
  for (auto &task1 : allTasks) {
    int32_t op_id = task1.get_operator_id();
    op_thread[op_id].emplace_back(task1.get_linux_id());
  }

  uint64_t total_stat_;
  RETURN_IF_NOT_OK(GetTotalCpuTime(&total_stat_));
  std::vector<CpuOpUtil> cpu_step_util_;
  std::unordered_map<int32_t, std::unordered_map<int64_t, CpuOpStat>> op_stat_;

  if (!first_collect_) {
    // obtain all the op id in current tasks
    std::vector<int32_t> total_op_id;
    for (auto iter = op_thread.begin(); iter != op_thread.end(); iter++) {
      total_op_id.emplace_back(iter->first);
    }

    // iter all the op, and obtain the cpu utilization of each operator
    for (auto op_id = -1; op_id < id_count; op_id++) {
      float user_util = 0, sys_util = 0;
//      int32_t op_id = iter->first;
      auto iter = std::find(total_op_id.begin(), total_op_id.end(), op_id);
      if (iter != total_op_id.end()) {
        for (auto thread_id : op_thread[op_id]) {
          ParseCpuInfo(op_id, thread_id, op_stat_);
          user_util += (op_stat_[op_id][thread_id].user_stat_ - pre_op_stat_[op_id][thread_id].user_stat_) * 1.0 /
                               (total_stat_ - pre_total_stat_) * 100;
          sys_util += (op_stat_[op_id][thread_id].sys_stat_ - pre_op_stat_[op_id][thread_id].sys_stat_) * 1.0 /
                             (total_stat_ - pre_total_stat_) * 100;
        }
      }
      CpuOpUtil info;
      info.op_id = op_id;
      info.sys_utilization_ = (uint8_t)floor(sys_util + 0.5);
      info.user_utilization_ = (uint8_t)floor(user_util + 0.5);
      cpu_step_util_.emplace_back(info);
    }
    cpu_op_util_.emplace_back(cpu_step_util_);
  } else {
    // mainly obtain the init cpu execute time in first collect
    for (auto iter = op_thread.begin(); iter != op_thread.end(); iter++) {
      int32_t op_id = iter->first;
      for (auto thread_id : iter->second) {
        ParseCpuInfo(op_id, thread_id, op_stat_);
      }
    }
  }

  // copy current op_stat into pre_op_stat
  pre_op_stat_ = op_stat_;
  pre_total_stat_ = total_stat_;

  first_collect_ = false;
  return Status::OK();
}

Status OperatorCpu::SaveToFile(const std::string &file_path) {
  Path path = Path(file_path);
  json output;
  if (path.Exists()) {
    MS_LOG(DEBUG) << file_path << " exists already";
    std::ifstream file(file_path);
    file >> output;
  }

  uint8_t index = 0;
  json OpWriter;
  for (auto op_id = -1; op_id < id_count; op_id++) {
    std::vector<uint8_t> user_util;
    std::vector<uint8_t> sys_util;
    std::transform(cpu_op_util_.begin(), cpu_op_util_.end(), std::back_inserter(user_util),
                   [&](const std::vector<CpuOpUtil> &info) { return info[index].user_utilization_; });
    std::transform(cpu_op_util_.begin(), cpu_op_util_.end(), std::back_inserter(sys_util),
                   [&](const std::vector<CpuOpUtil> &info) { return info[index].sys_utilization_; });

    json per_op_info = {{"metrics", {{"user_utilization", user_util}, {"sys_utilization", sys_util}}}, {"op_id", op_id}};
    OpWriter.emplace_back(per_op_info);
    index++;
  }
  output["op_info"] = OpWriter;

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
    RETURN_IF_NOT_OK(cpu->Collect(this->tree_));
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
  std::shared_ptr<OperatorCpu> operator_cpu = std::make_shared<OperatorCpu>();
  cpu_.push_back(device_cpu);
  cpu_.push_back(operator_cpu);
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
