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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_CPU_SAMPLING_H
#define MINDSPORE_CCSRC_MINDDATA_DATASET_CPU_SAMPLING_H

#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include "minddata/dataset/engine/perf/profiling.h"
#include "minddata/dataset/engine/datasetops/dataset_op.h"

namespace mindspore {
namespace dataset {
class ExecutionTree;

// Cpu information from /proc/stat or /proc/pid/stat file
typedef struct CpuStat_s {
  uint64_t user_stat_;
  uint64_t sys_stat_;
  uint64_t io_stat_;
  uint64_t idle_stat_;
  uint64_t total_stat_;
} CpuStat;

// Cpu utilization
typedef struct CpuInfo_s {
  uint8_t user_utilization_;
  uint8_t sys_utilization_;
  uint8_t io_utilization_;
  uint8_t idle_utilization_;
} CpuUtil;

class BaseCpu {
 public:
  BaseCpu();
  ~BaseCpu() = default;
  // Collect CPU information
  virtual Status Collect() = 0;
  virtual Status SaveToFile(const std::string &file_path) = 0;

 protected:
  std::vector<CpuUtil> cpu_util_;
  CpuStat pre_cpu_stat_;
};

// Collect device cpu information
class DeviceCpu : public BaseCpu {
 public:
  DeviceCpu() : pre_running_process_(0), pre_context_switch_count_(0), first_collect_(true) {};
  ~DeviceCpu() = default;
  Status Collect() override;
  Status SaveToFile(const std::string &file_path) override;

 private:
  // Get cpu information, include use/sys/idle/io utilization
  Status ParseCpuInfo(std::string &str);

  // Get context switch count
  Status ParseCtxt(std::string &str);

  // Get running process count
  Status ParseRunningProcess(std::string &str);
  
  std::vector<uint32_t> running_process_;
  std::vector<uint64_t> context_switch_count_;
  uint32_t pre_running_process_;
  uint64_t pre_context_switch_count_;
  bool first_collect_;
};

// Sampling cpu information
// It support JSON serialization for external usage.
class CpuSampling : public Sampling {
  using TimeStamp = std::vector<uint32_t>;
 public:
  explicit CpuSampling(ExecutionTree *tree) : tree_(tree) {}

  ~CpuSampling() = default;

  // Driver function for cpu sampling.
  // This function samples the cpu information of device/process/op
  Status Sample() override;

  std::string Name() const override { return kCpuSamplingName; }

  // Save sampling data to file
  // @return Status - The error code return
  Status SaveToFile() override;

  Status Init(const std::string &dir_path, const std::string &device_id) override;

  // Change file mode after save cpu data
  Status ChangeFileMode() override;

 private:
  Status CollectTimeStamp();

  Status SaveTimeStampToFile();

  Status SaveSamplingItervalToFile();

  ExecutionTree *tree_ = nullptr;                      // ExecutionTree pointer
  std::vector<std::shared_ptr<BaseCpu>> cpu_;          // Cpu information of device/process/op
  TimeStamp time_stamp_;                               // Time stamp
};

}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_CPU_SAMPLING_H
