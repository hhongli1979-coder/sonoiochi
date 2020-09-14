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
#include "minddata/dataset/engine/perf/gpu_utilization.h"
#include "nvml.h"
#include <algorithm>
#include <fstream>
#include <string>
#include <nlohmann/json.hpp>
#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/global_context.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace dataset {
// Constructor
GpuUtilization::GpuUtilization(int32_t dev_id) : gpu_device_id_(dev_id), avg_gpu_util_(-1), first_sample_ts_(-1) {
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  period_ = cfg->gpu_average_period();
}

// Getter
int32_t GpuUtilization::avg_gpu_util() { return avg_gpu_util_; }

// Sample method that gets called periodically every sampling interval.
Status GpuUtilization::Sample() {
  // Initialize the timestamp for the first sample.
  if (first_sample_ts_ == -1) {
    first_sample_ts_ = ProfilingTime::GetCurMilliSecond();
  }

  nvmlUtilization_t curr_util;
  nvmlReturn_t rc = nvmlDeviceGetUtilizationRates(gpu_device_handle_, &curr_util);
  CHECK_FAIL_RETURN_UNEXPECTED(rc == NVML_SUCCESS, "nvmlDeviceGetUtilizationRates failed: " + std::to_string(rc));
  MS_LOG(DEBUG) << "Current GPU (gpu, memory) usage: (" << curr_util.gpu << ", " << curr_util.memory << ")";

  int32_t cur_usage = curr_util.gpu;
  // Add the new data
  samples_.push_back(cur_usage);
  sum_ += cur_usage;

  // Compute the average gpu usage over `period_` time
  if (avg_gpu_util_ == -1) {
    auto time_elapsed = ProfilingTime::GetCurMilliSecond() - first_sample_ts_;
    if (time_elapsed > period_) {
      avg_gpu_util_ = sum_ / samples_.size();
    }
  } else {
    // Remove the oldest data, and update the average gpu usage
    sum_ -= samples_.front();
    samples_.pop_front();
    avg_gpu_util_ = sum_ / samples_.size();
  }

  return Status::OK();
}

// Save sampling data to file
Status GpuUtilization::SaveToFile() {
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  std::ofstream os(file_path_, std::ios::trunc);
  nlohmann::json output;
  output["sampling_interval"] = cfg->monitor_sampling_interval();
  output["average_over_period"] = period_;
  output["temporal gpu utilization average"] = avg_gpu_util_;
  for (int i = 0; i < std::min(50, static_cast<int>(samples_.size())); i++) {
    output["actual gpu util"][i] = samples_[i];
  }
  os << output;
  return Status::OK();
}

Status GpuUtilization::Init(const std::string &dir_path, const std::string &device_id) {
  file_path_ = (Path(dir_path) / Path("pipeline_profiling_" + Name() + "_" + device_id + ".json")).toString();

  nvmlReturn_t rc = nvmlInit();
  CHECK_FAIL_RETURN_UNEXPECTED(rc == NVML_SUCCESS, "nvmlInt failed: " + std::to_string(rc));
  uint32_t dev_count;
  rc = nvmlDeviceGetCount(&dev_count);
  CHECK_FAIL_RETURN_UNEXPECTED(rc == NVML_SUCCESS, "nvmlDeviceGetCount_v2 failed: " + std::to_string(rc));

  CHECK_FAIL_RETURN_UNEXPECTED(gpu_device_id_ < dev_count, "The specified gpu device id is out of range.");

  rc = nvmlDeviceGetHandleByIndex(gpu_device_id_, &gpu_device_handle_);
  CHECK_FAIL_RETURN_UNEXPECTED(rc == NVML_SUCCESS, "nvmlDeviceGetHandleById failed: " + std::to_string(rc));
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
