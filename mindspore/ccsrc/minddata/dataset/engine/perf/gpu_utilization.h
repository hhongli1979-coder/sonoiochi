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
#ifndef MINDSPORE_GPU_UTILIZATION_H
#define MINDSPORE_GPU_UTILIZATION_H

#include <nvml.h>
#include <memory>
#include <string>
#include <deque>
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/engine/perf/monitor.h"
#include "minddata/dataset/engine/perf/profiling.h"

namespace mindspore {
namespace dataset {

/// \class GpuUtilization
/// \brief Sampling class providing an average GPU utilization over a `period_` time.
class GpuUtilization : public Sampling {
 public:
  /// \brief Constructor
  /// \param[in] period The time period in millisecond to average the gpu utilization samples.
  explicit GpuUtilization(int32_t dev_id);

  /// \brief Destructor
  ~GpuUtilization() = default;

  /// \brief Getter for the average GPU utilization over `period` milliseconds.
  ///        if the period_ has not elapsed, it will return -1
  int32_t avg_gpu_util();

  /// \brief This function is called by the monitoring thread every sampling interval and
  /// samples the gpu utilization.
  Status Sample() override;

  /// \brief Getter for this class name
  std::string Name() const override { return kGpuUtilizationSamplingName; }

  /// \brief This initialization method initializes NVML gpu library
  /// \return Status - The error code return
  Status Init(const std::string &dir_path, const std::string &device_id) override;

  /// \brief Save sampling data to file. Only called at the end of execution when the runtime is interrupted
  /// or the tree has finished the execution.
  /// \return Status - The error code return
  Status SaveToFile() override;

 private:
  // Samples of GPU utilization that are collected
  std::deque<int32_t> samples_;
  double sum_;
  // The 'temporal mean' of GPU utilization over period_ time. Initialzed to -1 at the constructor.
  int32_t avg_gpu_util_;
  int32_t period_;
  // Timestamp for the first sample
  int32_t first_sample_ts_;

  int32_t gpu_device_id_;
  nvmlDevice_t gpu_device_handle_;
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_GPU_UTILIZATION_H
