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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PROFILER_DEVICE_PYNATIVE_PROFILING_H_
#define MINDSPORE_MINDSPORE_CCSRC_PROFILER_DEVICE_PYNATIVE_PROFILING_H_

#include <memory>
#include <vector>
#include <map>
#include <utility>
#include <string>
#include <iostream>
#include <fstream>
#include "backend/session/kernel_graph.h"
#include "backend/kernel_compiler/kernel.h"

namespace mindspore {
namespace device {
class PynativeProfiler {
 public:
  PynativeProfiler() = default;
  ~PynativeProfiler() = default;
  PynativeProfiler(const PynativeProfiler &) = delete;
  PynativeProfiler &operator=(const PynativeProfiler &) = delete;

  static void SetRealRunOpTime(const std::pair<double, double> &tmp) { real_run_op_start_time_end_time_ = tmp; }
  static void SetRealRunOpIndexAndName(const std::pair<int, std::string> &index_name) {
    real_run_op_index_name_ = index_name;
  }
  std::string GetRealOpName(const std::string &tmp);
  static void LaunchKernelWithSingleKernelProfilingAnalysis();
  void LaunchKernelWithAllKernelProfilingAnalysis();

 protected:
  static std::pair<int, std::string> real_run_op_index_name_;
  static std::pair<double, double> real_run_op_start_time_end_time_;
  static std::vector<std::pair<std::string, double>> op_name_launch_cost_time_vec_;
  static std::map<std::string, double> single_op_total_launch_cost_time_map_;
  static std::pair<int, double> total_kernel_num_total_launch_cost_time_;
};
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PROFILER_DEVICE_PYNATIVE_PROFILING_H_
