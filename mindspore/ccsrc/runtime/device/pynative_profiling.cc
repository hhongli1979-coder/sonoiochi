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

#include "runtime/device/pynative_profiling.h"
#include <iostream>
#include <fstream>
#include <ctime>
#include <utility>
#include <string>

namespace mindspore {
namespace device {
constexpr int SecondToMicroSecond = 1000;
std::pair<int, std::string> PynativeProfiler::real_run_op_index_name_;
std::pair<double, double> PynativeProfiler::real_run_op_start_time_end_time_;
std::vector<std::pair<std::string, double>> PynativeProfiler::op_name_launch_cost_time_vec_ = {};
std::map<std::string, double> PynativeProfiler::single_op_total_launch_cost_time_map_ = {};
std::pair<int, double> PynativeProfiler::total_kernel_num_total_launch_cost_time_;
std::string PynativeProfiler::GetRealOpName(const std::string &tmp) {
  auto iter1 = tmp.find('/');
  auto iter2 = tmp.find('-');
  return tmp.substr(iter1 + 1, iter2 - iter1 - 1);
}

void PynativeProfiler::LaunchKernelWithSingleKernelProfilingAnalysis() {
  static std::ofstream of1("pynative_forward_profiling_data.csv");
  if (real_run_op_index_name_.first == 1) {
    of1 << "RealRunOpIndex" << ',' << "RealRunOpName" << ',' << "OpName" << ',' << "OpDeviceTime(ms)" << ','
        << "RealRunOpTime(ms)" << std::endl;
  }
  double real_run_op_time = real_run_op_start_time_end_time_.second - real_run_op_start_time_end_time_.first;
  if (op_name_launch_cost_time_vec_.empty()) {
    of1 << real_run_op_index_name_.first << ',' << real_run_op_index_name_.second << ',' << "nan" << ',' << 0 << ','
        << real_run_op_time * SecondToMicroSecond << std::endl;
    return;
  }
  for (size_t i = 0; i < op_name_launch_cost_time_vec_.size(); ++i) {
    of1 << real_run_op_index_name_.first << ',' << real_run_op_index_name_.second << ','
        << op_name_launch_cost_time_vec_[i].first << ',' << op_name_launch_cost_time_vec_[i].second << ','
        << real_run_op_time * SecondToMicroSecond << std::endl;
  }
  op_name_launch_cost_time_vec_.clear();
}

void PynativeProfiler::LaunchKernelWithAllKernelProfilingAnalysis() {
  std::ofstream of2("pynative_forward_kernel_profiling_data.csv");
  of2 << "OpName" << ',' << "OpTotalDeviceTime(ms)" << std::endl;
  for (const auto &i : single_op_total_launch_cost_time_map_) {
    of2 << i.first << ',' << i.second << std::endl;
  }
  single_op_total_launch_cost_time_map_.clear();
  // add total_kernel_num_total_launch_cost_time_ to of2 file
  of2 << "======" << ',' << "======" << std::endl;
  of2 << total_kernel_num_total_launch_cost_time_.first << ',' << total_kernel_num_total_launch_cost_time_.second
      << std::endl;
}
}  // namespace device
}  // namespace mindspore
