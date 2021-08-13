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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_PYNATIVE_PROFILING_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_PYNATIVE_PROFILING_H_

#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <unordered_map>

namespace mindspore {
namespace device {
constexpr int MaxDeviceLaunchProfilingDataNum = 500000;
class PynativeProfiler {
 public:
  static PynativeProfiler &GetInstance() {
    static PynativeProfiler instance;
    return instance;
  }

  void AddRealRunOpIndex() { ++real_run_op_index_; }
  void SetRealRunOpName(const std::string &name) { real_run_op_name_ = name; }
  void SetRealRunOpTime(const std::pair<double, double> &start_end) { real_run_op_time_ = start_end; }
  void SetForwardConstructGraphTime(const std::pair<double, double> &start_end) {
    forward_construct_graph_time_ = start_end;
  }
  void SetForwardInferTime(const std::pair<double, double> &start_end) { forward_infer_time_ = start_end; }
  void SetForwardRunOpImplTime(const std::pair<double, double> &start_end) { forward_run_op_impl_time_ = start_end; }
  void SetOpNameAndLaunchTime(const std::pair<std::string, std::pair<double, double>> &name_start_end) {
    if (op_name_launch_time_vec_.size() > MaxDeviceLaunchProfilingDataNum) {
      return;
    }
    op_name_launch_time_vec_.push_back(name_start_end);
  }
  void SetBackwardRunOpsImplTime(const std::pair<double, double> &start_end) {
    backward_run_ops_impl_time_ = start_end;
  }
  void SetBackwardBuildOpsTime(const std::pair<double, double> &start_end) { backward_build_ops_time_ = start_end; }
  void SetBackwardRunOpImplTime(const std::pair<double, double> &start_end) {
    backward_run_op_impl_time_vec_.push_back(start_end);
  }
  void SingleOpForwardHostProfilingData();
  void SingleOpBackwardProfilingData();
  void SingleOpDeviceProfilingData();

 private:
  PynativeProfiler();
  ~PynativeProfiler() = default;
  PynativeProfiler(const PynativeProfiler &) = delete;
  PynativeProfiler &operator=(const PynativeProfiler &) = delete;
  bool enable_profiler_flag = false;
  bool forward_flag = true;
  int real_run_op_index_ = 0;
  std::string real_run_op_name_;
  std::pair<double, double> real_run_op_time_;
  std::pair<double, double> forward_construct_graph_time_;
  std::pair<double, double> forward_infer_time_;
  std::pair<double, double> forward_run_op_impl_time_;
  int backward_run_ops_index_ = -1;
  std::pair<double, double> backward_run_ops_impl_time_;
  std::pair<double, double> backward_build_ops_time_;
  std::vector<std::pair<double, double>> backward_run_op_impl_time_vec_;
  std::vector<std::pair<std::string, std::pair<double, double>>> op_name_launch_time_vec_;
};
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_PYNATIVE_PROFILING_H_
