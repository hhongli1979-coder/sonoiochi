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
#include <utility>
#include <memory>
#include <string>
#include "utils/profile.h"
#include "utils/utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
PynativeProfiler::PynativeProfiler() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  enable_profiler_flag = ms_context->get_param<bool>(MS_CTX_ENABLE_PROFILING);
}

void PynativeProfiler::SingleOpForwardHostProfilingData() {
  if (!enable_profiler_flag) {
    return;
  }
  static std::ofstream of_host("pynative_forward_host_profiling_data.csv");
  of_host.setf(std::ios::fixed, std::ios::floatfield);
  if (real_run_op_index_ == 1) {
    of_host << "RealRunOpIndex" << ',' << "RealRunOpName" << ',' << "RealRunOpStartTime(s)" << ','
            << "ForwardConstructGraphStartTime(s)" << ',' << "ForwardConstructGraphEndTime(s)" << ','
            << "ForwardInferStartTime(s)" << ',' << "ForwardInferEndTime(s)" << ',' << "ForwardRunOpImplStartTime(s)"
            << ',' << "ForwardRunOpImplEndTime(s)" << ',' << "RealRunOpEndTime(s)" << std::endl;
  }
  of_host << real_run_op_index_ << ',' << real_run_op_name_ << ',' << real_run_op_time_.first << ','
          << forward_construct_graph_time_.first << ',' << forward_construct_graph_time_.second << ','
          << forward_infer_time_.first << ',' << forward_infer_time_.second << ',' << forward_run_op_impl_time_.first
          << ',' << forward_run_op_impl_time_.second << ',' << real_run_op_time_.second << std::endl;
}

void PynativeProfiler::SingleOpBackwardProfilingData() {
  if (!enable_profiler_flag || backward_run_op_impl_time_vec_.empty()) {
    return;
  }
  static std::ofstream of_host("pynative_backward_host_profiling_data.csv");
  real_run_op_index_ = 0;
  of_host.setf(std::ios::fixed, std::ios::floatfield);
  of_host << "BackwardIndex" << ',' << "RunOpsInGraphImplStartTime(s)" << ',' << "BuildOpsInGraphImplStartTime(s)"
          << ',' << "BuildOpsInGraphImplEndTime(s)" << ',' << "BackwardRunOpImplStartTime(s)" << ','
          << "BackwardRunOpImplEndTime(s)" << ',' << "RunOpsInGraphImplEndTime(s)" << std::endl;
  for (size_t i = 1; i <= backward_run_op_impl_time_vec_.size(); ++i) {
    of_host << i << ',' << backward_run_ops_impl_time_.first << ',' << backward_build_ops_time_.first << ','
            << backward_build_ops_time_.second << ',' << backward_run_op_impl_time_vec_[i - 1].first << ','
            << backward_run_op_impl_time_vec_[i - 1].second << ',' << backward_run_ops_impl_time_.second << std::endl;
  }
  backward_run_op_impl_time_vec_.clear();
}

void PynativeProfiler::SingleOpDeviceProfilingData() {
  if (!enable_profiler_flag || op_name_launch_time_vec_.empty()) {
    return;
  }
  static std::ofstream of_device("pynative_device_profiling_data.csv");
  of_device.setf(std::ios::fixed, std::ios::floatfield);
  of_device << "DeviceIndex" << ',' << "op_name" << ',' << "LaunchStartTime(s)" << ',' << "LaunchEndTime(s)"
            << std::endl;
  for (size_t i = 1; i <= op_name_launch_time_vec_.size(); ++i) {
    of_device << i << ',' << op_name_launch_time_vec_[i - 1].first << ','
              << op_name_launch_time_vec_[i - 1].second.first << ',' << op_name_launch_time_vec_[i - 1].second.second
              << std::endl;
  }
  op_name_launch_time_vec_.clear();
}
}  // namespace device
}  // namespace mindspore
