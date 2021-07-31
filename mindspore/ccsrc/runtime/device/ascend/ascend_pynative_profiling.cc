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

#include "runtime/device/ascend/ascend_pynative_profiling.h"
#include <memory>
#include <utility>
#include <string>
#include "utils/ms_context.h"
#include "runtime/device/ascend/ascend_driver.h"
#include "runtime/device/kernel_runtime_manager.h"

namespace mindspore::device::ascend {
std::shared_ptr<AscendPynativeProfiler> AscendPynativeProfiler::ascend_pynative_profiler_ =
  std::make_shared<AscendPynativeProfiler>();
bool AscendPynativeProfiler::LaunchKernelWithProfiling(session::KernelGraph *const graph, void *stream) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(stream);
  float cost_time = 0;
  AscendDeviceEvent start = nullptr;
  AscendDeviceEvent end = nullptr;
  AscendDriver::CreateEvent(&start);
  AscendDriver::CreateEvent(&end);
  AscendDriver::RecordEvent(start, stream);
  auto runtime_instance = device::KernelRuntimeManager::Instance().GetCurrentKernelRuntime();
  MS_EXCEPTION_IF_NULL(runtime_instance);
  bool ret = runtime_instance->LaunchKernel(graph);
  AscendDriver::RecordEvent(end, stream);
  AscendDriver::SyncEvent(start);
  AscendDriver::SyncEvent(end);
  AscendDriver::ElapsedTime(&cost_time, start, end);
  AscendDriver::DestroyEvent(start);
  AscendDriver::DestroyEvent(end);
  std::string op_name = graph->execution_order()[0]->fullname_with_scope();
  op_name_launch_cost_time_vec_.push_back(std::make_pair(op_name, cost_time));
  auto key = PynativeProfiler::GetRealOpName(op_name);
  single_op_total_launch_cost_time_map_[key] += cost_time;
  ++total_kernel_num_total_launch_cost_time_.first;
  total_kernel_num_total_launch_cost_time_.second += cost_time;
  if (!ret) {
    MS_LOG(EXCEPTION) << "Launch kernel failed, kernel name is : " << op_name;
  }
  return ret;
}
}  // namespace mindspore::device::ascend
