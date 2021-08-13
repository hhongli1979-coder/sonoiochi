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

#include "runtime/device/gpu/gpu_pynative_profiling.h"
#include <memory>
#include <utility>
#include <string>
#include "runtime/device/gpu/cuda_driver.h"
#include "runtime/device/gpu/gpu_common.h"
#include "runtime/hardware/gpu/gpu_device_context.h"
#include "runtime/hardware/device_context.h"

namespace mindspore {
namespace device {
namespace gpu {
std::shared_ptr<GpuPynativeProfiler> GpuPynativeProfiler::gpu_pynative_profiler_ =
  std::make_shared<GpuPynativeProfiler>();
void GpuPynativeProfiler::LaunchKernelWithPreEvent(void *stream) {
  MS_EXCEPTION_IF_NULL(stream);
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::CreateEvent(&start), "Failed to create event.");
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::CreateEvent(&end), "Failed to create event.");
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::RecordEvent(start, stream), "Failed to record event to stream.");
}

void GpuPynativeProfiler::LaunchKernelWithPostEvent(const CNodePtr &kernel, void *stream) {
  MS_EXCEPTION_IF_NULL(stream);
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::RecordEvent(end, stream), "Failed to record event to stream.");
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::SyncEvent(start), "Failed to sync event.");
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::SyncEvent(end), "Failed to sync event.");
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::ElapsedTime(&cost_time, start, end), "Failed to record elapsed time.");
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::DestroyEvent(start), "Failed to destroy event.");
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::DestroyEvent(end), "Failed to destroy event.");
  // post profiling info process
  std::string op_name = kernel->fullname_with_scope();
  op_name_launch_cost_time_vec_.push_back(std::make_pair(op_name, cost_time));
  auto key = PynativeProfiler::GetRealOpName(op_name);
  single_op_total_launch_cost_time_map_[key] += cost_time;
  ++total_kernel_num_total_launch_cost_time_.first;
  total_kernel_num_total_launch_cost_time_.second += cost_time;
  // clear value
  cost_time = 0;
  start = nullptr;
  end = nullptr;
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
