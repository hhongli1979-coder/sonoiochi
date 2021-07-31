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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_PYNATIVE_PROFILING_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_PYNATIVE_PROFILING_H_

#include <memory>
#include "runtime/device/pynative_profiling.h"

namespace mindspore {
namespace device {
namespace gpu {
class GpuPynativeProfiler : public PynativeProfiler {
 public:
  static std::shared_ptr<GpuPynativeProfiler> &GetInstance() {
    MS_EXCEPTION_IF_NULL(gpu_pynative_profiler_);
    return gpu_pynative_profiler_;
  }
  GpuPynativeProfiler() = default;
  ~GpuPynativeProfiler() = default;
  GpuPynativeProfiler(const GpuPynativeProfiler &) = delete;
  GpuPynativeProfiler &operator=(const GpuPynativeProfiler &) = delete;

  void LaunchKernelWithPreEvent(void *stream);
  void LaunchKernelWithPostEvent(const CNodePtr &kernel, void *stream);

 private:
  static std::shared_ptr<GpuPynativeProfiler> gpu_pynative_profiler_;
  float cost_time = 0;
  void *start = nullptr;
  void *end = nullptr;
};
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_PYNATIVE_PROFILING_H_
