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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_PYNATIVE_STREAM_MGR_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_PYNATIVE_STREAM_MGR_H_

#include "runtime/device/gpu/gpu_pynative_stream_mgr.h"

#include <map>
#include <string>
#include "mindspore/core/ir/anf.h"
#include "backend/session/kernel_graph.h"

namespace mindspore {
namespace device {
namespace gpu {
class GpuPyNativeStreamMgr {
 public:
  GpuPyNativeStreamMgr(const GpuPyNativeStreamMgr &) = delete;
  GpuPyNativeStreamMgr &operator=(const GpuPyNativeStreamMgr &) = delete;
  static GpuPyNativeStreamMgr &GetInstance();
  void AssignGpuPyNativeStream(const KernelGraphPtr &kernel_graph);
 private:
  GpuPyNativeStreamMgr() = default;
  ~GpuPyNativeStreamMgr() = default;

  std::map<std::string, void *> allreduce_stream_map_;
};
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_PYNATIVE_STREAM_MGR_H_
