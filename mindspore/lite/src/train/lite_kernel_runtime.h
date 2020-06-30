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

#ifndef MINDSPORE_CCSRC_DEVICE_LITE_KERNEL_RUNTIME_H_
#define MINDSPORE_CCSRC_DEVICE_LITE_KERNEL_RUNTIME_H_

#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include "src/allocator.h"
#include "src/executor.h"
#include "device/kernel_runtime.h"
#include "device/device_address.h"
#include "src/lite_kernel.h"
#include "session/kernel_graph.h"
namespace mindspore::lite::cpu {
class LiteInferKernelRuntime : public device::KernelRuntime {
 public:
  LiteInferKernelRuntime() = default;
  ~LiteInferKernelRuntime() override = default;

  bool Init() override { return true; }
  bool Run(session::KernelGraph *graph) override {
    std::vector<kernel::LiteKernelMod *> kernels;
    auto nodes = kernel_graph->execution_order();
    for (const auto &node : nodes) {
      auto liteKernelMod = dynamic_cast<kernel::LiteKernelMod *>(AnfAlgo::GetKernelMod(node));
      kernels.emplace_back(liteKernelMod);
    }
    //    auto ret = ExecuteKernel(kernels);
    //    return ret;
    return false;
  }
  void AssignKernelAddress(session::KernelGraph *graph){};
  void BindInputOutput(const session::KernelGraph *graph, const std::vector<tensor::TensorPtr> &inputs,
                       VectorRef *outputs){};

 protected:
  bool SyncStream() override { return true; };
  device::DeviceAddressPtr CreateDeviceAddress(void *device_ptr, size_t device_size, const string &format,
                                       TypeId type_id) override {
    return nullptr;
  };

 private:
  //  minnie::Allocator *mem_allocator;
  std::vector<Tensor *> all_tensors;
  KernelGraphPtr kernel_graph;
};

}  // namespace mindspore::lite::cpu

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_CPU_KERNEL_RUNTIME_H_
