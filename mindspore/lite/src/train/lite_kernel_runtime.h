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
namespace mindspore::lite {
class LiteInferKernelRuntime : public device::KernelRuntime {
 public:
  LiteInferKernelRuntime() = default;
  ~LiteInferKernelRuntime() override = default;

  bool Init() override { return true; }

  bool Run(session::KernelGraph *graph) override {
    MS_EXCEPTION_IF_NULL(graph);
    std::vector<kernel::LiteKernel *> kernels;
    auto nodes = graph->execution_order();
    for (const auto &node : nodes) {
      auto liteKernel = dynamic_cast<kernel::LiteKernel *>(AnfAlgo::GetKernelMod(node));
      if (liteKernel == nullptr) {
        continue;
      }
      kernels.emplace_back(liteKernel);
    }
    auto ret = ExecuteKernels(kernels);
    return 0 == ret;
  }

  void AssignKernelAddress(session::KernelGraph *graph){};

  std::vector<CNodePtr> GetGraphInputs(std::vector<CNodePtr> execution_order) {
    std::vector<CNodePtr> graph_inputs;
    for (const auto &cnode : execution_order) {
      bool is_graph_inputs = true;
      for (const auto &input : cnode->inputs()) {
        if (input->isa<CNode>()) {
          is_graph_inputs = false;
          break;
        }
      }
      if (is_graph_inputs) {
        graph_inputs.emplace_back(cnode);
      }
    }
    return graph_inputs;
  }

  void BindInputOutput(const session::KernelGraph *graph, const std::vector<tensor::TensorPtr> &inputs,
                       VectorRef *outputs) {
    MS_EXCEPTION_IF_NULL(graph);
    auto execution_order = graph->execution_order();
    auto graph_inputs = GetGraphInputs(execution_order);
    int input_count = 0;
    for (const auto &graph_input : graph_inputs) {
      auto liteKernel = dynamic_cast<kernel::LiteKernel *>(AnfAlgo::GetKernelMod(graph_input));
      for (auto input_tensor : liteKernel->GetInputs()) {
        if (input_tensor->IsConst() && input_tensor->Data() != nullptr) {
          continue;
        }
        input_tensor->SetData(inputs[input_count]->Data());
        input_count++;
      }
    }

    auto return_node = graph->get_return();
    for (const auto &return_input : return_node->inputs()) {
      if (return_input->isa<CNode>()) {
        auto liteKernel = dynamic_cast<kernel::LiteKernel *>(AnfAlgo::GetKernelMod(return_input));
        auto output_tensors = liteKernel->GetOutputs();
        for (auto output_tensor : output_tensors) {
          tensor::TensorPtr output_tensor_ptr(output_tensor);
          outputs->push_back(output_tensor_ptr);
        }
      }
    }
  };

 protected:
  bool SyncStream() override { return true; };
  device::DeviceAddressPtr CreateDeviceAddress(void *device_ptr, size_t device_size, const string &format,
                                               TypeId type_id) override {
    return nullptr;
  };
};

}  // namespace mindspore::lite

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_CPU_KERNEL_RUNTIME_H_
