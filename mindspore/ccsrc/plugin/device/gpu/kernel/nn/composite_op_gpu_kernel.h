/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_COMPOSITE_OP_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_COMPOSITE_OP_GPU_KERNEL_H_

#include <string>
#include <vector>
#include <map>
#include <utility>
#include <cstdlib>

#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace kernel {
const std::unordered_set<std::string> copy_data_to_host_map = {"TensorCopySlices"};
const std::unordered_set<std::string> copy_data_to_device_map = {};
enum class MetaOpDataSource { Input = 0, Output, Workspace };
struct MetaOpDataFlow {
  MetaOpDataFlow(MetaOpDataSource s) : source(s) {}
  MetaOpDataFlow(MetaOpDataSource s, KernelTensorPtr p) : source(s), tensor_ptr(p) {}
  MetaOpDataFlow(MetaOpDataSource s, size_t i) : source(s), index(i) {}
  MetaOpDataFlow(MetaOpDataSource s, size_t i, KernelTensorPtr p) : source(s), index(i), tensor_ptr(p) {}
  MetaOpDataSource source;
  size_t index{0};
  KernelTensorPtr tensor_ptr{nullptr};
};
using MetaOpDataFlowPtr = std::shared_ptr<MetaOpDataFlow>;
struct MetaKernelModInfo {
  std::shared_ptr<kernel::NativeGpuKernelMod> kernel_mod_ptr{nullptr};
  // For MetaOp's Init/Resize
  BaseOperatorPtr base_operator{nullptr};
  std::vector<KernelTensorPtr> inputs;
  std::vector<KernelTensorPtr> outputs;

  // For unregistered kernel's CreateKernelMod
  std::vector<std::string> input_format;
  std::vector<TypeId> inputs_device_type;
  std::vector<std::string> output_format;
  std::vector<TypeId> outputs_device_type;

  // For MetaOp's Launch
  std::vector<MetaOpDataFlowPtr> in_data_flow;
  std::vector<MetaOpDataFlowPtr> out_data_flow;
  std::vector<size_t> wksp_data_flow;  // that is always from workspace, only need index here

  void ReloadInputTensorPtr() {
    inputs.clear();
    for (auto flow : in_data_flow) {
      inputs.push_back(flow->tensor_ptr);
    }
  }

  void ReloadOutputTensorPtr() {
    outputs.clear();
    for (auto flow : out_data_flow) {
      outputs.push_back(flow->tensor_ptr);
    }
  }

  std::string Name() {
    if (!base_operator || !base_operator->GetPrim()) {
      return "Null";
    }
    return base_operator->GetPrim()->name();
  }

  void Dump() {
    MS_LOG(DEBUG) << "Dump MetaKernelModInfo: " << Name();
    MS_LOG(DEBUG) << "  kernel_mod_ptr " << kernel_mod_ptr;
    MS_LOG(DEBUG) << "  base_operator " << base_operator;
    MS_LOG(DEBUG) << "  inputs size " << inputs.size();
    for (auto elem : inputs) {
      MS_LOG(DEBUG) << "    " << elem;
    }
    MS_LOG(DEBUG) << "  outputs size " << outputs.size();
    for (auto elem : outputs) {
      MS_LOG(DEBUG) << "    " << elem;
    }
  }
};

using MetaKernelModInfoPtr = std::shared_ptr<MetaKernelModInfo>;
using KernelModList = std::vector<MetaKernelModInfoPtr>;

class CompositeOpGpuKernelMod : public NativeGpuKernelMod {
 public:
  CompositeOpGpuKernelMod() { ResetResource(); }
  explicit CompositeOpGpuKernelMod(const std::string kernel_name) : kernel_name_(kernel_name) { ResetResource(); }
  ~CompositeOpGpuKernelMod() override { DestroyResource(); }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
    stream_ptr_ = stream_ptr;

    auto GetAddr = [&inputs, &workspace, &outputs](const MetaOpDataFlowPtr &dfp) -> AddressPtr {
      switch (dfp->source) {
        case MetaOpDataSource::Input:
          MS_EXCEPTION_IF_CHECK_FAIL(dfp->index < inputs.size(), "Get MetaOpData from input fail, index invalid.");
          return inputs[dfp->index];
        case MetaOpDataSource::Output:
          MS_EXCEPTION_IF_CHECK_FAIL(dfp->index < outputs.size(), "Get MetaOpData from outputs fail, index invalid.");
          return outputs[dfp->index];
        case MetaOpDataSource::Workspace:
          MS_EXCEPTION_IF_CHECK_FAIL(dfp->index < workspace.size(),
                                     "Get MetaOpData from workspace fail, index invalid.");
          return workspace[dfp->index];
        default:
          MS_LOG(EXCEPTION) << "Unknown data flow source " << dfp->source;
      }
    };
    for (auto info : kernel_mod_list_) {
      MS_LOG(ERROR) << "[COMP] Launch kernel " << info->Name();
      std::vector<AddressPtr> kernel_input_addr;
      std::vector<AddressPtr> kernel_output_addr;
      std::vector<AddressPtr> kernel_wksp_addr;
      (void)std::transform(info->in_data_flow.cbegin(), info->in_data_flow.cend(),
                           std::back_inserter(kernel_input_addr),
                           [&GetAddr](const MetaOpDataFlowPtr &df) { return GetAddr(df); });

      (void)std::transform(info->out_data_flow.cbegin(), info->out_data_flow.cend(),
                           std::back_inserter(kernel_output_addr),
                           [&GetAddr](const MetaOpDataFlowPtr &df) { return GetAddr(df); });

      (void)std::transform(info->wksp_data_flow.cbegin(), info->wksp_data_flow.cend(),
                           std::back_inserter(kernel_wksp_addr), [&workspace](size_t idx) { return workspace[idx]; });

      auto res = info->kernel_mod_ptr->Launch(kernel_input_addr, kernel_wksp_addr, kernel_output_addr, stream_ptr_);
      if (!res) {
        MS_LOG(ERROR) << "Launch meta kernel fail " << info->Name();
        return res;
      }
    }
    return true;
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  std::vector<KernelAttr> GetOpSupport() override;

 private:
  void BuildKernelModList(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                          const std::vector<KernelTensorPtr> &outputs);
  void PackInput(const AnfNodePtr &kernel_in, const MetaKernelModInfoPtr &kernel_mod_info, bool is_registered);
  void PackOutput(const CNodePtr &kernel, const MetaKernelModInfoPtr &kernel_mod_info, bool is_registered);

  void ResetResource() noexcept;

  // utils
  AnfNodePtrList GetTopoSortKernels(const FuncGraphPtr &fw_graph);

  string kernel_name_;
  void *stream_ptr_{nullptr};
  void *cuda_stream_{nullptr};
  KernelModList kernel_mod_list_;

  std::unordered_map<AnfNodePtr, MetaOpDataFlowPtr> dataflow_map;
  bool output_to_wksp{false};
  bool copy_data_{false};
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_COMPOSITE_OP_GPU_KERNEL_H_
