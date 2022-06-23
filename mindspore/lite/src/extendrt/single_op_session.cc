/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "src/extendrt/single_op_session.h"

#include "plugin/factory/ms_factory.h"
#include "kernel/common_utils.h"
#include "plugin/device/cpu/kernel/cpu_kernel_mod.h"
#include "src/extendrt/utils/kernel_build_utils.h"

namespace mindspore {
Status SingleOpInferSession::Init(const std::shared_ptr<Context> context) {
  MS_LOG(INFO) << "SingleOpInferSession::Init";
  session_basic_ = std::make_shared<session::SessionBasic>();
  return kSuccess;
}
Status SingleOpInferSession::CompileGraph(FuncGraphPtr graph) {
  MS_LOG(INFO) << "SingleOpInferSession::CompileGraph";
  std::vector<KernelGraphPtr> all_out_graph;
  kernel_graph_ = session_basic_->ConstructKernelGraph(graph, &all_out_graph, mindspore::device::DeviceType::kCPU);
  MS_EXCEPTION_IF_NULL(kernel_graph_);

  auto &nodes = kernel_graph_->nodes();
  for (const auto &node : nodes) {
    std::string node_name = common::AnfAlgo::GetCNodeName(node);
    MS_LOG(INFO) << "SingleOpInferSession::Nodes " << node_name;
  }

  auto &kernel_nodes = kernel_graph_->execution_order();
  for (const auto &kernel_node : kernel_nodes) {
    mindspore::infer::SetKernelInfo(kernel_node);
    std::string kernel_name = common::AnfAlgo::GetCNodeName(kernel_node);
    std::shared_ptr<kernel::CpuKernelMod> cpu_kernel_mod =
      kernel::Factory<kernel::CpuKernelMod>::Instance().Create(kernel_name);
    MS_LOG(INFO) << "SingleOpInferSession::Kernels " << kernel_name;
    auto args = kernel::AbstractArgsFromCNode(kernel_node);
    auto ret = cpu_kernel_mod->Init(args.op, args.inputs, args.outputs);
    MS_LOG(INFO) << "SingleOpInferSession::Kernels ret " << ret;
    // if (!ret) {
    //   MS_LOG(EXCEPTION) << "kernel init failed " << kernel_name;
    // }
    // if (cpu_kernel_mod->Resize(args.op, args.inputs, args.outputs, kernel::GetKernelDepends(kernel_node)) ==
    //     kernel::KRET_RESIZE_FAILED) {
    //   MS_LOG(EXCEPTION) << "CPU kernel op [" << kernel_node->fullname_with_scope() << "] Resize failed.";
    // }
    AnfAlgo::SetKernelMod(cpu_kernel_mod, kernel_node.get());
  }

  session_basic_->GetModelInputsInfo(kernel_graph_->graph_id(), &inputs_, &input_names_);
  session_basic_->GetModelOutputsInfo(kernel_graph_->graph_id(), &outputs_, &output_names_);

  return kSuccess;
}

Status SingleOpInferSession::RunGraph() { return kSuccess; }
Status SingleOpInferSession::RunGraph(const std::vector<tensor::TensorPtr> inputs,
                                      std::vector<tensor::TensorPtr> *outputs) {
  MS_LOG(INFO) << "SingleOpInferSession::RunGraph with input and outpus";
  MS_EXCEPTION_IF_NULL(kernel_graph_);
  auto &kernel_nodes = kernel_graph_->execution_order();
  for (const auto &kernel_node : kernel_nodes) {
    std::string kernel_name = common::AnfAlgo::GetCNodeName(kernel_node);
    MS_LOG(INFO) << "SingleOpInferSession::RunGraph " << kernel_name;
    auto kernel_mod = AnfAlgo::GetKernelMod(kernel_node);
    MS_EXCEPTION_IF_NULL(kernel_mod);
    std::vector<kernel::AddressPtr> kernel_inputs;
    size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
    for (size_t i = 0; i < input_num; ++i) {
      auto device_address = AnfAlgo::GetPrevNodeMutableOutputAddr(kernel_node, i).get();
      MS_EXCEPTION_IF_NULL(device_address);
      //   AddRuntimeAddress(device_address, inputs);
      kernel::AddressPtr input = std::make_shared<kernel::Address>();
      MS_EXCEPTION_IF_NULL(input);
      if (device_address->ptr_ == nullptr) {
        device_address->ptr_ = malloc(device_address->size_);
      }
      MS_EXCEPTION_IF_NULL(device_address->ptr_);
      input->addr = device_address->ptr_;
      input->size = device_address->size_;
      kernel_inputs.push_back(input);
    }
    std::vector<kernel::AddressPtr> kernel_outputs;
    size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
    for (size_t i = 0; i < output_num; ++i) {
      auto device_address = AnfAlgo::GetMutableOutputAddr(kernel_node, i).get();
      MS_EXCEPTION_IF_NULL(device_address);
      // AddRuntimeAddress(device_address, outputs);
      kernel::AddressPtr output = std::make_shared<kernel::Address>();
      MS_EXCEPTION_IF_NULL(output);
      if (device_address->ptr_ == nullptr) {
        device_address->ptr_ = malloc(device_address->size_);
      }
      MS_EXCEPTION_IF_NULL(device_address->ptr_);
      output->addr = device_address->ptr_;
      output->size = device_address->size_;
      kernel_outputs.push_back(output);
    }
    std::vector<kernel::AddressPtr> kernel_workspaces;
    for (size_t i = 0; i < kernel_mod->GetWorkspaceSizeList().size(); ++i) {
      auto device_address = AnfAlgo::GetWorkspaceAddr(kernel_node, i);
      MS_EXCEPTION_IF_NULL(device_address);
      // AddRuntimeAddress(device_address, outputs);
      kernel::AddressPtr workspace = std::make_shared<kernel::Address>();
      MS_EXCEPTION_IF_NULL(workspace);
      if (device_address->ptr_ == nullptr) {
        device_address->ptr_ = malloc(device_address->size_);
      }
      MS_EXCEPTION_IF_NULL(device_address->ptr_);
      workspace->addr = device_address->ptr_;
      workspace->size = device_address->size_;
      kernel_workspaces.push_back(workspace);
    }
    bool ret = true;
    try {
      ret = kernel_mod->Launch(kernel_inputs, kernel_workspaces, kernel_outputs, 0);
    } catch (std::exception &e) {
      MS_LOG(EXCEPTION) << e.what();
    }
    if (!ret) {
      MS_LOG(EXCEPTION) << "Launch kernel failed.";
    }
  }
  return kSuccess;
}
Status SingleOpInferSession::Resize(const std::vector<tensor::TensorPtr> &inputs,
                                    const std::vector<std::vector<int64_t>> &dims) {
  return kSuccess;
}
std::vector<tensor::TensorPtr> SingleOpInferSession::GetOutputs() { return outputs_; }
std::vector<tensor::TensorPtr> SingleOpInferSession::GetInputs() { return inputs_; }
std::vector<std::string> SingleOpInferSession::GetOutputNames() { return output_names_; }
std::vector<std::string> SingleOpInferSession::GetInputNames() { return input_names_; }
tensor::TensorPtr SingleOpInferSession::GetOutputByTensorName(const std::string &tensorName) { return nullptr; }
tensor::TensorPtr SingleOpInferSession::GetInputByTensorName(const std::string &name) { return nullptr; }
}  // namespace mindspore
