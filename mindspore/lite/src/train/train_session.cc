/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include "mindspore/lite/src/train/train_session.h"
#include "mindspore/lite/src/op_factory.h"
#include "mindspore/lite/src/param_value_lite.h"
#include "common/utils.h"
#include "ir/anf.h"
#include "mindspore/lite/src/ir/tensor.h"
#include "kernel/kernel.h"
#include "common/utils.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore {
namespace session {
std::map<std::string, std::vector<tensor::Tensor *>> input_map;
std::map<std::string, std::vector<tensor::Tensor *>> output_map;

std::vector<CNodePtr> Conv2D_node;
int BuildKernelInputAndOutputFromFuncGraph(const KernelGraphPtr &kernel_graph) {
  auto return_node = kernel_graph->get_return();
  auto node_list = TopoSort(return_node);
  for (auto &node : node_list) {
    bool is_conv = false;
    std::vector<tensor::Tensor *> node_inputs;
    if (!node->isa<CNode>()) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (IsPrimitiveCNode(cnode, prim::kPrimConv2D)) {
      Conv2D_node.push_back(cnode);
      std::string node_name = cnode->fullname_with_scope();
      tensor::Tensor *tensor_ptr = nullptr;
      for (auto &input : cnode->inputs()) {
        if (!input->isa<Parameter>()) {
          continue;
        }
        auto input_parameter = input->cast<ParameterPtr>();
        auto para = input_parameter->default_param();
        auto param_value = std::dynamic_pointer_cast<ParamValueLite>(para);

        auto dims = param_value->tensor_shape();
        tensor_ptr = new tensor::Tensor(param_value->tensor_type(), dims, true);
        if (param_value->tensor_size() != 0) {
          tensor_ptr->SetData(param_value->tensor_addr());
        }
        node_inputs.push_back(tensor_ptr);
      }

      input_map[node_name] = node_inputs;
      tensor_ptr = new tensor::Tensor(cnode->Type(), {}, false);
      output_map[node_name].push_back(tensor_ptr);
      //      cnode
      //      is_conv = true;
    }
  }
  return 0;
}

// int SubGraph::GetGraphInputAndOutput(const KernelGraphPtr &kernel_graph,) {
//  std::vector<AnfNodePtr> inputs = kernel_graph->inputs();
//  for (auto &input : inputs) {
//    auto input_parameter = input->cast<ParameterPtr>();
//    tensor::TensorPtr tensor_ptr = std::make_shared<tensor::Tensor>(input_parameter->Type(),
//    input_parameter->Shape()); graphInTensors.push_back(tensor_ptr.get());
//  }
//  auto output_tensor = kernel_graph->output();
//  tensor::TensorPtr out_tensor_ptr = std::make_shared<tensor::Tensor>(output_tensor->Type(), output_tensor->Shape());
//  graphOutTensors.push_back(out_tensor_ptr.get());
//}

GraphId TrainSession::CompileGraph(const AnfNodePtrList &lst, const AnfNodePtrList &outputs) {
  auto graph_id = graph_sum_;
  auto graph = ConstructKernelGraph(lst, outputs);
  MS_EXCEPTION_IF_NULL(graph);
  //  GetGraphInputAndOutput(graph);
  // todo
  //  BuildKernelInputAndOutputFromFuncGraph(graph, input_map, output_map, conv_flag_map);
  BuildKernel(graph.get());
  MS_LOG(INFO) << "Assign kernel address";
  runtime_.AssignKernelAddress(graph.get());
  return graph_id;
}

GraphId TrainSession::CompileGraph(const char *model_buf, size_t size) { return 0; }

std::shared_ptr<KernelGraph> TrainSession::FooConstructKernelGraph(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto graph = NewKernelGraph();
  graph->set_return(func_graph->get_return());
  auto node_list = TopoSort(func_graph->get_return());
  std::vector<CNodePtr> cnode_order;
  for (const auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (node->isa<CNode>()) {
      auto cn_node = node->cast<CNodePtr>();
      cnode_order.push_back(cn_node);
    }
  }
  graph->set_execution_order(cnode_order);
  return graph;
}

GraphId TrainSession::CompileGraph(NotNull<FuncGraphPtr> func_graph) {
  MS_LOG(INFO) << "start";
  auto graph = FooConstructKernelGraph(func_graph);
  MS_EXCEPTION_IF_NULL(graph);
  //  MS_LOG(INFO) << "Set kernel info";
  //  SetKernelInfo(graph.get());

  BuildKernelInputAndOutputFromFuncGraph(graph);
  MS_LOG(INFO) << "Build kernel";
  BuildKernel(graph.get());
  //  runtime_.AssignKernelAddress(graph.get());

  // return the graph id to backend
  auto graph_id = graph->graph_id();
  graphs_[graph_id] = graph;
  MS_LOG(INFO) << "Compile graph " << graph_id << " success";
  return graph_id;
}
void TrainSession::RunGraph(const GraphId &graph_id, const std::vector<tensor::TensorPtr> &inputs,
                            std::vector<tensor::TensorPtr> *outputs) {
  auto &kernel_graph = graphs_[graph_id];
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_LOG(INFO) << "Bind input output address";
  //    auto in_nodes = kernel_graph->inputs();
  auto execution_order = kernel_graph->execution_order();
  Reorder(&execution_order);
  kernel_graph->set_execution_order(execution_order);

  // todo
  //    for (const auto &node : in_nodes) {
  auto liteKernelMod = dynamic_cast<kernel::LiteKernelMod *>(AnfAlgo::GetKernelMod(execution_order.at(0)));
  std::vector<tensor::Tensor *> input_tensor = liteKernelMod->GetInputs();
  for (size_t i = 0; i < input_tensor.size(); ++i) {
    if (input_tensor[i]->IsConst() && input_tensor[i]->Data() != nullptr) {
      continue;
    }
    input_tensor[i]->SetData(inputs[i]->Data());
  }

  std::vector<tensor::Tensor *> output_tensosr = liteKernelMod->GetOutputs();
  for (size_t i = 0; i < output_tensosr.size(); ++i) {
    tensor::TensorPtr out_tensor(output_tensosr[i]);
    outputs->push_back(out_tensor);
  }
  //    }
  MS_LOG(INFO) << "Run graph start";
  std::vector<kernel::LiteKernelMod *> kernels;
  for (auto &cnode : execution_order) {
    auto kernel_info = cnode->kernel_info();
    if (kernel_info == nullptr) {
      continue;
    }
    auto kernel = kernel_info->MutableKernelMod();
    if (kernel == nullptr) {
      continue;
    }
    kernels.emplace_back((kernel::LiteKernelMod *)kernel);
  }
  auto ret = lite::ExecuteKernels(kernels);
  if (0 == ret) {
    MS_LOG(INFO) << "Run graph success";
  } else {
    MS_LOG(INFO) << "Run graph failed: " << ret;
  }
}

void TrainSession::SetKernelInfo(const KernelGraph *kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto &kernel_nodes = kernel_graph->execution_order();
  for (const auto &kernel_node : kernel_nodes) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    for (size_t input_index = 0; input_index < input_num; ++input_index) {
      auto input_kernel_node = kernel_node->input(input_index + 1);
      MS_EXCEPTION_IF_NULL(input_kernel_node);
      if (!input_kernel_node->isa<Parameter>()) {
        continue;
      }
      auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
      MS_EXCEPTION_IF_NULL(builder);
      std::vector<std::string> output_formats = {kOpFormat_DEFAULT};
      builder->SetOutputsFormat(output_formats);
      std::vector<TypeId> output_types{kNumberTypeFloat32};
      builder->SetOutputsDeviceType(output_types);
      AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), input_kernel_node.get());
    }

    auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
    MS_EXCEPTION_IF_NULL(builder);
    std::vector<std::string> input_formats;
    std::vector<TypeId> input_types;
    std::vector<std::string> output_formats;
    std::vector<TypeId> output_types;

    for (size_t input_index = 0; input_index < input_num; ++input_index) {
      input_formats.emplace_back(kOpFormat_DEFAULT);
      input_types.emplace_back(kNumberTypeFloat32);
    }
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    for (size_t output_index = 0; output_index < output_num; ++output_index) {
      output_formats.emplace_back(kOpFormat_DEFAULT);
      output_types.emplace_back(kNumberTypeFloat32);
    }
    builder->SetInputsFormat(input_formats);
    builder->SetInputsDeviceType(input_types);
    builder->SetOutputsFormat(output_formats);
    builder->SetOutputsDeviceType(output_types);
    AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), kernel_node.get());
  }
}

void TrainSession::BuildKernel(const KernelGraph *kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  int cnode_list_conut = 0;
  for (auto iter = input_map.begin(); iter != input_map.end(); ++iter) {
    std::string kernel_name = iter->first;
    if (output_map.find(kernel_name) == output_map.end()) {
      MS_LOG(ERROR) << "Can't find " << kernel_name << " output tensor";
      return;
    }
    // todo
    lite::Context context;
    context.deviceCtx.type = lite::DeviceType::DT_CPU;
    auto *kernel = lite::OpFactory::GetInstance()->GetOp(iter->second, output_map[kernel_name],
                                                         Conv2D_node[cnode_list_conut], &context);
    if (nullptr == kernel) {
      MS_LOG(ERROR) << "Create kernel return nullptr, name: " << kernel_name;
      return;
    }
    auto convNode = Conv2D_node[cnode_list_conut++];
    auto kernel_info = std::make_shared<device::KernelInfo>();
    std::shared_ptr<kernel::LiteKernelMod> kernel_mod(kernel);
    kernel_info->set_kernel_mod(kernel_mod);
    convNode->set_kernel_info(kernel_info);
  }
}
}  // namespace session
}  // namespace mindspore
