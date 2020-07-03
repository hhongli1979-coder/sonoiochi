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
#include "pipeline/static_analysis/abstract_base.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore {
namespace session {
std::map<std::string, CNodePtr> register_node;
static std::vector<int> GetAnfNodeOutDims(const AnfNodePtr &anfNodePtr) {
  auto nodeAbstract = anfNodePtr->abstract();
  if (nodeAbstract != nullptr) {
    auto type = nodeAbstract->GetTypeTrack()->type_id();
    auto shape = nodeAbstract->GetShapeTrack();
    if (!shape->isa<abstract::Shape>()) {
      MS_LOG(EXCEPTION) << "Not a Shape";
      return {};
    }
    auto dims = dyn_cast<abstract::Shape>(shape)->shape();
    return dims;
  } else {
    MS_LOG(WARNING) << "abstract is nullptr, return empty dims";
    return {};
  }
}

static TypeId GetAnfNodeOutTypeId(const AnfNodePtr &anfNodePtr) {
  auto nodeAbstract = anfNodePtr->abstract();
  if (nodeAbstract != nullptr) {
    return nodeAbstract->GetTypeTrack()->type_id();
  } else {
    MS_LOG(WARNING) << "abstract is nullptr, return kTypeUnknown";
    return TypeId::kTypeUnknown;
  }
}

int TrainSession::BuildKernelInputAndOutputFromFuncGraph(const KernelGraphPtr &kernel_graph) {
  auto return_node = kernel_graph->get_return();
  auto node_list = TopoSort(return_node);
  for (auto &node : node_list) {
    KernelRelation kernel_relation;
    std::vector<tensor::Tensor> node_inputs;
    if (!node->isa<CNode>()) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    kernel_relation.node_full_name = cnode->fullname_with_scope();
    kernel_relation.cnode = cnode;
    tensor::Tensor *out_tensor = new tensor::Tensor(GetAnfNodeOutTypeId(cnode), GetAnfNodeOutDims(cnode), false);
    kernel_relation.output_tensor.push_back(out_tensor);
    tensor::Tensor *tensor_ptr = nullptr;
    for (size_t index = 1; index < cnode->inputs().size(); ++index) {
      if (cnode->input(index)->isa<CNode>()) {
        auto input_cnode = cnode->input(index)->cast<CNodePtr>();
        tensor_ptr = new tensor::Tensor(GetAnfNodeOutTypeId(input_cnode), GetAnfNodeOutDims(input_cnode), false);
      } else if (cnode->input(index)->isa<Parameter>()) {
        auto input_parameter = cnode->input(index)->cast<ParameterPtr>();
        auto para = input_parameter->default_param();
        auto param_value = std::dynamic_pointer_cast<ParamValueLite>(para);
        auto dims = param_value->tensor_shape();
        tensor_ptr = new tensor::Tensor(param_value->tensor_type(), dims, true);
        if (param_value->tensor_size() != 0) {
          tensor_ptr->SetData(param_value->tensor_addr());
        }
      } else if (cnode->input(index)->isa<ValueNode>()) {
        auto input_valuenode = cnode->input(index)->cast<ValueNodePtr>();
        tensor_ptr =
          new tensor::Tensor(GetAnfNodeOutTypeId(input_valuenode), GetAnfNodeOutDims(input_valuenode), false);
        // todo
      } else {
        MS_ASSERT(false);
      }
      kernel_relation.input_tensor.push_back(tensor_ptr);
    }
    kernel_relation_infos_[cnode->fullname_with_scope()] = kernel_relation;
  }
  return 0;
}

GraphId TrainSession::CompileGraph(const AnfNodePtrList &lst, const AnfNodePtrList &outputs) {
  auto graph_id = graph_sum_;
  auto graph = ConstructKernelGraph(lst, outputs);
  MS_EXCEPTION_IF_NULL(graph);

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
  auto in_nodes = kernel_graph->inputs();
  auto execution_order = kernel_graph->execution_order();
  Reorder(&execution_order);
  kernel_graph->set_execution_order(execution_order);

  // todo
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
  for (auto iter = kernel_relation_infos_.begin(); iter != kernel_relation_infos_.end(); ++iter) {
    std::string kernel_name = iter->first;
    KernelRelation anf_register = iter->second;
    MS_EXCEPTION_IF_NULL(anf_register.cnode);
    if (!IsPrimitiveCNode(anf_register.cnode, prim::kPrimConv2D)) {
      continue;
    }
    lite::Context context;
    context.deviceCtx.type = lite::DeviceType::DT_CPU;
    MS_LOG(ERROR) << "anf_register.input_tensor size： " << anf_register.input_tensor.size();
    MS_LOG(ERROR) << "anf_register.input_tensor size： " << anf_register.input_tensor[0]->shape();
    MS_LOG(ERROR) << "anf_register.input_tensor size： " << anf_register.input_tensor[1]->shape();
    auto *kernel = lite::OpFactory::GetInstance()->GetOp(anf_register.input_tensor, anf_register.output_tensor,
                                                         anf_register.cnode, &context);
    if (nullptr == kernel) {
      MS_LOG(ERROR) << "Create kernel return nullptr, name: " << kernel_name;
      return;
    }

    auto kernel_info = std::make_shared<device::KernelInfo>();
    std::shared_ptr<kernel::LiteKernelMod> kernel_mod(kernel);
    kernel_info->set_kernel_mod(kernel_mod);
    anf_register.cnode->set_kernel_info(kernel_info);
  }
}
}  // namespace session
}  // namespace mindspore
