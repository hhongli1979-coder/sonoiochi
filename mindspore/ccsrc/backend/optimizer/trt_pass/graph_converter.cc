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

#include "backend/optimizer/trt_pass/graph_converter.h"

#include <memory>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <utility>
#include <string>
#include "utils/ms_context.h"
#include "backend/optimizer/trt_pass/trt_converter_context.h"
#include "utils/singleton.h"
#include "runtime/device/gpu/cuda_driver.h"
#include "runtime/device/gpu/trt_loader.h"

namespace mindspore {
namespace opt {
namespace {
void CopyGraphOutputTypeAndShape(const std::vector<session::KernelWithIndex> &graph_outputs, CNodePtr trt_node) {
  std::vector<TypeId> types;
  std::vector<std::vector<size_t>> shapes;
  for (const auto &item : graph_outputs) {
    types.push_back(AnfAlgo::GetOutputInferDataType(item.first, item.second));
    shapes.push_back(AnfAlgo::GetOutputInferShape(item.first, item.second));
  }

  AnfAlgo::SetOutputInferTypeAndShape(types, shapes, trt_node.get());
  return;
}

CNodePtr NewTrtNode(const FuncGraphPtr &graph, const std::string &model_data, const AnfNodePtrList &graph_inputs,
                    const std::vector<session::KernelWithIndex> &graph_outputs) {
  // Create TrtNode which hold serialzed data.
  auto prim = std::make_shared<Primitive>("TrtNode");
  MS_EXCEPTION_IF_NULL(prim);
  std::vector<AnfNodePtr> inputs = {NewValueNode(prim)};
  std::copy(graph_inputs.begin(), graph_inputs.end(), std::back_inserter(inputs));
  prim->AddAttr("serialize_model", MakeValue(model_data));
  auto trt_node = graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(trt_node);

  // Update output shape and type
  CopyGraphOutputTypeAndShape(graph_outputs, trt_node);
  return trt_node;
}
}  // namespace

AnfNodePtrList GraphConverter::GetUsefulArguments(const AnfNodePtrList &arguments, const AnfNodePtrList &parameters,
                                                const AnfNodePtrList &useful_parameters) {
  // Present map between formal parameter and actual argument.
  std::unordered_map<AnfNodePtr, AnfNodePtr> args_map;
  for (size_t i = 0; i < parameters.size(); i++) {
    args_map.insert(std::make_pair(parameters[i], arguments[i]));
  }

  AnfNodePtrList useful_arguments;
  for (size_t j = 0; j < useful_parameters.size(); j++) {
    auto iter = args_map.find(useful_parameters[j]);
    if (iter == args_map.end() || iter->second == nullptr) {
      MS_LOG(EXCEPTION) << "Argument not found. Arg: " << useful_parameters[j]->DebugString();
    }
    useful_arguments.push_back(iter->second);
  }

  return useful_arguments;
}

CNodePtr GraphConverter::BuildTrtNode(const FuncGraphPtr &root_graph, const FuncGraphPtr &sub_graph,
                                      const AnfNodePtrList &arguments) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_EXCEPTION_IF_NULL(sub_graph);
  auto converter = std::make_shared<TrtConverterContext>(sub_graph);
  bool ret = converter->Init();
  if (!ret) {
    MS_LOG(WARNING) << "Graph convert init failed.";
    return nullptr;
  }

  ret = converter->Parser();
  if (!ret) {
    MS_LOG(WARNING) << "Graph converter parse failed.";
    return nullptr;
  }

  std::string model_data;
  ret = converter->Serialize(&model_data);
  if (!ret) {
    MS_LOG(WARNING) << "Graph converte serialize failed.";
    return nullptr;
  }

  // Get actual arguments by useful formal parameters
  const AnfNodePtrList &parameters = sub_graph->parameters();
  const AnfNodePtrList &useful_parameters = converter->GetGraphInputs();
  const AnfNodePtrList &useful_arguments = GetUsefulArguments(arguments, parameters, useful_parameters);

  const std::vector<session::KernelWithIndex> &outputs = converter->GetGraphOutputs();
  return NewTrtNode(root_graph, model_data, useful_arguments, outputs);
}

void GraphConverter::RemoveParameterWithoutUser(const FuncGraphPtr &graph) {
  std::vector<AnfNodePtr> graph_inputs;

  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(graph);
  MS_EXCEPTION_IF_NULL(kernel_graph);
  const AnfNodePtrList &inputs = kernel_graph->inputs();
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &input = inputs[i];

    // Keep inputs of graph.
    if (!input->isa<Parameter>() || !AnfAlgo::IsParameterWeight(input->cast<ParameterPtr>())) {
      graph_inputs.push_back(input);
      continue;
    }

    // Remove useless parameters of graph.
    FuncGraphManagerPtr manager = graph->manager();
    MS_EXCEPTION_IF_NULL(manager);
    const NodeUsersMap &users = manager->node_users();
    const auto &iter = users.find(input);
    if (iter != users.end() && !iter->second.empty()) {
      graph_inputs.push_back(input);
    }
    MS_LOG(INFO) << "Useless input: " << input->DebugString();
  }

  MS_LOG(INFO) << "Graph total inputs num: " << graph_inputs.size();
  kernel_graph->SetGraphInputs(graph_inputs);
  kernel_graph->set_parameters(graph_inputs);
}

bool GraphConverter::ReplaceSubgraphWithTrtNode(const FuncGraphPtr &root, const Subgraph &sub_graph_info) {
  FuncGraphPtr sub_graph;
  AnfNodePtrList args;
  AnfNodePtrList outputs;
  std::tie(sub_graph, args, outputs) = sub_graph_info;

  const CNodePtr &trt_node = BuildTrtNode(root, sub_graph, args);
  if (trt_node == nullptr) {
    MS_LOG(WARNING) << "Convert to Tensor-RT network failed.";
    return false;
  }

  auto manager = root->manager();
  MS_EXCEPTION_IF_NULL(manager);
  if (outputs.size() == 1) {
    manager->Replace(outputs[0], trt_node);
    return true;
  }

  for (size_t out_idx = 0; out_idx < outputs.size(); out_idx++) {
    std::vector<AnfNodePtr> fn_inputs;
    fn_inputs.push_back(NewValueNode(prim::kPrimTupleGetItem));
    fn_inputs.push_back(trt_node);
    fn_inputs.push_back(NewValueNode(MakeValue(SizeToLong(out_idx))));
    const CNodePtr &new_out = root->NewCNode(fn_inputs);
    new_out->set_abstract(outputs[out_idx]->abstract());
    manager->Replace(outputs[out_idx], new_out);
  }
  return true;
}

bool GraphConverter::Run(const FuncGraphPtr &fg) {
  MS_EXCEPTION_IF_NULL(fg);

  const auto &context = MsContext::GetInstance();
  if (!context->get_param<bool>(MS_CTX_ENABLE_INFER_OPT)) {
    return false;
  }

  // Set device id before invoke trt api as cudaSetDevice is thread level config.
  const auto &device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  bool ret = device::gpu::CudaDriver::SetDevice(UintToInt(device_id));
  if (!ret) {
    MS_LOG(ERROR) << "Failed to set device id:" << device_id;
    return false;
  }

  const auto &trt_loader = Singleton<device::gpu::TrtLoader>::Instance();
  if (!trt_loader.nvinfer_loaded()) {
    MS_LOG(WARNING) << "Load Tensor-RT so failed. Inference with native backend.";
    return false;
  }

  try {
    auto graph_partition = std::make_shared<GraphPartition>();
    const std::map<std::string, AnfNodePtrList> &segments = graph_partition->Partition(fg);
    for (const auto &segment : segments) {
      const Subgraph &sub_graph = graph_partition->CreateNewGraph(segment.second);
      bool ret = ReplaceSubgraphWithTrtNode(fg, sub_graph);
      if (!ret) {
        MS_LOG(WARNING) << "Failed replace sub graph with TrtNode.";
        continue;
      }
      RemoveParameterWithoutUser(fg);
    }
  } catch (const std::exception &e) {
    MS_LOG(WARNING) << "Convert to Tensor-RT network failed.";
    return false;
  }

  return true;
}
}  // namespace opt
}  // namespace mindspore
