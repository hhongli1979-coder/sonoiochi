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

// bool GetFuncGraph(const AnfNodePtr &node, FuncGraphPtr *func_graph) {
//   if (node == nullptr) {
//     return false;
//   }
//   auto cnode = node->cast<CNodePtr>();
//   if (cnode == nullptr) {
//     return false;
//   }
//   auto attr_input = cnode->input(kAnfPrimitiveIndex);
//   if (attr_input == nullptr) {
//     return false;
//   }
//   auto value_node = attr_input->cast<ValueNodePtr>();
//   if (attr_input == nullptr) {
//     return false;
//   }
//   auto value = value_node->value();
//   if (attr_input == nullptr) {
//     return false;
//   }
//   auto fg = value->cast<FuncGraphPtr>();
//   if (func_graph == nullptr) {
//     return false;
//   }
//   *func_graph = fg;
//   return true;
// }

void RemoveParameterWithoutUser(const FuncGraphPtr &graph) {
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

    // Remove useless parameter of graph.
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
}  // namespace

CNodePtr GraphConverter::SubgraphConvert(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto context = MsContext::GetInstance();
  if (!context->get_param<bool>(MS_CTX_ENABLE_INFER_OPT)) {
    return nullptr;
  }

  const auto &trt_loader = Singleton<device::gpu::TrtLoader>::Instance();
  if (!trt_loader.nvinfer_loaded()) {
    MS_LOG(WARNING) << "Load Tensor-RT so failed.";
    return nullptr;
  }

  auto converter = std::make_shared<TrtConverterContext>(graph);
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

  const std::vector<AnfNodePtr> &inputs = converter->GetGraphInputs();
  const std::vector<session::KernelWithIndex> &outputs = converter->GetGraphOutputs();
  return NewTrtNode(graph, model_data, inputs, outputs);
}

bool GraphConverter::Run(const FuncGraphPtr &graph) {
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  // std::vector<AnfNodePtr> node_list = TopoSort(graph->get_return());
  // // FuncGraphPtr sub_graph;
  // // AnfNodePtrList inputs;
  // // AnfNodePtrList outputs;
  // // std::tie(sub_graph, inputs, outputs) = GraphPartition(node_list);

  AnfNodePtrList outputs;
  auto graph_output = graph->output();
  if (IsPrimitiveCNode(graph_output, prim::kPrimMakeTuple)) {
    auto make_tuple = graph_output->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(make_tuple);
    auto &inputs = make_tuple->inputs();
    outputs = std::vector<AnfNodePtr>(inputs.begin() + 1, inputs.end());
  }
  outputs = std::vector<AnfNodePtr>(1, graph_output);

  try {
    const CNodePtr &trt_node = SubgraphConvert(graph);
    if (trt_node == nullptr) {
      MS_LOG(WARNING) << "Convert to Tensor-RT network failed.";
      return false;
    }

    if (outputs.size() == 1) {
      manager->Replace(outputs[0], trt_node);
      RemoveParameterWithoutUser(graph);
      return true;
    }

    for (size_t out_idx = 0; out_idx < outputs.size(); out_idx++) {
      std::vector<AnfNodePtr> fn_inputs;
      fn_inputs.push_back(NewValueNode(prim::kPrimTupleGetItem));
      fn_inputs.push_back(trt_node);
      fn_inputs.push_back(NewValueNode(MakeValue(SizeToLong(out_idx))));
      const CNodePtr &new_out = graph->NewCNode(fn_inputs);
      new_out->set_abstract(outputs[out_idx]->abstract());
      manager->Replace(outputs[out_idx], new_out);
    }

    RemoveParameterWithoutUser(graph);
  } catch (const std::exception &e) {
    MS_LOG(WARNING) << "Convert to Tensor-RT network failed.";
    return false;
  }

  return true;
}
}  // namespace opt
}  // namespace mindspore
