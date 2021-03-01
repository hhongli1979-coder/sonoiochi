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

#include "backend/optimizer/trt_pass/trt_partition.h"

#include <memory>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <utility>
#include <string>
#include "debug/anf_ir_dump.h"  // remove when commit to maste
#include "utils/ms_context.h"
#include "backend/optimizer/trt_pass/trt_converter.h"

namespace mindspore {
namespace opt {
namespace {
void CopyGraphOutputTypeAndShape(const FuncGraphPtr &graph, CNodePtr trt_node) {
  auto retun_node = graph->get_return();
  MS_EXCEPTION_IF_NULL(retun_node);

  std::vector<TypeId> types;
  std::vector<std::vector<size_t>> shapes;
  for (size_t input_index = 0; input_index < AnfAlgo::GetInputTensorNum(retun_node); ++input_index) {
    types.push_back(AnfAlgo::GetPrevNodeOutputInferDataType(retun_node, input_index));
    shapes.push_back(AnfAlgo::GetPrevNodeOutputInferShape(retun_node, input_index));
  }

  AnfAlgo::SetOutputInferTypeAndShape(types, shapes, trt_node.get());
  return;
}
}  // namespace

bool TrtPartition::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);

  auto context_ptr = MsContext::GetInstance();
  if (!context_ptr->get_param<bool>(MS_CTX_ENABLE_INFER_OPT)) {
    return true;
  }

  // ClonerPtr cloner = std::make_shared<Cloner>(graph, true, true, true, std::make_shared<TraceCopy>(), nullptr);
  // auto backup = cloner->cloned_func_graph()[graph];

  // try {
  DumpIR("before_trt_partition", graph);
  TrtConverterPtr converter = std::make_shared<TrtConverter>(graph);
  auto ret = converter->Init();
  if (!ret) {
    MS_LOG(EXCEPTION) << "Converter init failed.";
  }

  ret = converter->Parser();
  if (!ret) {
    MS_LOG(EXCEPTION) << "Converter parse failed.";
  }

  std::string model_data;
  ret = converter->Serialize(&model_data);
  if (!ret) {
    MS_LOG(EXCEPTION) << "Converter serialize failed.";
  }

  auto prim = std::make_shared<Primitive>("TrtNode");
  MS_EXCEPTION_IF_NULL(prim);
  std::vector<AnfNodePtr> inputs = {NewValueNode(prim)};
  auto graph_inputs = converter->GetGraphInputs();
  std::copy(graph_inputs.begin(), graph_inputs.end(), std::back_inserter(inputs));
  prim->AddAttr("serialize_model", MakeValue(model_data));
  auto trt_node = graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(trt_node);
  CopyGraphOutputTypeAndShape(graph, trt_node);

  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  (void)manager->Replace(graph->output(), trt_node);

  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(graph);
  MS_EXCEPTION_IF_NULL(kernel_graph);
  kernel_graph->SetGraphInputs(graph_inputs);
  kernel_graph->set_parameters(graph_inputs);
  DumpIR("after_trt_partition", graph);
  // } catch (const std::exception &e) {
  //   MS_LOG(WARNING) << "Convert MindIR to TensorRT failed: " << e.what() << " Rollback.";
  //   auto manager = graph->manager();
  //   auto ret = manager->Replace(graph->output(), backup->output());
  //   if (!ret) {
  //     MS_LOG(EXCEPTION) << "Rollback failed.";
  //   }
  // }

  return true;
}
}  // namespace opt
}  // namespace mindspore
