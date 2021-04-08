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

#include "backend/optimizer/trt_pass/trt_converter.h"

#include <memory>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <utility>
#include <string>
#include "debug/anf_ir_dump.h"  // remove when commit to maste
#include "utils/ms_context.h"
#include "backend/optimizer/trt_pass/trt_converter_context.h"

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
}  // namespace

bool TrtConverter::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);

  auto context = MsContext::GetInstance();
  if (!context->get_param<bool>(MS_CTX_ENABLE_INFER_OPT)) {
    return true;
  }

  DumpIR("before_trt_partition.ir", graph);
  auto converter = std::make_shared<TrtConverterContext>(graph);
  bool ret = converter->Init();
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

  auto graph_outputs = converter->GetGraphOutputs();
  CopyGraphOutputTypeAndShape(graph_outputs, trt_node);

  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  (void)manager->Replace(graph->output(), trt_node);

  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(graph);
  MS_EXCEPTION_IF_NULL(kernel_graph);
  kernel_graph->SetGraphInputs(graph_inputs);
  kernel_graph->set_parameters(graph_inputs);
  DumpIR("after_trt_partition.ir", graph);
  return true;
}
}  // namespace opt
}  // namespace mindspore
