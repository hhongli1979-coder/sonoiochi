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

#include "extendrt/graph_compiler/default_graph_compiler.h"

#include "backend/graph_compiler/graph_partition.h"
#include "backend/graph_compiler/segment_runner.h"
#include "common/log.h"

namespace mindspore {
static const std::vector<PrimitivePtr> ms_infer_cut_list = {prim::kPrimReturn,   prim::kPrimPartial,
                                                            prim::kPrimSwitch,   prim::kPrimMakeTuple,
                                                            prim::kPrimBpropCut, prim::kPrimSwitchLayer};
static constexpr auto ms_infer_backend_name = "mindspore_lite_backend";

std::shared_ptr<abstract::ExecutionPlan> DefaultGraphCompiler::Compile(FuncGraphPtr graph) {
  MS_LOG(INFO) << "DefaultGraphCompiler::Compile";

  MS_LOG(DEBUG) << "DefaultGraphCompiler::Partition Partition FunctionGraph Begin";
  auto graph_segments = Partition(graph);
  if (graph_segments.empty()) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Partition partition graph failed";
    return nullptr;
  }
  MS_LOG(DEBUG) << "DefaultGraphCompiler::Partition Partition FunctionGraph End";

  MS_LOG(DEBUG) << "DefaultGraphCompiler::Compile Schedule Graph Execute Plan Begin";
  auto execution_plan = Schedule(graph_segments);
  if (execution_plan == nullptr) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Partition partition graph failed";
    return nullptr;
  }
  MS_LOG(DEBUG) << "DefaultGraphCompiler::Compile Schedule Graph Execute Plan End";
  return execution_plan;
}

std::vector<GraphSegmentPtr> DefaultGraphCompiler::Partition(const FuncGraphPtr &graph) {
  auto partition = std::make_shared<GraphPartition>(ms_infer_cut_list, ms_infer_backend_name);
  if (partition == nullptr) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Partition create graph partition failed, maybe not enough memory";
    return std::vector<GraphSegmentPtr>();
  }

  // if the context target is cpu, graph should convert to NHWC, call related pass

  // multi_target set false
  return partition->Partition(graph, false);
}

std::shared_ptr<abstract::ExecutionPlan> DefaultGraphCompiler::Schedule(
  const std::vector<GraphSegmentPtr> &graph_segments, FuncGraphPtr func_graph) {
  auto execution_plan = std::make_shared<abstract::ExecutionPlan>();
  anf_tensor_map_.clear();

  // Convert FuncGraph Input and Output AnfNode to Tensor and save in Execution Plan
  auto graph_inputs = func_grapn->get_inputs();
  if (graph_inputs.empty()) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Schedule get graph inputs node failed";
    return nullptr;
  }
  auto graph_output = func_graph->output();
  if (graph_output == nullptr) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Schedule get graph output node failed";
    return nullptr;
  }
  auto graph_input_tensors = CreateTensors(graph_inputs);
  if (graph_input_tensors.size() != graph_inputs.size()) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Schedule create graph input tensors failed";
    return nullptr;
  }
  auto graph_output_tensor = CreateTensor(graph_output);
  if (graph_output_tensor == nullptr) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Schedule create graph output tensor failed";
    return nullptr;
  }

  for (auto graph_segment : graph_segments) {
    FuncGraphPtr fg = nullptr;
    AnfNodePtrList inputs;
    AnfNodePtrList outputs;
    std::tie(fg, inputs, outputs) = TransformSegmentToAnfGraph(graph_segment->nodes_);
    auto execution_flow = this->Schedule(graph_segment, inputs, outputs);
    if (execution_flow == nullptr) {
      MS_LOG(ERROR) << "DefaultGraphCompiler::Schedule schedule graph segment failed";
      return nullptr;
    }

    execution_plan->AddExecutionFlow(execution_flow);
  }
  return execution_plan;
}

infer::abstract::Tensor *DefaultGraphCompiler::CreateTensor(AnfNodePtr node) { 
 if (node->isa<CNode>) {
  
 } else if (node->isa<Parameter>) {

 }
 return nullptr;
}

std::vector<infer::abstract::Tensor *> DefaultGraphCompiler::CreateTensors(const std::vector<AnfNodePtr> &nodes) {
  std::vector<infer::abstract::Tensor *> tensors;
  std::transform(nodes.begin(), nodes.end(), std::back_inserter(tensors),
                 [](AnfNodePtr node) { return CreateTensor(node); });
  return tensors;
}

std::shared_ptr<abstract::ExecutionFlow> DefaultGraphCompiler::Schedule(const GraphSegmentPtr &graph_segment,
                                                                        const std::vector<AnfNodePtr> &inputs,
                                                                        const std::vector<AnfNodePtr> &outputs) {
  // implementation by hangangqiang
  return nullptr;
}
}  // namespace mindspore

#endif  // MINDSPORE_LITE_EXTENDRT_GRAPH_COMPILER_DEFAULT_GRAPH_COMPILER_H_