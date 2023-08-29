/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "utils/profile.h"
#include "plugin/device/ascend/hal/hardware/ge_utils.h"

#include <tuple>
#include <utility>
#include "include/transform/graph_ir/types.h"
#include "include/transform/graph_ir/utils.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/utils/scoped_long_running.h"
#include "abstract/abstract_value.h"
#include "include/backend/kernel_graph.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "runtime/dev.h"
namespace mindspore {
namespace device {
namespace ascend {
using mindspore::transform::OptionMap;

std::string ShapesToString(const ShapeArray &shapes) {
  std::stringstream buffer;
  for (size_t i = 0; i < shapes.size(); ++i) {
    if (i != 0) {
      buffer << ",";
    }
    buffer << "[";
    const auto &shape = shapes[i];
    for (size_t j = 0; j < shape.size(); ++j) {
      if (j != 0) {
        buffer << ",";
      }
      buffer << shape[j];
    }
    buffer << "]";
  }
  return buffer.str();
}

bool IsGeTrain() {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  bool enable_ge = context->backend_policy() == "ge";
  bool enable_training = GetPhasePrefix() == "train";
  if (enable_ge && enable_training) {
    return true;
  }
  return false;
}

std::string GetGraphName(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (common::IsEnableRefMode()) {
    return graph->ToString();
  } else {
    KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(graph);
    std::string name;
    if (kg == nullptr) {
      name = graph->ToString();
    } else {
      FuncGraphPtr origin_graph = kg->GetFuncGraph();
      MS_EXCEPTION_IF_NULL(origin_graph);
      name = origin_graph->ToString();
    }
    return name;
  }
}

OptionMap GetComputeGraphOptions(const ShapeArray &input_shapes, bool is_dynamic_shape) {
  OptionMap options{};
  if (IsGeTrain() && GetPhasePrefix() == "train") {
    (void)options.emplace("ge.exec.variable_acc", "1");
  }
  if (!is_dynamic_shape) {
    return options;
  }
  (void)options.emplace("ge.exec.dynamicGraphExecuteMode", "dynamic_execute");
  (void)options.emplace("ge.exec.dataInputsShapeRange", ShapesToString(input_shapes));
  return options;
}

void GetComputeGraphReuseOptions(const FuncGraphPtr &graph, OptionMap *option) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(option);
  auto enable_io_reuse = common::GetEnv("MS_ENABLE_IO_REUSE");
  auto enable_fea_refreshable = common::GetEnv("MS_FEA_REFRESHABLE");
  if (enable_io_reuse != "1" || enable_fea_refreshable != "1" || !common::IsEnableRefMode()) {
    return;
  }
  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(graph->output());
  if (!outputs.empty()) {
    std::string value;
    for (size_t i = 0; i < outputs.size(); ++i) {
      auto output = outputs[i];
      const auto &output_with_index = common::AnfAlgo::FetchRealNodeSkipMonadControl(output);
      auto &output_node = output_with_index.first;
      MS_EXCEPTION_IF_NULL(output_node);
      // Parameter and value can not been reused.
      if (output_node->isa<Parameter>() || output_node->isa<ValueNode>()) {
        MS_LOG(INFO) << "Output is parameter or value node, not support reuse, index is: " << i;
        continue;
      }
      (void)value.append(std::to_string(i));
      (void)value.append(",");
    }
    if (!value.empty()) {
      value.pop_back();
      MS_LOG(INFO) << "key: ge.exec.outputReuseMemIndexes, value: " << value << ",Graph name: " << graph->ToString();
      (void)option->insert(std::make_pair("ge.exec.outputReuseMemIndexes", value));
    }
  }

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (graph->has_flag(transform::kGraphFlagHasGetNext) || !ms_context->get_param<bool>(MS_CTX_ENABLE_LOOP_SINK)) {
    MS_LOG(INFO) << "key: ge.exec.inputReuseMemIndexes, value: 0."
                 << ", Graph name: " << graph->ToString();
    (void)option->insert(std::make_pair("ge.exec.inputReuseMemIndexes", "0"));
  }
}

bool AddFakeGraph(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  auto graph_name = GetGraphName(anf_graph);
  if (!common::IsEnableRefMode()) {
    KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(anf_graph);
    if (kg != nullptr) {
      graph_name = kg->GetFuncGraph()->ToString();
    }
  }
  std::string init_graph = "init_subgraph." + graph_name;
  std::string checkpoint_name = "save." + graph_name;
  ShapeArray shape_array;
  bool dynamic_shape_inputs = false;
  auto options = GetComputeGraphOptions(shape_array, dynamic_shape_inputs);
  GetComputeGraphReuseOptions(anf_graph, &options);
  MS_LOG(INFO) << "Set options of compute graph: " << graph_name << " to " << MapToString(options);
  if (transform::AddGraph(graph_name, transform::GenFakeGraph(anf_graph->ToString()), options) !=
      transform::Status::SUCCESS) {
    return false;
  }
  if (transform::AddGraph(init_graph, transform::GenFakeGraph("init")) != transform::Status::SUCCESS) {
    return false;
  }
  if (transform::AddGraph(BROADCAST_GRAPH_NAME, transform::GenFakeGraph("broadcast")) != transform::Status::SUCCESS) {
    return false;
  }

  if (!common::IsEnableRefMode()) {
    transform::Status ret = transform::AddGraph(checkpoint_name, transform::GenFakeGraph("checkpoint"));
    if (ret == transform::Status::SUCCESS) {
      transform::SetAnfGraph(checkpoint_name, anf_graph);
    } else {
      return false;
    }
  }
  transform::AddOptimizeGraph(graph_name);
  return true;
}

bool AddDFGraph(const FuncGraphPtr &anf_graph, const transform::TensorOrderMap &init_inputs_map, bool export_air) {
  std::cout << "AddDFGraph" << std::endl;
  MS_EXCEPTION_IF_NULL(anf_graph);
  auto start1 = GetTime();
  auto converter = transform::NewConverter(anf_graph, GetPhasePrefix());
  auto end1 = GetTime();
  std::cout << "AddDFGraph::NewConverter" << std::endl;
  MsProfile::StatTime("AddDFGraph::NewConverter", end1 - start1);

  if (export_air) {
    MS_LOG(INFO) << "Set DfGraphConvertor training : false";
    transform::SetTraining(converter, false);
  }
  auto start2 = GetTime();
  transform::BuildGraph(anf_graph->ToString(), converter, init_inputs_map); // 每Add一个子图就会触发一次Build，utils.cc::332
  auto end2 = GetTime();
  std::cout << "AddDFGraph::BuildGraph" << std::endl;
  MsProfile::StatTime("AddDFGraph::BuildGraph", end2 - start2);

  auto start3 = GetTime();
  transform::GenerateBroadcastGraph(converter, init_inputs_map);
  auto end3 = GetTime();
  std::cout << "AddDFGraph::GenerateBroadcastGraph" << std::endl;
  MsProfile::StatTime("AddDFGraph::GenerateBroadcastGraph", end3 - start3);

  auto start4 = GetTime();
  transform::GenerateCheckpointGraph(converter);
  auto end4 = GetTime();
  std::cout << "AddDFGraph::GenerateCheckpointGraph" << std::endl;
  MsProfile::StatTime("AddDFGraph::GenerateCheckpointGraph", end4 - start4);

  auto err_code = transform::ErrCode(converter);
  if (err_code != 0) {
    transform::ClearGraph();
    MS_LOG(ERROR) << "Convert df graph failed, err:" << err_code;
    return false;
  }

  auto graph_name = GetGraphName(anf_graph);
  if (!common::IsEnableRefMode()) {
    KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(anf_graph);
    if (kg != nullptr) {
      graph_name = kg->GetFuncGraph()->ToString();
    }
  }
  std::string init_graph = "init_subgraph." + graph_name;
  std::string checkpoint_name = "save." + graph_name;

  auto start5 = GetTime();
  auto options = GetComputeGraphOptions(converter->input_shapes(), converter->dynamic_shape_inputs());
  auto end5 = GetTime();
  std::cout << "AddDFGraph::GetComputeGraphOptions" << std::endl;
  MsProfile::StatTime("AddDFGraph::GetComputeGraphOptions", end5 - start5);

  auto start6 = GetTime();
  GetComputeGraphReuseOptions(anf_graph, &options);
  auto end6 = GetTime();
  std::cout << "AddDFGraph::GetComputeGraphReuseOptions" << std::endl;
  MsProfile::StatTime("AddDFGraph::GetComputeGraphReuseOptions", end6 - start6);

  MS_LOG(INFO) << "Set options of compute graph: " << graph_name << " to " << MapToString(options);

  auto start7 = GetTime();
  (void)transform::AddGraph(graph_name, transform::GetComputeGraph(converter), options);
  auto end7 = GetTime();
  std::cout << "AddDFGraph::AddGraph(graph_name, transform::GetComputeGraph(converter), options)" << std::endl;
  MsProfile::StatTime("AddDFGraph::AddGraph(graph_name, transform::GetComputeGraph(converter), options)", end7 - start7);

  auto start8 = GetTime();
  if (common::IsEnableRefMode()) {
    (void)transform::AddGraph(init_graph, converter->GetInitGraph());
  } else {
    (void)transform::AddGraph(init_graph, transform::GetInitGraph(converter));
  }
  auto end8 = GetTime();
  std::cout << "AddDFGraph::AddGraph(init_graph, converter->GetInitGraph())" << std::endl;
  MsProfile::StatTime("AddDFGraph::AddGraph(init_graph, converter->GetInitGraph())", end8 - start8);

  auto start9 = GetTime();
  (void)transform::AddGraph(BROADCAST_GRAPH_NAME, transform::GetBroadcastGraph(converter));
  auto end9 = GetTime();
  std::cout << "AddDFGraph::AddGraph(BROADCAST_GRAPH_NAME, transform::GetBroadcastGraph(converter))" << std::endl;
  MsProfile::StatTime("AddDFGraph::AddGraph(BROADCAST_GRAPH_NAME, transform::GetBroadcastGraph(converter))", end9 - start9);

  auto start10 = GetTime();
  if (!common::IsEnableRefMode()) {
    transform::Status ret = transform::AddGraph(checkpoint_name, transform::GetSaveCheckpointGraph(converter));
    if (ret == transform::Status::SUCCESS) {
      transform::SetAnfGraph(checkpoint_name, anf_graph);
    }
  }
  auto end10 = GetTime();
  std::cout << "AddDFGraph::transform::AddGraph(checkpoint_name, transform::GetSaveCheckpointGraph(converter))" << std::endl;
  MsProfile::StatTime("AddDFGraph::transform::AddGraph(checkpoint_name, transform::GetSaveCheckpointGraph(converter))", end10 - start10);

  auto start11 = GetTime();
  transform::AddOptimizeGraph(graph_name);
  auto end11 = GetTime();
  std::cout << "AddDFGraph::AddOptimizeGraph(graph_name)" << std::endl;
  MsProfile::StatTime("AddDFGraph::AddOptimizeGraph(graph_name)", end11 - start11);

  return true;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
