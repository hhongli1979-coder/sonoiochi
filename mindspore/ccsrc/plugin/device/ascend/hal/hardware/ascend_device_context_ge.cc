/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/hardware/ascend_device_context.h"
#include <algorithm>
#include <set>
#include <unordered_map>
#include <pybind11/pybind11.h>
#include "include/transform/graph_ir/convert.h"
#include "include/transform/graph_ir/types.h"
#include "include/transform/graph_ir/graph_runner.h"
#include "include/common/utils/utils.h"
#include "include/common/debug/draw.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/utils/scoped_long_running.h"
#include "abstract/abstract_value.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace {
void GetMeRetDataType(const AbstractBasePtr &cnode_data, std::vector<TypeId> *me_types) {
  MS_EXCEPTION_IF_NULL(cnode_data);

  if (cnode_data->isa<abstract::AbstractTensor>()) {
    TypeId me_type = cnode_data->BuildType()->type_id();
    if (me_type == kObjectTypeTensorType) {
      me_type = dyn_cast<TensorType>(cnode_data->BuildType())->element()->type_id();
      me_types->emplace_back(me_type);
    }
    return;
  }
  if (cnode_data->isa<abstract::AbstractScalar>()) {
    TypeId me_type = cnode_data->BuildType()->type_id();
    me_types->emplace_back(me_type);
  }
  auto abstract_tuple = cnode_data->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_NULL(abstract_tuple);
  auto elements = abstract_tuple->elements();
  for (size_t i = 0; i < abstract_tuple->size(); ++i) {
    GetMeRetDataType(elements[i], me_types);
  }
}

transform::Status CreateSessionAndGraphRunner(bool is_training = true) {
  std::shared_ptr<::ge::Session> sess = transform::DfGraphManager::GetInstance().GetGeSession();
  if (sess == nullptr) {
    transform::SessionOptions options;
    if (is_training) {
      options["ge.trainFlag"] = "1";
      options["ge.streamNum"] = "100";
      options["ge.enabledLocalFmkop"] = "1";
      options["ge.hcomParallel"] = "1";
    } else {
      options["ge.trainFlag"] = "0";
    }

    options["ge.enablePrintOpPass"] = "0";
    sess = transform::GraphRunner::NewSession(options);
    transform::DfGraphManager::GetInstance().SetGeSession(sess);
  }

  transform::GraphRunnerOptions options;
  options.sess_ptr = sess;
  auto graph_runner = std::make_shared<transform::GraphRunner>(options);
  transform::DfGraphManager::GetInstance().SetGraphRunner(graph_runner);
  return transform::Status::SUCCESS;
}

transform::TensorOrderMap GetParams(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  transform::TensorOrderMap res;
  for (auto &anf_node : anf_graph->parameters()) {
    MS_EXCEPTION_IF_NULL(anf_node);
    auto para = anf_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (para->has_default()) {
      auto value = para->default_param();
      MS_EXCEPTION_IF_NULL(value);
      auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
      res.emplace(para->name(), tensor);
      MS_LOG(INFO) << "Parameter " << para->name() << " has default value.";
    }
  }
  return res;
}

std::tuple<std::vector<transform::GeTensorPtr>, std::vector<transform::GeTensorPtr>> GetInputTensor(
  const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  transform::TensorOrderMap init_input_map;
  std::vector<tensor::TensorPtr> init_input;
  std::vector<tensor::TensorPtr> compute_input;
  for (auto &anf_node : anf_graph->parameters()) {
    MS_EXCEPTION_IF_NULL(anf_node);
    auto para = anf_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (para->has_default()) {
      auto value = para->default_param();
      MS_EXCEPTION_IF_NULL(value);
      init_input_map.emplace(para->name(), value->cast<std::shared_ptr<tensor::Tensor>>());
      MS_LOG(INFO) << "Input name " << para->ToString() << " abstract " << para->abstract()->ToString();
    } else {
      auto abstract = para->abstract();
      MS_EXCEPTION_IF_NULL(abstract);
      auto undetermined_abstract = abstract->cast<std::shared_ptr<abstract::AbstractUndetermined>>();
      MS_EXCEPTION_IF_NULL(undetermined_abstract);
      MS_EXCEPTION_IF_NULL(undetermined_abstract->element());
      auto base_shape = para->Shape();
      MS_EXCEPTION_IF_NULL(base_shape);
      auto type = undetermined_abstract->element()->BuildType();
      MS_EXCEPTION_IF_NULL(type);
      auto shape = base_shape->cast<abstract::ShapePtr>();
      compute_input.emplace_back(
        std::make_shared<tensor::Tensor>(type->type_id(), (shape != nullptr ? shape->shape() : ShapeVector{})));
      MS_LOG(INFO) << "Input name " << para->ToString() << " abstract " << para->abstract()->ToString();
    }
  }
  (void)std::transform(init_input_map.begin(), init_input_map.end(), std::back_inserter(init_input),
                       [](const std::pair<std::string, tensor::TensorPtr> &item) { return item.second; });
  return {transform::TransformUtil::ConvertInputTensors(init_input, kOpFormat_NCHW),
          transform::TransformUtil::ConvertInputTensors(compute_input, kOpFormat_NCHW)};
}

bool AddDFGraph(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  transform::DfGraphConvertor converter(anf_graph);
  transform::TensorOrderMap init_tensors{};
  (void)converter.ConvertAllNode().InitParam(GetParams(anf_graph)).BuildGraph();

  // todo: broadcast graph

  //  if (!broadcast_params.is_none()) {
  //    if (!py::isinstance<py::dict>(broadcast_params)) {
  //      MS_LOG(ERROR) << "Invalid broadcast params, it must be py::dict type";
  //      return false;
  //    }
  //    py::dict broadcast = broadcast_params.cast<py::dict>();
  //    if (broadcast.empty()) {
  //      (void)converter.GenerateBroadcastGraph(init_tensors);
  //    } else {
  //      TensorOrderMap broadcast_tensors{};
  //      ConvertObjectToTensors(broadcast, &broadcast_tensors);
  //      (void)converter.GenerateBroadcastGraph(broadcast_tensors);
  //    }
  //    MS_LOG(INFO) << "Generate broadcast graph with params and broadcast_empty is " << broadcast.empty();
  //  }

  (void)converter.GenerateCheckpointGraph();
  if (converter.ErrCode() != 0) {
    transform::DfGraphManager::GetInstance().ClearGraph();
    MS_LOG(ERROR) << "Convert df graph failed, err:" << converter.ErrCode();
    return false;
  }
#ifdef ENABLE_DUMP_IR
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(GetSaveGraphsPathName("ge_graph.dot"));                      // for debug
    converter.DrawInitGraph(GetSaveGraphsPathName("init_graph.dot"));                       // for debug
    converter.DrawSaveCheckpointGraph(GetSaveGraphsPathName("save_checkpoint_graph.dot"));  // for debug
  }
#endif
  auto [init_inputs, compute_inputs] = GetInputTensor(anf_graph);
  MS_LOG(INFO) << "init_inputs size " << init_inputs.size() << " compute_inputs size " << compute_inputs.size();
  std::string init_graph = "init_subgraph." + anf_graph->ToString();
  std::string checkpoint_name = "save." + anf_graph->ToString();
  if (common::GetEnv("GE_TRAIN") == "1") {
    (void)transform::DfGraphManager::GetInstance().AddGraph(anf_graph->ToString(), converter.GetComputeGraph(),
                                                            compute_inputs, {{"ge.exec.variable_acc", "1"}});
  } else {
    (void)transform::DfGraphManager::GetInstance().AddGraph(anf_graph->ToString(), converter.GetComputeGraph(),
                                                            compute_inputs);
  }
  (void)transform::DfGraphManager::GetInstance().AddGraph(init_graph, converter.GetInitGraph(), init_inputs);
  (void)transform::DfGraphManager::GetInstance().AddGraph(BROADCAST_GRAPH_NAME, converter.GetBroadcastGraph(),
                                                          init_inputs);

  transform::Status ret =
    transform::DfGraphManager::GetInstance().AddGraph(checkpoint_name, converter.GetSaveCheckpointGraph(), init_inputs);
  if (ret == transform::Status::SUCCESS) {
    transform::DfGraphManager::GetInstance().SetAnfGraph(checkpoint_name, anf_graph);
  }

  return true;
}

FuncGraphPtr BuildDFGraph(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
#ifdef ENABLE_DUMP_IR
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    draw::Draw("anf_graph.dot", anf_graph);  // for debug
    DumpIR("anf_graph.ir", anf_graph, true);
  }
#endif

  if (!AddDFGraph(anf_graph)) {
    MS_LOG(ERROR) << "GenConvertor failed";
    return nullptr;
  }

  auto env_ge = common::GetEnv("MS_ENABLE_GE");
  auto env_training = common::GetEnv("MS_GE_TRAIN");
  bool training = false;
  if (env_ge == "1" && env_training == "1") {
    training = true;
  }
  if (training) {
    (void)setenv("GE_TRAIN", "1", 1);
  } else {
    (void)setenv("GE_TRAIN", "0", 1);
  }

  (void)CreateSessionAndGraphRunner(training);
  auto graph_runner = transform::DfGraphManager::GetInstance().GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(ERROR) << "Can not found GraphRunner";
    return nullptr;
  }
  auto build_ret = graph_runner->BuildAllGraphs();
  if (build_ret != transform::Status::SUCCESS) {
    MS_LOG(ERROR) << "Session build graph failed.";
    return nullptr;
  }

  return anf_graph;
}

void RunGEInitGraph(const FuncGraphPtr &anf_graph) {
  MS_LOG(DEBUG) << "ExecInitGraph start.";

  std::vector<transform::GeTensorPtr> ge_outputs;
  transform::RunOptions run_options;

  run_options.name = "init_subgraph." + anf_graph->ToString();
  if (transform::DfGraphManager::GetInstance().GetGraphByName(run_options.name) == nullptr) {
    MS_LOG(WARNING) << "Can not find " << run_options.name
                    << " sub graph, don't need data init subgraph in INFER mode.";
    return;
  }
  auto graph_runner = transform::DfGraphManager::GetInstance().GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(EXCEPTION) << "Can not found GraphRunner.";
  }

  std::vector<transform::GeTensorPtr> ge_tensors;
  std::tie(ge_tensors, std::ignore) = GetInputTensor(anf_graph);
  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    transform::Status ret = graph_runner->RunGraph(run_options, ge_tensors, &ge_outputs);
    if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Exec " << run_options.name << " graph failed.";
    }

    MS_LOG(INFO) << "Exec " << run_options.name << " graph success.";

    if ((ConfigManager::GetInstance().parallel_strategy() == ParallelStrategy::DISTRIBUTION) &&
        (transform::DfGraphManager::GetInstance().GetGraphByName(BROADCAST_GRAPH_NAME) != nullptr)) {
      run_options.name = BROADCAST_GRAPH_NAME;
      ret = graph_runner->RunGraph(run_options, ge_tensors, &ge_outputs);
      if (ret != transform::Status::SUCCESS) {
        MS_LOG(EXCEPTION) << "Exec BROADCAST_GRAPH_NAME failed.";
      }
      MS_LOG(INFO) << "Exec broadcast graph success.";
    }
  }
}
}  // namespace
void AscendDeviceContext::CompileGraph(const FuncGraphPtr &graph) const {
  MS_EXCEPTION_IF_NULL(graph);
  BuildDFGraph(graph);
  KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(graph);
  MS_EXCEPTION_IF_NULL(kg);
  const auto &inputs = kg->inputs();
  for (const auto &input : inputs) {
    auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
    builder->SetOutputsFormat({kOpFormat_DEFAULT});
    std::vector<TypeId> output_type = {common::AnfAlgo::GetOutputInferDataType(input, 0)};
    builder->SetOutputsDeviceType(output_type);
    AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), input.get());
  }
  runtime_instance_->AssignStaticMemoryInput(*kg);

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);

  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(kg->output());
  for (const auto &[output_node, i] : outputs) {
    TypeId output_type_id = common::AnfAlgo::GetOutputInferDataType(output_node, i);
    std::vector<size_t> shape = common::AnfAlgo::GetOutputInferShape(output_node, i);
    size_t type_size = GetTypeByte(TypeIdToType(output_type_id));
    size_t tensor_size = std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>());
    auto ascend_device_address_ptr =
      std::make_shared<AscendDeviceAddress>(AllocateMemory(tensor_size), tensor_size, kOpFormat_DEFAULT, output_type_id,
                                            KernelWithIndex{output_node, i}, kAscendDevice, device_id);
    ascend_device_address_ptr->set_is_ptr_persisted(true);
    MS_LOG(INFO) << "Set output addr for node " << output_node->DebugString() << " idx " << i;
    AnfAlgo::SetOutputAddr(ascend_device_address_ptr, i, output_node.get());
  }

  kg->set_is_executing_sink(true);
  RunGEInitGraph(graph);
}

void AscendDeviceContext::RunGraph(const FuncGraphPtr &graph) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(INFO) << "GE run graph " << graph->ToString() << " start.";
  // copy input from device to host
  const auto &inputs = graph->get_inputs();
  std::vector<tensor::TensorPtr> input_tensors;
  std::vector<tensor::TensorPtr> me_outputs;

  for (const auto &input : inputs) {
    MS_EXCEPTION_IF_NULL(input);
    auto output_addr = AnfAlgo::GetMutableOutputAddr(input, 0);
    auto shapes = trans::GetRuntimePaddingShape(input, 0);
    auto host_type = common::AnfAlgo::GetOutputInferDataType(input, 0);
    auto tensor = std::make_shared<tensor::Tensor>(host_type, shapes);
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->set_device_address(output_addr, false);
    tensor->data_sync();
    input_tensors.emplace_back(std::move(tensor));
  }
  // call ge rungraph
  auto ge_inputs = transform::TransformUtil::ConvertInputTensors(input_tensors, kOpFormat_NCHW);

  transform::RunOptions run_options;
  run_options.name = graph->ToString();
  auto graph_runner = transform::DfGraphManager::GetInstance().GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(EXCEPTION) << "Can not found GraphRunner.";
  }

  AnfNodePtr output = graph->get_return()->input(1);
  MS_EXCEPTION_IF_NULL(output);
  std::vector<TypeId> me_types;
  auto output_c = output->cast<CNodePtr>()->abstract();
  // get output node data types
  GetMeRetDataType(output_c, &me_types);

  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    MS_LOG(DEBUG) << "Run graph begin, inputs size is: " << inputs.size();
    transform::Status ret = graph_runner->RunGraph(run_options, ge_inputs, &me_outputs, me_types);
    MS_LOG(DEBUG) << "Run graph finish, outputs size is: " << me_outputs.size();
    if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Exec graph failed";
    }
  }

  // copy output from host to device
  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(graph->output());
  if (outputs.size() != me_outputs.size()) {
    MS_LOG(EXCEPTION) << "Invalid output size, graph's size " << outputs.size() << " tensor size " << me_outputs.size();
  }
  MS_LOG(INFO) << "Output size " << outputs.size() << " start sync to device";
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto &[output_node, idx] = outputs[i];
    const auto &tensor = me_outputs[i];
    auto output_addr = AnfAlgo::GetMutableOutputAddr(output_node, idx);
    output_addr->SyncHostToDevice(tensor->shape(), tensor->data().nbytes(), static_cast<TypeId>(tensor->data_type_c()),
                                  tensor->data_c());
  }
  MS_LOG(INFO) << "GE run graph end.";
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
