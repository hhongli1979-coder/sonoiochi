/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/hardware/ge_device_context.h"
#include <tuple>
#include <functional>
#include <algorithm>
#include <utility>
#include <map>
#include "include/transform/graph_ir/types.h"
#include "include/transform/graph_ir/utils.h"
#include "include/common/utils/utils.h"
#include "include/common/debug/draw.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/utils/scoped_long_running.h"
#include "abstract/abstract_value.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "runtime/device/ms_device_shape_transfer.h"
#include "plugin/device/cpu/hal/device/cpu_memory_manager.h"
#include "profiler/device/profiling.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/hal/hccl_adapter/hccl_adapter.h"
#include "plugin/device/ascend/optimizer/ge_optimization.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "runtime/config.h"
#include "runtime/dev.h"
#include "distributed/init.h"
#include "plugin/device/ascend/hal/device/ascend_device_address.h"
#include "plugin/device/ascend/hal/device/ascend_memory_manager.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/oplib/op_info_utils.h"
#include "acl/acl_rt.h"
#include "runtime/context.h"
namespace mindspore {
namespace device {
namespace ascend {
namespace {
using mindspore::transform::OptionMap;

constexpr auto kMindsporeDumpConfig = "MINDSPORE_DUMP_CONFIG";
constexpr auto kOpDebugConfigFile = "ge_op_debug_config.ini";
constexpr char kGeDumpMode[3][7] = {"all", "input", "output"};
const std::set<std::string> kIgnoreGEShapeOps = {kSoftMarginLossOpName};

std::string GetGraphName(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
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

transform::TensorOrderMap GetParams(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  transform::TensorOrderMap res;
  // TODO(jiaorui): empty res
  return res;
  //  for (auto &anf_node : anf_graph->parameters()) {
  //    MS_EXCEPTION_IF_NULL(anf_node);
  //    auto para = anf_node->cast<ParameterPtr>();
  //    MS_EXCEPTION_IF_NULL(para);
  //    if (para->has_default()) {
  //      auto value = para->default_param();
  //      MS_EXCEPTION_IF_NULL(value);
  //      auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
  //      res.emplace(para->name(), tensor);
  //      MS_LOG(INFO) << "Parameter " << para->name() << " has default value.";
  //    }
  //  }
  //  return res;
}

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

OptionMap GetComputeGraphOptions(const ShapeArray &input_shapes, bool is_dynamic_shape) {
  OptionMap options{};
  if (common::GetEnv("GE_TRAIN") == "1") {
    (void)options.emplace("ge.exec.variable_acc", "1");
  }
  if (!is_dynamic_shape) {
    return options;
  }
  (void)options.emplace("ge.exec.dynamicGraphExecuteMode", "dynamic_execute");
  (void)options.emplace("ge.exec.dataInputsShapeRange", ShapesToString(input_shapes));
  return options;
}
// std::tuple<std::vector<transform::GeTensorPtr>, std::vector<transform::GeTensorPtr>> GetInputTensor(
//  const FuncGraphPtr &anf_graph) {
//  MS_EXCEPTION_IF_NULL(anf_graph);
//  transform::TensorOrderMap init_input_map;
//  std::vector<tensor::TensorPtr> init_input;
//  std::vector<tensor::TensorPtr> compute_input;
//  for (auto &anf_node : anf_graph->parameters()) {
//    MS_EXCEPTION_IF_NULL(anf_node);
//    auto para = anf_node->cast<ParameterPtr>();
//    MS_EXCEPTION_IF_NULL(para);
//    if (para->has_default()) {
//      auto value = para->default_param();
//      MS_EXCEPTION_IF_NULL(value);
//      init_input_map.emplace(para->name(), value->cast<std::shared_ptr<tensor::Tensor>>());
//    } else {
//      auto abstract = para->abstract();
//      MS_EXCEPTION_IF_NULL(abstract);
//      auto undetermined_abstract = abstract->cast<std::shared_ptr<abstract::AbstractUndetermined>>();
//      MS_EXCEPTION_IF_NULL(undetermined_abstract);
//      MS_EXCEPTION_IF_NULL(undetermined_abstract->element());
//      auto base_shape = para->Shape();
//      MS_EXCEPTION_IF_NULL(base_shape);
//      auto type = undetermined_abstract->element()->BuildType();
//      MS_EXCEPTION_IF_NULL(type);
//      auto shape = base_shape->cast<abstract::ShapePtr>();
//      compute_input.emplace_back(
//        std::make_shared<tensor::Tensor>(type->type_id(), (shape != nullptr ? shape->shape() : ShapeVector{})));
//    }
//  }
//  (void)std::transform(init_input_map.begin(), init_input_map.end(), std::back_inserter(init_input),
//                       [](const std::pair<std::string, tensor::TensorPtr> &item) { return item.second; });
//  return {transform::ConvertInputTensors(init_input, kOpFormat_NCHW),
//          transform::ConvertInputTensors(compute_input, kOpFormat_NCHW)};
//}

bool AddDFGraph(const FuncGraphPtr &anf_graph, const transform::TensorOrderMap &init_inputs_map, bool export_air) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  auto converter = transform::NewConverter(anf_graph);
  if (export_air) {
    MS_LOG(INFO) << "Set DfGraphConvertor training : false";
    transform::SetTraining(converter, false);
  }
  transform::BuildGraph(anf_graph->ToString(), converter, init_inputs_map);
  transform::GenerateBroadcastGraph(converter, init_inputs_map);
  transform::GenerateCheckpointGraph(converter);
  auto err_code = transform::ErrCode(converter);
  if (err_code != 0) {
    transform::ClearGraph();
    MS_LOG(ERROR) << "Convert df graph failed, err:" << err_code;
    return false;
  }

  std::string graph_name = anf_graph->ToString();
  std::string init_graph = "init_subgraph." + graph_name;
  std::string checkpoint_name = "save." + GetGraphName(anf_graph);
  const auto options = GetComputeGraphOptions(converter->input_shapes(), converter->dynamic_shape_inputs());
  MS_LOG(INFO) << "Set options of compute graph: " << graph_name << " to " << MapToString(options);
  (void)transform::AddGraph(graph_name, transform::GetComputeGraph(converter), options);
  (void)transform::AddGraph(init_graph, transform::GetInitGraph(converter));
  (void)transform::AddGraph(BROADCAST_GRAPH_NAME, transform::GetBroadcastGraph(converter));

  transform::Status ret = transform::AddGraph(checkpoint_name, transform::GetSaveCheckpointGraph(converter));
  if (ret == transform::Status::SUCCESS) {
    transform::SetAnfGraph(checkpoint_name, anf_graph);
  }

  return true;
}

std::vector<transform::GeTensorPtr> GetInputTensors(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  transform::TensorOrderMap init_input_map;
  std::vector<tensor::TensorPtr> init_input;
  for (auto &anf_node : anf_graph->parameters()) {
    MS_EXCEPTION_IF_NULL(anf_node);
    auto para = anf_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (para->has_default()) {
      auto value = para->default_param();
      MS_EXCEPTION_IF_NULL(value);
      init_input_map.emplace(para->name(), value->cast<std::shared_ptr<tensor::Tensor>>());
    }
  }
  (void)std::transform(init_input_map.begin(), init_input_map.end(), std::back_inserter(init_input),
                       [](const std::pair<std::string, tensor::TensorPtr> &item) { return item.second; });
  return transform::ConvertInputTensors(init_input, kOpFormat_NCHW);
}

void RunGEInitGraph(const FuncGraphPtr &anf_graph) {
  MS_LOG(DEBUG) << "ExecInitGraph start.";

  std::vector<transform::GeTensorPtr> ge_outputs;
  transform::RunOptions run_options;

  run_options.name = "init_subgraph." + anf_graph->ToString();
  if (transform::GetGraphByName(run_options.name) == nullptr) {
    MS_LOG(WARNING) << "Can not find " << run_options.name
                    << " sub graph, don't need data init subgraph in INFER mode.";
    return;
  }
  auto graph_runner = transform::GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(EXCEPTION) << "Can not found GraphRunner.";
  }

  std::vector<transform::GeTensorPtr> ge_tensors;
  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    transform::Status ret = transform::RunGraph(graph_runner, run_options, ge_tensors, &ge_outputs);
    if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Exec " << run_options.name << " graph failed.";
    }

    MS_LOG(INFO) << "Exec " << run_options.name << " graph success.";

    if ((ConfigManager::GetInstance().parallel_strategy() == ParallelStrategy::DISTRIBUTION) &&
        (transform::GetGraphByName(BROADCAST_GRAPH_NAME) != nullptr)) {
      run_options.name = BROADCAST_GRAPH_NAME;
      ge_tensors = GetInputTensors(anf_graph);
      ret = transform::RunGraph(graph_runner, run_options, ge_tensors, &ge_outputs);
      if (ret != transform::Status::SUCCESS) {
        MS_LOG(EXCEPTION) << "Exec BROADCAST_GRAPH_NAME failed.";
      }
      MS_LOG(INFO) << "Exec broadcast graph success.";
    }
  }
}

void UpdateOutputNodeShape(const AnfNodePtr &node, size_t index, TypeId output_type, const ShapeVector &output_shape) {
  MS_EXCEPTION_IF_NULL(node);
  std::string name;
  if (node->isa<CNode>()) {
    name = common::AnfAlgo::GetCNodeName(node);
  }
  size_t total_output_num = AnfAlgo::GetOutputTensorNum(node);
  if (index >= total_output_num) {
    MS_LOG(EXCEPTION) << "Invalid output index " << index << ", node " << node->fullname_with_scope() << " has "
                      << total_output_num << " outputs.";
  }
  std::vector<TypeId> types = {};
  std::vector<ShapeVector> shapes = {};
  for (size_t i = 0; i < total_output_num; ++i) {
    if (i == index && kIgnoreGEShapeOps.count(name) == 0) {
      // Using GE infer result to update shape
      // TODO(hbhu_bin): when kIgnoreGEShapeOps's size > 5, you should refactor this code
      types.push_back(output_type);
      shapes.push_back(output_shape);
    } else {
      types.push_back(common::AnfAlgo::GetOutputInferDataType(node, i));
      shapes.emplace_back(common::AnfAlgo::GetOutputInferShape(node, i));
    }
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, node.get());
}

void SetDynamicShapeAttr(const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto nodes = TopoSort(kernel_graph->output());
  for (auto &node : nodes) {
    if (common::AnfAlgo::IsDynamicShape(node)) {
      MS_LOG(INFO) << "Set Dynamic Shape Attr to Node : " << node->fullname_with_scope();
      kernel_graph->SetGraphDynamicAttr(true);
      return;
    }
  }
}

bool IsGeTrain() {
  auto env_ge = common::GetEnv("MS_ENABLE_GE");
  auto env_training = common::GetEnv("MS_GE_TRAIN");
  if (env_ge == "1" && env_training == "1") {
    return true;
  }
  return false;
}
}  // namespace

void GeGraphExecutor::SetKernelBuildInfo(const KernelGraphPtr &kernel_graph) const {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_LOG(INFO) << "Start set kernel build info for graph: " << kernel_graph->graph_id();
  std::vector<AnfNodePtr> nodes;
  const auto &inputs = kernel_graph->inputs();
  auto exec_orders = kernel_graph->execution_order();
  nodes.insert(nodes.end(), inputs.begin(), inputs.end());
  nodes.insert(nodes.end(), exec_orders.begin(), exec_orders.end());

  for (const auto &node : nodes) {
    auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
    auto out_nums = AnfAlgo::GetOutputTensorNum(node);
    std::vector<std::string> outputs_format(out_nums, kOpFormat_DEFAULT);
    builder->SetOutputsFormat(outputs_format);
    auto outputs_type = AnfAlgo::GetAllOutputInferDataTypes(node);
    builder->SetOutputsDeviceType(outputs_type);
    AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), node.get());
  }

  MS_LOG(INFO) << "End set kernel build info for graph: " << kernel_graph->graph_id();
}

void GeGraphExecutor::AllocNodeMemory(const KernelGraphPtr &kernel_graph, const AnfNodePtr &node,
                                      size_t output_index) const {
  MS_EXCEPTION_IF_NULL(node);
  if (IsRefNodeOfParameter(node, output_index)) {
    auto op_name = common::AnfAlgo::GetCNodeName(node);
    auto op_info = mindspore::kernel::tbe::TbeDynamicShapeUtil::FindOp(op_name, node);
    MS_EXCEPTION_IF_NULL(op_info);
    auto ref_infos = op_info->ref_infos();
    auto input_index = ref_infos[output_index];
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    MS_LOG(DEBUG) << "Alloc ref node device address, node:" << node->fullname_with_scope()
                  << ", ref output index: " << output_index << ", ref input index: " << input_index;
    auto device_address = AnfAlgo::GetMutableOutputAddr(cnode->input(input_index + 1), 0);
    AnfAlgo::SetOutputAddr(device_address, output_index, node.get());
    return;
  }

  TypeId output_type_id = common::AnfAlgo::GetOutputInferDataType(node, output_index);
  size_t tensor_size;
  if (kernel_graph->is_dynamic_shape()) {
    tensor_size = 0;
  } else {
    std::vector<size_t> shape = Convert2SizeT(common::AnfAlgo::GetOutputInferShape(node, output_index));
    size_t type_size = GetTypeByte(TypeIdToType(output_type_id));
    tensor_size = std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>());
  }

  auto device_address_ptr =
    std::make_shared<AscendDeviceAddress>(nullptr, tensor_size, kOpFormat_DEFAULT, output_type_id, kAscendDevice,
                                          device_context_->device_context_key_.device_id_);
  device_address_ptr->set_is_ptr_persisted(false);
  device_context_->device_res_manager_->AllocateMemory(device_address_ptr.get());
  AnfAlgo::SetOutputAddr(device_address_ptr, output_index, node.get());
}

void GeGraphExecutor::AllocGraphMemory(const KernelGraphPtr &kernel_graph) {
  AllocInputMemory(kernel_graph);
  AllocOutputMemory(kernel_graph);
  AllocRefNodeMemory(kernel_graph);
}

bool GeGraphExecutor::IsRefNodeOfParameter(const AnfNodePtr &node, size_t output_index) const {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto op_name = common::AnfAlgo::GetCNodeName(cnode);
  auto op_info = mindspore::kernel::tbe::TbeDynamicShapeUtil::FindOp(op_name, cnode);
  if (op_info == nullptr || !op_info->is_ref()) {
    return false;
  }
  auto ref_info = op_info->ref_infos();
  auto result = ref_info.find(output_index);
  if (result != ref_info.end()) {
    auto input_index = result->second;
    auto input_node = cnode->input(input_index + 1);
    MS_EXCEPTION_IF_NULL(input_node);
    if (input_node->isa<Parameter>()) {
      return true;
    }
  }
  return false;
}

void GeGraphExecutor::AllocRefNodeMemory(const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto exec_orders = kernel_graph->execution_order();
  for (const auto &node : exec_orders) {
    auto op_name = common::AnfAlgo::GetCNodeName(node);
    auto op_info = mindspore::kernel::tbe::TbeDynamicShapeUtil::FindOp(op_name, node);
    if (op_info == nullptr || !op_info->is_ref()) {
      continue;
    }
    ref_nodes_.emplace_back(node);
    auto num = AnfUtils::GetOutputTensorNum(node);
    for (size_t i = 0; i < num; i++) {
      AllocNodeMemory(kernel_graph, node, i);
    }
  }
}

void GeGraphExecutor::AllocInputMemory(const KernelGraphPtr &kernel_graph) const {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  const auto &inputs = kernel_graph->inputs();
  for (const auto &input_node : inputs) {
    if (!input_node->isa<Parameter>()) {
      MS_LOG(DEBUG) << input_node->fullname_with_scope() << " is not parameter, continue";
      continue;
    }
    AllocNodeMemory(kernel_graph, input_node, 0);
  }
}

void GeGraphExecutor::AllocOutputMemory(const KernelGraphPtr &kernel_graph) const {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_LOG(INFO) << "Start alloc output memory for graph: " << kernel_graph->graph_id();
  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(kernel_graph->output());
  for (const auto &output : outputs) {
    const auto &output_with_index = common::AnfAlgo::FetchRealNodeSkipMonadControl(output);
    auto &output_node = output_with_index.first;
    MS_EXCEPTION_IF_NULL(output_node);

    // Parameter's memory is allocated earlier, and there is no need to reallocate memory if Parameter is output.
    if (output_node->isa<Parameter>()) {
      continue;
    }

    auto i = output_with_index.second;
    AllocNodeMemory(kernel_graph, output_node, i);

    if (common::AnfAlgo::IsNopNode(output_node)) {
      auto [real_node, real_idx] = common::AnfAlgo::GetPrevNodeOutput(output_node, i, true);
      if (real_node != output_node || real_idx != i) {
        auto device_address = AnfAlgo::GetMutableOutputAddr(output_node, i);
        AnfAlgo::SetOutputAddr(device_address, real_idx, real_node.get());
      }
    }
  }
  MS_LOG(INFO) << "End alloc output memory for graph:" << kernel_graph->graph_id();
}

bool GeGraphExecutor::CompileGraph(const FuncGraphPtr &graph, const std::map<string, string> & /* compile_options */) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(INFO) << "Start compile graph " << graph->ToString();
  KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(graph);
  MS_EXCEPTION_IF_NULL(kg);
  opt::GeOptimization(kg);
  (void)BuildDFGraph(kg, GetParams(kg), false);
  SetDynamicShapeAttr(kg);
  SetKernelBuildInfo(kg);
  AllocGraphMemory(kg);
  kg->set_run_mode(RunMode::kGraphMode);
  if (ConfigManager::GetInstance().dataset_mode() == DatasetMode::DS_SINK_MODE) {
    kg->set_is_loop_count_sink(true);
  }
  // copy init weight to device
  RunGEInitGraph(kg);
  MS_LOG(INFO) << "End compile graph " << graph->ToString();
  return true;
}

std::vector<std::shared_ptr<::ge::Tensor>> GeGraphExecutor::GetInputGeTensor(const FuncGraphPtr &graph) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(INFO) << "Start set input ge tensor for graph" << graph->ToString();
  // copy input from device to host
  const auto &cur_inputs = graph->parameters();
  std::vector<tensor::TensorPtr> input_tensors;
  for (const auto &input : cur_inputs) {
    MS_EXCEPTION_IF_NULL(input);
    auto output_addr = AnfAlgo::GetMutableOutputAddr(input, 0);
    auto shapes = trans::GetRuntimePaddingShape(input, 0);
    auto host_type = common::AnfAlgo::GetOutputInferDataType(input, 0);
    auto tensor = std::make_shared<tensor::Tensor>(host_type, shapes);
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->set_device_address(output_addr, false);
    // TODO(jiaorui): debug  -> delete
    tensor->data_sync();
    MS_LOG(INFO) << "[result check before run graph] input " << input->fullname_with_scope()
                 << ", output device addr: " << output_addr->GetPtr() << ", debug string:" << tensor->ToStringRepr();
    input_tensors.emplace_back(std::move(tensor));
  }
  auto ge_tensors = transform::ConvertInputTensors(input_tensors, kOpFormat_NCHW);
  return SetGeTensorDeviceAddress(input_tensors, ge_tensors);
}

std::vector<std::shared_ptr<::ge::Tensor>> GeGraphExecutor::GetOutputGeTensor(const FuncGraphPtr &graph) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_LOG(INFO) << "Start set output ge tensor for graph: " << graph->ToString();
  auto graph_outputs = common::AnfAlgo::GetAllOutputWithIndex(graph->output());
  for (const auto &node : ref_nodes_) {
    MS_LOG(INFO) << "Generate ref node ge tensor, ref node: " << node->fullname_with_scope();
    auto num = AnfUtils::GetOutputTensorNum(node);
    for (size_t i = 0; i < num; i++) {
      (void)graph_outputs.emplace_back(std::pair(node, i));
    }
  }
  std::vector<tensor::TensorPtr> output_tensors;
  for (size_t i = 0; i < graph_outputs.size(); ++i) {
    const auto &[output_node, idx] = graph_outputs[i];
    MS_EXCEPTION_IF_NULL(output_node);
    auto output_addr = AnfAlgo::GetMutableOutputAddr(output_node, idx);
    auto shapes = trans::GetRuntimePaddingShape(output_node, idx);
    auto host_type = common::AnfAlgo::GetOutputInferDataType(output_node, idx);
    auto tensor = std::make_shared<tensor::Tensor>(host_type, shapes);
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->set_device_address(output_addr, false);
    output_tensors.emplace_back(std::move(tensor));
    MS_LOG(INFO) << "output " << output_node->fullname_with_scope() << ", device address: " << output_addr->GetPtr();
  }
  auto ge_tensors = transform::ConvertInputTensors(output_tensors, kOpFormat_NCHW);
  return SetGeTensorDeviceAddress(output_tensors, ge_tensors);
}

std::vector<GeTensorPtr> GeGraphExecutor::SetGeTensorDeviceAddress(std::vector<MsTensorPtr> ms_tensors,
                                                                   std::vector<GeTensorPtr> ge_tensors) const {
  if (ge_tensors.size() != ms_tensors.size()) {
    MS_LOG(EXCEPTION) << "ms tensor size: " << ms_tensors.size()
                      << " is not equal to ge tensor size: " << ge_tensors.size();
  }

  std::function<void(uint8_t *)> delete_func = [](uint8_t *ptr) {
    if (ptr != nullptr) {
      // TODO(jiaorui): context, free failed
      //      aclrtFree(ptr);
      return;
    }
  };

  for (size_t i = 0; i < ms_tensors.size(); i++) {
    auto ms_tensor = ms_tensors[i];
    auto ge_tensor = ge_tensors[i];
    MS_EXCEPTION_IF_NULL(ms_tensor);
    MS_EXCEPTION_IF_NULL(ge_tensor);
    auto output_device_sync = ms_tensor->device_address();
    MS_EXCEPTION_IF_NULL(output_device_sync);
    auto output_device_addr = std::dynamic_pointer_cast<DeviceAddress>(output_device_sync);
    MS_EXCEPTION_IF_NULL(output_device_addr);
    if (output_device_addr->GetPtr() == nullptr) {
      MS_LOG(EXCEPTION) << "Device address is not alloc.";
    }
    auto ret = ge_tensor->SetData(reinterpret_cast<uint8_t *>(output_device_addr->GetMutablePtr()),
                                  output_device_addr->GetSize(), delete_func);
    if (ret != ::ge::GRAPH_SUCCESS) {
      MS_LOG(EXCEPTION) << "Set ge tensor device address failed, ret: " << ret;
    }
  }
  return ge_tensors;
}

bool GeGraphExecutor::RunGraph(const FuncGraphPtr &graph, const std::vector<tensor::Tensor> &inputs,
                               std::vector<tensor::Tensor> *outputs,
                               const std::map<string, string> & /* compile_options */) {
  MS_EXCEPTION_IF_NULL(graph);
  auto graph_name = graph->ToString();
  MS_LOG(INFO) << "GE run graph " << graph_name << " start.";
  device_context_->device_res_manager_->BindDeviceToCurrentThread();
  auto ge_inputs = GetInputGeTensor(graph);
  auto ge_outputs = GetOutputGeTensor(graph);

  if (model_stream_ == SIZE_MAX) {
    auto ret = device_context_->device_res_manager_->CreateStream(&model_stream_);
    if (!ret) {
      MS_LOG(EXCEPTION) << "Create stream failed.";
    }
  }
  auto model_stream = AscendStreamMng::GetInstance().GetStream(model_stream_);

  // call ge rungraph
  transform::RunOptions run_options;
  run_options.name = graph_name;
  auto graph_runner = transform::GetGraphRunner();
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
    transform::Status ret =
      transform::RunGraphWithStreamAsync(graph_runner, run_options, ge_inputs, ge_outputs, model_stream);
    if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Exec graph failed";
    }
  }

  if (!device_context_->device_res_manager_->SyncStream(model_stream_)) {
    MS_LOG(EXCEPTION) << "Sync stream failed after run graph: " << graph->ToString();
  }
  MS_LOG(INFO) << "Run graph finish, outputs size is: " << ge_outputs.size();

  // TODO(jiaorui): debug -> delete
  const auto &cur_inputs = graph->parameters();
  for (const auto &input : cur_inputs) {
    MS_EXCEPTION_IF_NULL(input);
    auto output_addr = AnfAlgo::GetMutableOutputAddr(input, 0);
    auto shapes = trans::GetRuntimePaddingShape(input, 0);
    auto host_type = common::AnfAlgo::GetOutputInferDataType(input, 0);
    auto tensor = std::make_shared<tensor::Tensor>(host_type, shapes);
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->set_device_address(output_addr, false);
    tensor->data_sync();
    MS_LOG(INFO) << "[result check after run graph] input " << input->fullname_with_scope()
                 << ", output device addr: " << output_addr->GetPtr() << ", debug string:" << tensor->ToStringRepr();
  }

  auto graph_outputs = common::AnfAlgo::GetAllOutputWithIndex(graph->output());
  for (size_t i = 0; i < graph_outputs.size(); ++i) {
    const auto &[output_node, idx] = common::AnfAlgo::FetchRealNodeSkipMonadControl(graph_outputs[i]);
    auto actual_shapes = ge_outputs[i]->GetTensorDesc().GetShape().GetDims();
    UpdateOutputNodeShape(output_node, idx, me_types[i], actual_shapes);
  }
  std::vector<ShapeVector> output_shapes;
  std::transform(ge_outputs.begin(), ge_outputs.end(), std::back_inserter(output_shapes),
                 [](const auto &ge_output) { return ge_output->GetTensorDesc().GetShape().GetDims(); });
  MS_LOG(INFO) << "GE run graph end, graph: " << graph->ToString();
  return true;
}

bool GeDeviceContext::PartitionGraph(const FuncGraphPtr &func_graph) const {
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  return context_ptr->get_param<bool>(MS_CTX_IS_MULTI_GRAPH_SINK);
}

RunMode GeDeviceContext::GetRunMode(const FuncGraphPtr &func_graph) const { return RunMode::kGraphMode; }

void GeDeviceContext::Initialize() {
  if (initialized_) {
    return;
  }

  auto soc_version = device::ascend::GetSocVersion();
  if (!mindspore::kernel::OpInfoUtils::GenerateOpInfos(soc_version)) {
    MS_LOG(EXCEPTION) << "Load op info form json config failed, version: " << soc_version;
  }

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  // set MS_CTX_ENABLE_GE_HETEROGENOUS true according to  heterogeneous mode
  int32_t is_heterogenous = 0;
  (void)rtGetIsHeterogenous(&is_heterogenous);
  ms_context->set_param<bool>(MS_CTX_ENABLE_GE_HETEROGENOUS, is_heterogenous == 1);
  InitGe(ms_context);
  // device_res_manage_ initialize should be after the InitGe, or rtContext is nullptr.
  MS_EXCEPTION_IF_NULL(device_res_manager_);
  device_res_manager_->Initialize();
  initialized_ = true;
}

void GeDeviceContext::Destroy() {
  (void)FinalizeGe(MsContext::GetInstance());
  if (deprecated_interface_ != nullptr) {
    (void)deprecated_interface_->CloseTsd(MsContext::GetInstance(), true);
  }
}

void GeDeviceResManager::Initialize() {
  if (mem_manager_ == nullptr) {
    mem_manager_ = std::make_shared<AscendMemoryManager>();
  }
  MS_EXCEPTION_IF_NULL(mem_manager_);
  mem_manager_->Initialize();
  auto ret = aclrtGetCurrentContext(&rt_context_);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Set context failed, ret:" << ret;
  }
  auto s_ret = CreateStream(&mem_cpy_stream_);
  if (!s_ret) {
    MS_LOG(EXCEPTION) << "Create stream failed.";
  }
}

void GeDeviceResManager::Destroy() {
  // Release memory.
  if (mem_manager_ != nullptr) {
    mem_manager_->Finalize();
    mem_manager_ = nullptr;
  }
  rt_context_ = nullptr;
}

void *GeDeviceResManager::AllocateMemory(size_t size) const {
  MS_EXCEPTION_IF_NULL(mem_manager_);
  BindDeviceToCurrentThread();
  return mem_manager_->MallocMemFromMemPool(size, false);
}

bool GeDeviceResManager::AllocateMemory(DeviceAddress *const &address) const {
  MS_EXCEPTION_IF_NULL(address);
  MS_EXCEPTION_IF_NULL(mem_manager_);
  auto device_name_in_address = GetDeviceNameByType(static_cast<const DeviceType>(address->GetDeviceType()));
  if (device_name_in_address != kAscendDevice) {
    MS_LOG(EXCEPTION) << "The device address type is wrong: type name in address:" << device_name_in_address
                      << ", type name in context:" << device_context_->device_context_key().device_name_;
  }

  if (address->GetPtr() != nullptr) {
    MS_LOG(ERROR) << "Memory leak detected!";
    return false;
  }

  BindDeviceToCurrentThread();
  auto device_ptr = mem_manager_->MallocMemFromMemPool(address->GetSize(), address->from_persistent_mem());
  if (!device_ptr) {
    return false;
  }

  address->set_ptr(device_ptr);
  address->set_from_mem_pool(true);
  return true;
}

bool GeDeviceResManager::CreateStream(size_t *stream_id) const {
  BindDeviceToCurrentThread();
  AscendStreamMng::GetInstance().CreateStream(stream_id);
  return true;
}

bool GeDeviceResManager::DestroyStream(size_t stream_id) const {
  BindDeviceToCurrentThread();
  return AscendStreamMng::GetInstance().DestroyStream(stream_id);
}

bool GeDeviceResManager::SyncStream(size_t stream_id) const {
  MS_LOG(INFO) << "Sync stream " << stream_id;
  BindDeviceToCurrentThread();
  return AscendStreamMng::GetInstance().SyncStream(stream_id);
}

bool GeDeviceResManager::SyncAllStreams() const {
  MS_LOG(INFO) << "Sync all streams";
  BindDeviceToCurrentThread();
  return AscendStreamMng::GetInstance().SyncStream(mem_cpy_stream_);
}

void GeDeviceResManager::FreeMemory(void *ptr) const {
  MS_EXCEPTION_IF_NULL(ptr);
  MS_EXCEPTION_IF_NULL(mem_manager_);
  MS_LOG(INFO) << "Free memory: " << ptr;
  BindDeviceToCurrentThread();
  mem_manager_->FreeMemFromMemPool(ptr);
}

std::vector<void *> GeDeviceResManager::AllocateContinuousMemory(const std::vector<size_t> &size_list) const {
  MS_EXCEPTION_IF_NULL(mem_manager_);
  BindDeviceToCurrentThread();
  std::vector<size_t> align_size_list;
  for (size_t size : size_list) {
    auto align_size = device::MemoryManager::GetCommonAlignSize(size);
    align_size_list.emplace_back(align_size);
  }
  return mem_manager_->MallocContinuousMemFromMemPool(size_list);
}

DeviceAddressPtr GeDeviceResManager::CreateDeviceAddress(void *const device_ptr, size_t device_size,
                                                         const string &format, TypeId type_id, const ShapeVector &shape,
                                                         const UserDataPtr &user_data) const {
  auto device_address = std::make_shared<AscendDeviceAddress>(device_ptr, device_size, format, type_id,
                                                              device_context_->device_context_key_.device_name_,
                                                              device_context_->device_context_key_.device_id_);
  device_address->set_host_shape(shape);
  return device_address;
}

bool GeDeviceResManager::BindDeviceToCurrentThread() const {
  if (rt_context_ == nullptr) {
    MS_LOG(EXCEPTION) << "rt_context_ is nullptr, not set context.";
  }

  auto ret = aclrtSetCurrentContext(rt_context_);
  if (ret != RT_ERROR_NONE) {
    MS_EXCEPTION(DeviceProcessError) << "Call rtCtxSetCurrent, ret[" << ret << "]";
  }
  return true;
}

bool GeDeviceResManager::MemcpyAsync(void *dst, const void *src, uint64_t size, int32_t kind) const {
  BindDeviceToCurrentThread();
  if (size == 0) {
    MS_LOG(DEBUG) << "rtMemcpyAsync size is 0, copy kind:" << kind;
    return true;
  }

  auto stream = AscendStreamMng::GetInstance().GetStream(mem_cpy_stream_);
  if (stream == nullptr) {
    MS_LOG(ERROR) << "stream is null.";
    return false;
  }

  auto copy_kind = static_cast<rtMemcpyKind_t>(kind);
  if (copy_kind != RT_MEMCPY_HOST_TO_DEVICE_EX && copy_kind != RT_MEMCPY_DEVICE_TO_DEVICE) {
    MS_LOG(EXCEPTION) << "Memory copy async not support cache host buffer in kind: " << kind;
  }
  if (dst == nullptr) {
    MS_LOG(ERROR) << "rtMemcpyAsync dst ptr is null, copy kind:" << kind;
    return false;
  }
  if (src == nullptr) {
    MS_LOG(ERROR) << "rtMemcpyAsync src ptr is null, copy kind:" << kind;
    return false;
  }
  // cppcheck-suppress unreadVariable
  // auto lock = device::KernelRuntime::LockRuntime(stream_);
  if (RT_ERROR_NONE != rtMemcpyAsync(dst, size, src, size, static_cast<rtMemcpyKind_t>(kind), stream)) {
    MS_LOG(ERROR) << "Call runtime rtMemcpyAsync error.";
    return false;
  }
  return true;
}

void GeDeviceContext::InitGe(const std::shared_ptr<MsContext> &inst_context) {
  MS_EXCEPTION_IF_NULL(inst_context);

  if (inst_context->get_param<bool>(MS_CTX_IS_PYNATIVE_GE_INIT)) {
    return;
  }

  if (static_cast<bool>(inst_context->get_param<uint32_t>(MS_CTX_GE_REF))) {
    inst_context->increase_param<uint32_t>(MS_CTX_GE_REF);
    return;
  }

  (void)setenv("GE_TRAIN", IsGeTrain() ? "1" : "0", 1);
  std::map<std::string, std::string> ge_options;
  GetGeOptions(inst_context, &ge_options);
  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    if (::ge::GEInitialize(ge_options) != ::ge::GRAPH_SUCCESS) {
      MS_LOG(EXCEPTION) << "Initialize GE failed!";
    }
  }
  inst_context->increase_param<uint32_t>(MS_CTX_GE_REF);
  MS_LOG(INFO) << "Init ge successful, ge reference = " << inst_context->get_param<uint32_t>(MS_CTX_GE_REF) << ".";
  return;
}

void UseOpDebugConfig(std::map<std::string, std::string> *ge_options) {
  auto op_debug_config = common::GetEnv("MS_COMPILER_OP_DEBUG_CONFIG");
  if (!op_debug_config.empty()) {
    auto config_path = kernel::tbe::TbeUtils::GetOpDebugPath();
    DIR *dir = opendir(config_path.c_str());
    if (dir == nullptr) {
      auto ret = mkdir(config_path.c_str(), S_IRWXG | S_IRWXU);
      if (ret != 0) {
        MS_LOG(INFO) << "kernel dir: " << config_path << "not exist";
        return;
      }
    }
    auto ge_op_debug_config_file = config_path + kOpDebugConfigFile;
    if (ge_op_debug_config_file.size() > PATH_MAX) {
      MS_LOG(WARNING) << "File path length should be smaller than " << PATH_MAX << ", but got "
                      << ge_op_debug_config_file;
      return;
    }
    (*ge_options)["op_debug_config"] = ge_op_debug_config_file;
    std::string ge_op_debug_config = "op_debug_config = " + op_debug_config;
    std::ofstream file_write;
    file_write.open(ge_op_debug_config_file, std::ios::out | std::ios::trunc);
    if (!file_write.is_open()) {
      MS_LOG(WARNING) << "Create ge op debug config file failed. [" << ge_op_debug_config_file << "]";
      return;
    }
    file_write << ge_op_debug_config << std::endl;
    file_write.close();
    MS_LOG(INFO) << "Use MS_COMPILER_OP_DEBUG_CONFIG:" << ge_op_debug_config;
  }
}

void GeDeviceContext::GetGeOptions(const std::shared_ptr<MsContext> &ms_context_ptr,
                                   std::map<std::string, std::string> *ge_options) {
  MS_EXCEPTION_IF_NULL(ms_context_ptr);
  MS_EXCEPTION_IF_NULL(ge_options);

  (*ge_options)["device_id"] = "0";
  // set up dump options
  auto dump_env = common::GetEnv(kMindsporeDumpConfig);
  if (!dump_env.empty()) {
    auto &dump_parser = DumpJsonParser::GetInstance();
    dump_parser.Parse();
    (*ge_options)["ge.exec.enableDump"] = std::to_string(static_cast<int>(dump_parser.async_dump_enabled()));
    (*ge_options)["ge.exec.dumpPath"] = dump_parser.path();
    // Parse() make sure that input_output is less than 3.
    (*ge_options)["ge.exec.dumpMode"] = kGeDumpMode[dump_parser.input_output()];
    // DumpStep is set to "all" by default
    if (dump_parser.iteration_string() != "all") {
      (*ge_options)["ge.exec.dumpStep"] = dump_parser.iteration_string();
    }
    MS_LOG(INFO) << "The enable dump state is " << (*ge_options)["ge.exec.enableDump"] << ", save dump path is "
                 << (*ge_options)["ge.exec.dumpPath"] << ", dump mode is " << kGeDumpMode[dump_parser.input_output()]
                 << ", dump step is " << dump_parser.iteration_string() << ".";
  }
  auto profiler_manager = profiler::ProfilerManager::GetInstance();
  MS_EXCEPTION_IF_NULL(profiler_manager);
  (*ge_options)["ge.exec.profilingMode"] = std::to_string(static_cast<int>(profiler_manager->GetProfilingEnableFlag()));
  if (profiler_manager->GetProfilingEnableFlag()) {
    (*ge_options)["ge.exec.profilingOptions"] = profiler_manager->GetProfilingOptions();
  }

  (*ge_options)["rank_table_file"] = "";
  auto env_ddk_version = common::GetEnv("DDK_VERSION");
  if (!env_ddk_version.empty()) {
    (*ge_options)["ge.DDK_version"] = env_ddk_version;
  } else {
    (*ge_options)["ge.DDK_version"] = "1.60.T17.B830";
  }
  (*ge_options)["graphType"] = "1";

  if (ms_context_ptr->get_param<std::string>(MS_CTX_GRAPH_MEMORY_MAX_SIZE) != "0") {
    (*ge_options)["ge.graphMemoryMaxSize"] = ms_context_ptr->get_param<std::string>(MS_CTX_GRAPH_MEMORY_MAX_SIZE);
  }

  if (ms_context_ptr->get_param<std::string>(MS_CTX_VARIABLE_MEMORY_MAX_SIZE) != "0") {
    (*ge_options)["ge.variableMemoryMaxSize"] = ms_context_ptr->get_param<std::string>(MS_CTX_VARIABLE_MEMORY_MAX_SIZE);
  }

  bool training = IsGeTrain();
  if (training) {
    (*ge_options)["ge.graphRunMode"] = "1";
  }

  SetDisableReuseMemoryFlag(ge_options);
  SetHcclOptions(ms_context_ptr, ge_options);

  auto env_job_id = common::GetEnv("JOB_ID");
  if (!env_job_id.empty()) {
    (*ge_options)["ge.exec.jobId"] = env_job_id;
  } else {
    (*ge_options)["ge.exec.jobId"] = "0";
    MS_LOG(WARNING) << "JOB_ID is not set in ENV. Now set to default value 0";
  }

  auto env_fe_flag = common::GetEnv("FE_FLAG");
  if (!env_fe_flag.empty()) {
    (*ge_options)["ge.feFlag"] = env_fe_flag;
    MS_LOG(INFO) << "Use FE, make sure fe lib is set in OPTION_EXEC_EXTERN_PLUGIN_PATH.";
  }

  auto env_aicpu_flag = common::GetEnv("AICPU_FLAG");
  if (!env_aicpu_flag.empty()) {
    (*ge_options)["ge.aicpuFlag"] = env_aicpu_flag;
    MS_LOG(INFO) << "Use AICPU, make sure aicpu lib is set in OPTION_EXEC_EXTERN_PLUGIN_PATH.";
  }

  auto env_op_precision = common::GetEnv("MS_GE_OP_PRECISION");
  if (!env_op_precision.empty()) {
    (*ge_options)["ge.exec.op_precision_mode"] = env_op_precision;
    MS_LOG(INFO) << "Use MS_GE_OP_PRECISION, op precision mode path:" << env_op_precision;
  }

  auto proto_lib_path = common::GetEnv("OPTION_PROTO_LIB_PATH");
  if (!proto_lib_path.empty()) {
    char real_path[PATH_MAX] = {0};
    if (realpath(proto_lib_path.c_str(), real_path)) {
      proto_lib_path = real_path;
      (*ge_options)["ge.opsProtoLibPath"] = proto_lib_path;
    }
  } else {
    MS_LOG(WARNING) << "Set proto lib path failed!";
  }

  if (training) {
    (*ge_options)["ge.exec.precision_mode"] = "allow_mix_precision";
  } else {
    (*ge_options)["ge.exec.precision_mode"] = "force_fp16";
  }

  (*ge_options)["ge.enableSmallChannel"] = "1";

  // Disable the global variable acc, only enable it while adding training graph in pipeline
  (*ge_options)["ge.exec.variable_acc"] = "0";

  // ge heterogeneous mode
  if (ms_context_ptr->get_param<bool>(MS_CTX_ENABLE_GE_HETEROGENOUS)) {
    (*ge_options)["ge.socVersion"] = "Ascend310P3";
  }

  UseOpDebugConfig(ge_options);
}

void GeDeviceContext::SetDisableReuseMemoryFlag(std::map<std::string, std::string> *ge_options) const {
  MS_EXCEPTION_IF_NULL(ge_options);
  auto env_disable_reuse_memory = common::GetEnv("DISABLE_REUSE_MEMORY");
  if (!env_disable_reuse_memory.empty()) {
    (*ge_options)["ge.exec.disableReuseMemory"] = env_disable_reuse_memory;
  } else {
    (*ge_options)["ge.exec.disableReuseMemory"] = "0";
    MS_LOG(WARNING) << "DISABLE_REUSE_MEMORY is not set in ENV. Now set to default value 0";
  }
}

void GeDeviceContext::SetHcclOptions(const std::shared_ptr<MsContext> &inst_context,
                                     std::map<std::string, std::string> *ge_options) {
  MS_EXCEPTION_IF_NULL(inst_context);
  MS_EXCEPTION_IF_NULL(ge_options);
  auto env_table_file = common::GetEnv("RANK_TABLE_FILE");
  auto env_rank_id = common::GetEnv("RANK_ID");
  auto env_device_id = std::to_string(inst_context->get_param<uint32_t>(MS_CTX_DEVICE_ID));
  auto env_cluster_info = common::GetEnv("HELP_CLUSTER");
  if (!(env_table_file.empty() || env_rank_id.empty()) || !(env_cluster_info.empty() || env_rank_id.empty())) {
    MS_LOG(INFO) << "Initialize Ge for distribute parameter";
    if (!env_table_file.empty()) {
      MS_LOG(INFO) << "Use hccl, make sure hccl lib is set in OPTION_EXEC_EXTERN_PLUGIN_PATH.";
      (*ge_options)["ge.exec.rankTableFile"] = env_table_file;
    }
    auto env_hccl_flag = common::GetEnv("HCCL_FLAG");
    if (!env_hccl_flag.empty()) {
      (*ge_options)["ge.exec.hcclFlag"] = env_hccl_flag;
    }
    (*ge_options)["ge.exec.isUseHcom"] = "1";
    (*ge_options)["ge.exec.deviceId"] = env_device_id;
    (*ge_options)["ge.exec.rankId"] = env_rank_id;
    (*ge_options)["ge.exec.podName"] = env_rank_id;
    (*ge_options)["ge.graphRunMode"] = "1";
  } else {
    // device id is still needed for non-distribute case
    (*ge_options)["ge.exec.deviceId"] = env_device_id;
    MS_LOG(INFO) << "No hccl mode. "
                 << "If use hccl, make sure [RANK_TABLE_FILE,RANK_ID,DEVICE_ID,DEPLOY_MODE] all be set in ENV.";
  }

  auto env_deploy_mode = common::GetEnv("DEPLOY_MODE");
  if (!env_deploy_mode.empty()) {
    (*ge_options)["ge.exec.deployMode"] = env_deploy_mode;
  } else {
    (*ge_options)["ge.exec.deployMode"] = "0";
    MS_LOG(WARNING) << "DEPLOY_MODE is not set in ENV. Now set to default value 0";
  }
}

bool GeDeviceContext::FinalizeGe(const std::shared_ptr<MsContext> &inst_context) {
  MS_EXCEPTION_IF_NULL(inst_context);
  if (inst_context->get_param<uint32_t>(MS_CTX_GE_REF) == 0) {
    return true;
  }
  inst_context->decrease_param<uint32_t>(MS_CTX_GE_REF);
  if (inst_context->get_param<uint32_t>(MS_CTX_GE_REF) == 0) {
    inst_context->set_param<uint32_t>(MS_CTX_GE_REF, 0);
    try {
      transform::ClearGeSessionAndRunner();
    } catch (const std::exception &e) {
      MS_LOG(ERROR) << "Error occurred when deleting GE graph runner and session fail. Error: " << e.what();
    } catch (...) {
      std::string exName(abi::__cxa_current_exception_type()->name());
      MS_LOG(ERROR) << "Error occurred when deleting GE graph runner and session fail. Exception name: " << exName;
    }
    if (::ge::GEFinalize() != ::ge::GRAPH_SUCCESS) {
      MS_LOG(WARNING) << "Finalize GE failed!";
    }
    inst_context->set_param<bool>(MS_CTX_IS_PYNATIVE_GE_INIT, false);
  } else {
    MS_LOG(INFO) << "Ge is used, no need to finalize, tsd reference = "
                 << inst_context->get_param<uint32_t>(MS_CTX_GE_REF) << ".";
  }
  return true;
}

void GeDeviceResManager::CreateSessionAndGraphRunner(bool is_training) {
  std::shared_ptr<::ge::Session> sess = transform::GetGeSession();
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
    sess = transform::NewSession(options);
    transform::SetGeSession(sess);
  }

  transform::GraphRunnerOptions options;
  options.sess_ptr = sess;
  auto graph_runner = transform::NewGraphRunner(options);
  transform::SetGraphRunner(graph_runner);
}

FuncGraphPtr GeGraphExecutor::BuildDFGraph(const FuncGraphPtr &anf_graph,
                                           const transform::TensorOrderMap &init_inputs_map, bool export_air) {
  MS_EXCEPTION_IF_NULL(anf_graph);
#ifdef ENABLE_DUMP_IR
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->CanDump(kAdvanced)) {
    if (context->CanDump(kFully)) {
      draw::Draw("anf_graph.dot", anf_graph);  // for debug
    }
    DumpIR("anf_graph.ir", anf_graph, true);
  }
#endif
  // if queue name is not empty, set datasink mode
  string queue_name = ConfigManager::GetInstance().dataset_param().queue_name();
  if (queue_name != "") {
    ConfigManager::GetInstance().set_dataset_mode(DatasetMode::DS_SINK_MODE);
  }
  (void)setenv("GE_TRAIN", IsGeTrain() ? "1" : "0", 1);
  if (!AddDFGraph(anf_graph, init_inputs_map, export_air)) {
    MS_LOG(ERROR) << "GenConvertor failed";
    return nullptr;
  }

  GeDeviceResManager::CreateSessionAndGraphRunner(IsGeTrain());
  auto graph_runner = transform::GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(ERROR) << "Can not found GraphRunner";
    return nullptr;
  }

  return anf_graph;
}

DeprecatedInterface *GeDeviceContext::GetDeprecatedInterface() {
  // need lock when multi-threads
  if (deprecated_interface_ == nullptr) {
    deprecated_interface_ = std::make_unique<AscendDeprecatedInterface>(this);
  }
  return deprecated_interface_.get();
}

constexpr auto kGeDevice = "GE";
MS_REGISTER_DEVICE(kGeDevice, GeDeviceContext);
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
